//! Tries settings on the real model with `llama-server` and keeps what
//! measures fastest (AGENTS.md: "Measure before you model").
//!
//! The solver's plan is the starting point, the baseline. The solver chose
//! the quant, which cannot be measured without downloading every file, and a
//! placement that fits. Each trial then changes one setting that arithmetic
//! cannot settle (cache type, micro-batch, threads, MTP draft length,
//! placement) and runs the real server on a request shaped like the
//! workload: a code-like prompt of a few thousand tokens, then a fixed-length
//! generation.
//!
//! The baseline runs before and after every candidate (plan, candidate,
//! plan, candidate, plan, ...), and each candidate is judged against the
//! mean of the two plan runs either side of it. Machines drift as they run:
//! on an M2 Max the plan's generation speed fell from 50 to 28 tok/s over
//! eight minutes of trials, so a single baseline at each end would have
//! judged early candidates against a slower machine than they ran on.
//! Bracketing each candidate cancels drift that is slow compared with one
//! run, and the difference between the two plan runs around it is the noise
//! that candidate has to beat. This is the standard control for drift when
//! measurements cannot be randomized and repeated many times (an "ABA"
//! design). A comparison counts only if the two plan runs agree; a setting
//! is kept only if two such comparisons find it faster, and retries come in
//! later rounds, away from whatever disturbed the first. Winning changes
//! are combined and the combination is judged the same way.
//!
//! Every candidate is first checked against llama.cpp's own memory estimate
//! (`llama-fit-params`) and skipped if a device would be over budget, and
//! every server binds 127.0.0.1 only, as the launcher's does.

use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

use anyhow::Result;

use crate::emitter::LaunchSpec;
use crate::gguf::ModelMetadata;
use crate::hardware::{Arch, Backend, HardwareProfile, Os};
use crate::solver::{self, FAR_BELOW_FLOOR, KvCacheType, LaunchPlan};
use crate::validate::{self, TestServer, Timed};

/// A change must beat the baseline by at least this much, even when the
/// two baseline runs happen to agree more closely: two runs of one file a
/// few minutes apart on the development Mac differed in generation speed
/// by a median of 5.7% and up to 11% (`testdata/measured/speeds.json`, the
/// twelve repeated runs in `pairs`). Smaller gains from single runs are as
/// likely noise as not.
pub const MIN_GAIN: f64 = 0.06;

/// Rest before each trial. Back-to-back runs on an M2 Max ran about 25%
/// slower than the first (the same reason bench.rs passes `--delay 10`).
const PAUSE: Duration = Duration::from_secs(10);

/// Seconds of work each measured request aims for, from a quick warm-up
/// request: enough that start-up costs do not dominate, short enough that
/// a full set of trials takes minutes.
const PREFILL_SECONDS: f64 = 2.5;
const GENERATE_SECONDS: f64 = 5.0;

/// The most a request may take, as a multiple of the seconds it aims for,
/// when the minimum sizes below would make it longer. Without this limit a
/// machine reading 6 prompt tokens a second spent 6 minutes on each
/// 2048-token prompt and an hour on three server runs.
const MAX_STRETCH: f64 = 4.0;

/// A prompt and a generation long enough to look like the workload (an
/// agent's prompt runs to thousands of tokens) and to measure on a fast
/// machine whose quick look happened to catch it busy.
const MIN_PROMPT_TOKENS: f64 = 2048.0;
const MAX_PROMPT_TOKENS: f64 = 8192.0;
const MIN_GENERATED_TOKENS: f64 = 128.0;
const MAX_GENERATED_TOKENS: f64 = 512.0;

/// Measured requests per server run. Each measure (prefill and generation
/// speed) takes its best of them: other work on the machine only ever slows
/// a request, so the fastest reading is the one it disturbed least (J. Chen
/// and J. Revels, "Robust benchmarking in noisy environments", IEEE HPEC
/// 2016). With every server started fresh, prefill stayed within 1% while
/// generation moved by up to 20% between runs on the development Mac.
const SAMPLES: usize = 3;

/// A run during which the wall clock moved this much further than the
/// monotonic clock is one the computer slept through. Rust's `Instant`
/// stops during sleep on macOS (whether it does is platform-specific), so
/// elsewhere this check may never fire; the steadiness check still applies.
const SLEEP_GAP: Duration = Duration::from_secs(5);

/// One setting a trial changes from the baseline.
#[derive(Debug, Clone, PartialEq)]
pub enum Change {
    Cache(KvCacheType),
    MicroBatch(u32),
    Threads(u32),
    /// Tokens the MTP head drafts per step; `None` turns drafting off.
    Draft(Option<u32>),
    /// llama.cpp's fitter's placement: `-ngl`, `-ts`, `-ot`.
    Placement {
        gpu_layers: u32,
        tensor_split: Option<Vec<u32>>,
        tensor_overrides: Vec<String>,
    },
}

impl Change {
    /// Changes of one kind compete with each other; one of each kind can
    /// be combined.
    fn kind(&self) -> u8 {
        match self {
            Self::Cache(_) => 0,
            Self::MicroBatch(_) => 1,
            Self::Threads(_) => 2,
            Self::Draft(_) => 3,
            Self::Placement { .. } => 4,
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Cache(kv) => format!("{} cache", kv.as_flag()),
            Self::MicroBatch(n) => format!("micro-batch {n}"),
            Self::Threads(n) => format!("{n} threads"),
            Self::Draft(Some(1)) => "MTP drafts 1 token".to_owned(),
            Self::Draft(Some(n)) => format!("MTP drafts {n} tokens"),
            Self::Draft(None) => "no MTP drafting".to_owned(),
            Self::Placement { gpu_layers, .. } => {
                format!("llama.cpp's placement (-ngl {gpu_layers})")
            }
        }
    }

    pub fn apply(&self, plan: &mut LaunchPlan) {
        match self {
            Self::Cache(kv) => plan.kv_cache_type = *kv,
            Self::MicroBatch(n) => plan.ubatch = Some(*n),
            Self::Threads(n) => plan.threads = *n,
            Self::Draft(Some(n)) => plan.spec_draft_max = *n,
            Self::Draft(None) => plan.mtp = false,
            Self::Placement {
                gpu_layers,
                tensor_split,
                tensor_overrides,
            } => {
                plan.gpu_layers = *gpu_layers;
                plan.tensor_split = tensor_split.clone();
                plan.tensor_overrides = tensor_overrides.clone();
                // The prediction was for the solver's placement.
                plan.predicted_tps = None;
            }
        }
    }
}

/// The single changes worth trying from `plan` on `hw`, before llama.cpp's
/// memory check. Placement is added by [`run`], which asks llama.cpp for it.
pub fn variations(plan: &LaunchPlan, hw: &HardwareProfile, meta: &ModelMetadata) -> Vec<Change> {
    let mut out = Vec::new();
    // A q8_0 cache halves the cache's memory traffic; whether that is
    // faster depends on the backend's attention kernels.
    if plan.kv_cache_type == KvCacheType::F16 && KvCacheType::Q8_0.usable_for(meta, plan.flash_attn)
    {
        out.push(Change::Cache(KvCacheType::Q8_0));
    }
    // Larger micro-batches read long prompts in fewer, larger steps, at
    // the cost of bigger compute buffers (llama.cpp's estimate decides
    // whether they fit). Generation reads one token at a time either way.
    out.extend([1024, 2048].map(Change::MicroBatch));
    // Threads matter only for the work the CPU does. Windows ARM64 always
    // keeps two cores free for the OS and paging (AGENTS.md).
    let windows_arm64 = hw.os == Os::Windows && hw.arch == Arch::Aarch64;
    let cpu_works = plan.backend == Backend::Cpu || plan.memory.host_reads_per_token > 0;
    if cpu_works && !windows_arm64 {
        let p = hw.cpu.performance_cores.max(1);
        let mut counts = vec![p, p.saturating_sub(2).max(1), hw.cpu.physical_cores.max(1)];
        counts.sort_unstable();
        counts.dedup();
        out.extend(
            counts
                .into_iter()
                .filter(|&n| n != plan.threads)
                .map(Change::Threads),
        );
    }
    // How many drafted tokens pay off depends on how often the model's
    // guesses are accepted on this kind of text, and drafting can cost
    // more than it saves on some hardware.
    if plan.mtp {
        out.extend(
            [Some(1), Some(3), None]
                .into_iter()
                .filter(|&n| n != Some(plan.spec_draft_max))
                .map(Change::Draft),
        );
    }
    out
}

/// What one trial measured on the workload request.
#[derive(Debug, Clone, PartialEq)]
pub struct Measured {
    pub load_seconds: f64,
    pub timed: Timed,
}

impl Measured {
    /// The benchmark's score (AGENTS.md, bench.rs), relative to
    /// `reference`: generation counts 0.7 and prefill 0.3, each as a ratio,
    /// because raw prefill speeds are many times generation speeds and
    /// would decide alone. 1.0 means as fast as the reference.
    pub fn score_against(&self, reference: &Self) -> f64 {
        0.7 * self.timed.generated_per_second / reference.timed.generated_per_second
            + 0.3 * self.timed.prompt_per_second / reference.timed.prompt_per_second
    }

    /// The mean speeds of two runs, as one reference to score against.
    fn mean(a: &Self, b: &Self) -> Self {
        Self {
            load_seconds: (a.load_seconds + b.load_seconds) / 2.0,
            timed: Timed {
                prompt_per_second: (a.timed.prompt_per_second + b.timed.prompt_per_second) / 2.0,
                generated_per_second: (a.timed.generated_per_second + b.timed.generated_per_second)
                    / 2.0,
                ..a.timed.clone()
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Outcome {
    Measured(Measured),
    Skipped(String),
    Failed(String),
    /// It ran, but the result does not count (the computer slept).
    Interrupted(String),
}

/// One bracketed comparison of a candidate.
enum Attempt {
    Compared(Measured, Verdict),
    /// The candidate or the plan run after it did not count.
    Interrupted,
    /// The candidate did not fit, or did not start.
    DidNotRun,
}

/// How a candidate compared with the planned settings run just before and
/// just after it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Verdict {
    /// Score against the mean of those two runs; 1.0 is as fast, 1.1 is 10%
    /// better.
    pub score: f64,
    /// The gain it had to exceed: [`MIN_GAIN`] for ordinary run-to-run
    /// noise, plus how far off the mean of the two plan runs could be.
    pub needed: f64,
    /// How far the plan's own score could have moved between the two plan
    /// runs: each measure's difference relative to its mean, weighted as in
    /// the score, with no cancelling between them.
    pub plan_spread: f64,
}

/// A comparison counts only if the plan runs either side of the candidate
/// agree this closely: their score could have moved by at most twice
/// [`MIN_GAIN`], each within it of their mean, as two runs of an undisturbed
/// machine are. If they differ more, other work on the machine came or went
/// around the candidate's run, and its own run may have been spared or hit
/// by it. Each measure counts with its weight in the score, so a prefill
/// that moves between two levels (on the development Mac it settled near
/// 780 or near 570 tok/s from one server start to the next) moves the
/// spread by 0.3 of that; and the measures' differences add, so a faster
/// generation and a slower prefill cannot cancel out (comparing the plan
/// runs' scores directly let one tune keep a setting measured between plan
/// runs whose prefill differed by half).
pub const MAX_PLAN_SPREAD: f64 = 2.0 * MIN_GAIN;

impl Verdict {
    /// Judges `candidate`, run between the plan runs `before` and `after`.
    ///
    /// If the machine's speed during the candidate's run lay anywhere
    /// between its speeds in the two plan runs, the mean of those runs is
    /// off by at most half their difference: `|a - b| / (a + b)` of the
    /// mean, for each of generation and prefill. `needed` adds that to
    /// [`MIN_GAIN`], because a spell of other work during the candidate's
    /// own run shows in no plan run, and the two errors can add.
    fn of(candidate: &Measured, before: &Measured, after: &Measured) -> Self {
        let half_gap = |a: f64, b: f64| (a - b).abs() / (a + b);
        let gen_err = half_gap(
            before.timed.generated_per_second,
            after.timed.generated_per_second,
        );
        let pre_err = half_gap(
            before.timed.prompt_per_second,
            after.timed.prompt_per_second,
        );
        let mean = Measured::mean(before, after);
        let generation = candidate.timed.generated_per_second / mean.timed.generated_per_second;
        let prefill = candidate.timed.prompt_per_second / mean.timed.prompt_per_second;
        let score = candidate.score_against(&mean);
        // The score if both plan speeds were in fact as high as the gap
        // allows: the least this comparison can be worth.
        let least = 0.7 * generation / (1.0 + gen_err) + 0.3 * prefill / (1.0 + pre_err);
        Self {
            score,
            needed: MIN_GAIN + (score - least),
            plan_spread: 2.0 * (0.7 * gen_err + 0.3 * pre_err),
        }
    }

    /// The plan runs either side agreed closely enough for this comparison
    /// to count.
    pub fn steady(&self) -> bool {
        self.plan_spread <= MAX_PLAN_SPREAD
    }

    pub fn wins(&self) -> bool {
        self.steady() && self.score > 1.0 + self.needed
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Trial {
    /// `None` for the baseline and the combination.
    pub change: Option<Change>,
    pub label: String,
    pub outcome: Outcome,
    /// Set for measured candidates, `None` for the plan's own runs.
    pub verdict: Option<Verdict>,
}

impl Trial {
    fn baseline(label: &str, outcome: Outcome) -> Self {
        Self {
            change: None,
            label: label.to_owned(),
            outcome,
            verdict: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Report {
    /// The plan to launch, with notes on what was measured.
    pub plan: LaunchPlan,
    /// One run of the chosen settings: the winning candidate's, or the plan
    /// run with the median generation speed if nothing won.
    pub measured: Measured,
    pub trials: Vec<Trial>,
    /// The notes the trials added to the plan, for printing.
    pub summary: Vec<String>,
    pub prompt_tokens: u64,
    pub generated_tokens: u32,
}

/// What the trial loop chose, before it is written up.
struct Selection {
    plan: LaunchPlan,
    measured: Measured,
    /// The kept changes' labels and their score (the lower of the two
    /// comparisons that confirmed them), if any were kept.
    kept: Option<(Vec<String>, f64)>,
    trials: Vec<Trial>,
    /// Every successful run of the planned settings, in order.
    baselines: Vec<Measured>,
    /// Settings no steady comparison could judge.
    unsettled: Vec<String>,
    /// Settings that won one steady comparison but not a second.
    unconfirmed: Vec<String>,
    /// The plan ran so far below the workload's floor that no candidate
    /// was tried.
    too_slow: bool,
}

/// The most comparisons one candidate gets: one; a second to confirm a win
/// or to retry an unsettled comparison; a third when those two leave it
/// open.
const MAX_ROUNDS: usize = 3;

/// What the comparisons of one candidate concluded.
#[derive(Debug, Clone, PartialEq)]
enum Finding {
    /// Beat the plan in two steady comparisons: the lower of the two
    /// scores, and the faster of the two runs.
    Faster(f64, Measured),
    /// A steady comparison found it no faster than the plan.
    NotFaster,
    /// One steady comparison found it faster, and no second one did.
    Unconfirmed,
    /// The plan's speed never held steady around it.
    Unsettled,
    /// It did not fit, or did not start.
    DidNotRun,
}

/// The comparisons of one candidate so far. A setting is kept only if two
/// steady comparisons find it faster, because one lucky run (a spell of
/// other work ending just as it started) looks like a real gain, and is
/// dropped as soon as one steady comparison finds it no faster.
#[derive(Default)]
struct Tally {
    wins: Vec<(f64, Measured)>,
    rounds: usize,
    done: Option<Finding>,
}

impl Tally {
    fn add(&mut self, attempt: Attempt) {
        self.rounds += 1;
        let (m, v) = match attempt {
            Attempt::Compared(m, v) => (m, v),
            // A setting that does not always start is not one to keep.
            Attempt::DidNotRun => {
                self.done = Some(Finding::DidNotRun);
                return;
            }
            // Like a comparison that did not count: a later round may.
            Attempt::Interrupted => {
                self.stop_if_out_of_rounds();
                return;
            }
        };
        if v.steady() {
            if !v.wins() {
                self.done = Some(Finding::NotFaster);
                return;
            }
            self.wins.push((v.score, m));
            if let [(s1, m1), (s2, m2)] = self.wins.as_slice() {
                let faster = if m1.score_against(m2) >= 1.0 { m1 } else { m2 };
                self.done = Some(Finding::Faster(s1.min(*s2), faster.clone()));
                return;
            }
        }
        self.stop_if_out_of_rounds();
    }

    /// Stops once the rounds left cannot bring the two wins needed.
    fn stop_if_out_of_rounds(&mut self) {
        if 2 - self.wins.len() > MAX_ROUNDS - self.rounds {
            self.done = Some(if self.wins.is_empty() {
                Finding::Unsettled
            } else {
                Finding::Unconfirmed
            });
        }
    }
}

/// The trials so far, reported to the caller as each one is recorded.
struct Log<'a> {
    trials: Vec<Trial>,
    progress: &'a mut dyn FnMut(&Trial),
}

impl Log<'_> {
    fn push(&mut self, trial: Trial) {
        // Parentheses call the closure stored in the field, rather than
        // looking for a method named `progress`.
        (self.progress)(&trial);
        self.trials.push(trial);
    }
}

/// What the trials run on: the launcher's server, model and options.
pub struct Setup<'a> {
    pub template: &'a LaunchSpec<'a>,
    pub fit_exe: &'a Path,
    pub model: &'a Path,
    pub log_dir: &'a Path,
    pub load_timeout: Duration,
    /// The workload's speed floor in tokens per second
    /// ([`solver::CODING_SPEED_FLOOR_TPS`] or [`solver::CHAT_SPEED_FLOOR_TPS`]).
    pub floor_tps: u32,
}

/// Synthetic source code: realistic for a coding agent's prompt, and
/// different on every line so nothing repeats verbatim (repetition would
/// make MTP drafting look better than it is).
fn code_block(i: usize) -> String {
    format!(
        "/// Folds record {i} into a checksum, starting from its own seed.\n\
         pub fn checksum_{i}(data: &[u8]) -> u32 {{\n    \
         data.iter().fold({seed}u32, |acc, &b| acc.rotate_left({rot}) ^ u32::from(b))\n}}\n\n",
        seed = (i * 2_654_435_761) % 1_000_003,
        rot = i % 31 + 1,
    )
}

const TASK: &str = "// Task: below, write `parse_csv_line(line: &str) -> Vec<String>`, which splits \
one CSV line into fields, honouring double-quoted fields and doubled quotes inside them, \
with unit tests.\n";

/// A prompt of about `tokens` tokens, measured with the model's tokenizer.
fn code_prompt(server: &TestServer, tokens: usize) -> Result<String> {
    let sample: String = (0..20).map(code_block).collect();
    let per_block = (server.count_tokens(&sample)? / 20).max(1);
    let blocks = tokens.div_ceil(per_block);
    Ok((0..blocks).map(code_block).collect::<String>() + TASK)
}

/// The best prefill and the best generation of two requests. Draft
/// acceptance stays with the generation speed it came with.
fn best_of(a: Timed, b: Timed) -> Timed {
    let prompt_per_second = a.prompt_per_second.max(b.prompt_per_second);
    let mut best = if b.generated_per_second > a.generated_per_second {
        b
    } else {
        a
    };
    best.prompt_per_second = prompt_per_second;
    best
}

/// Prompt tokens and generated tokens for the workload request, from a
/// quick look at this model's speeds: about [`PREFILL_SECONDS`] and
/// [`GENERATE_SECONDS`] of work, at least the minimum sizes, unless those
/// would take more than [`MAX_STRETCH`] times as long, and at most half
/// the context.
fn request_size(quick: &Timed, context_tokens: u32) -> (usize, u32) {
    let size = |per_second: f64, seconds: f64, min: f64, max: f64| {
        let floor = min.min(per_second * seconds * MAX_STRETCH);
        (per_second * seconds).clamp(floor, max).max(1.0)
    };
    let tokens = size(
        quick.prompt_per_second,
        PREFILL_SECONDS,
        MIN_PROMPT_TOKENS,
        MAX_PROMPT_TOKENS,
    )
    .min(f64::from(context_tokens) / 2.0);
    let n_predict = size(
        quick.generated_per_second,
        GENERATE_SECONDS,
        MIN_GENERATED_TOKENS,
        MAX_GENERATED_TOKENS,
    );
    (tokens as usize, n_predict as u32)
}

/// [`SAMPLES`] workload requests on `server`, after an untimed one that
/// also absorbs one-time costs (GPU kernels compile on first use): the best
/// prefill and the best generation of them.
fn sample(server: &TestServer, prompt: &str, n_predict: u32) -> Result<Measured> {
    server.complete(prompt, 16)?;
    let mut timed = server.complete(prompt, n_predict)?;
    for _ in 1..SAMPLES {
        timed = best_of(timed, server.complete(prompt, n_predict)?);
    }
    Ok(Measured {
        load_seconds: server.load_seconds,
        timed,
    })
}

/// Runs `work` and turns its result into an [`Outcome`], discarding it if
/// the computer slept meanwhile.
fn timed_outcome(work: impl FnOnce() -> Result<Measured>) -> Outcome {
    let (wall, monotonic) = (SystemTime::now(), Instant::now());
    let result = work();
    let slept = wall
        .elapsed()
        .unwrap_or_default()
        .saturating_sub(monotonic.elapsed());
    match result {
        Ok(_) if slept > SLEEP_GAP => Outcome::Interrupted(format!(
            "the computer slept for about {} s during this run",
            slept.as_secs()
        )),
        Ok(m) => Outcome::Measured(m),
        Err(err) => Outcome::Failed(format!("{err:#}")),
    }
}

impl Setup<'_> {
    /// Runs `plan` once: one server, [`SAMPLES`] workload requests.
    fn measure(&self, plan: &LaunchPlan, prompt: &str, n_predict: u32, n: usize) -> Outcome {
        std::thread::sleep(PAUSE);
        let spec = LaunchSpec {
            plan,
            ..self.template.clone()
        };
        let log = self.log_dir.join(format!("trial-{n}.log"));
        timed_outcome(|| {
            let server = TestServer::start(&spec, &log, self.load_timeout)?;
            let measured = sample(&server, prompt, n_predict)?;
            server.stop();
            Ok(measured)
        })
    }

    /// Whether llama.cpp's own estimate keeps `plan` within its budgets.
    fn fits(&self, plan: &LaunchPlan, meta: &ModelMetadata) -> Result<(), String> {
        let uses = validate::fit_print(self.fit_exe, plan, self.model, meta)
            .map_err(|e| format!("{e:#}"))?;
        match validate::overruns(&uses, plan).first() {
            None => Ok(()),
            Some(o) => Err(format!(
                "llama.cpp's estimate needs {} MiB on {}, over its budget",
                o.needed_bytes / crate::hardware::MIB,
                o.device
            )),
        }
    }
}

/// Runs the trials from `plan` and returns the settings that measured best.
/// Fails only if the baseline itself does not run. A server that failed
/// comes back as [`validate::LoadError`] or [`validate::RequestError`], so
/// the caller can change the plan the way its log points to.
pub fn run(
    setup: &Setup,
    plan: &LaunchPlan,
    hw: &HardwareProfile,
    meta: &ModelMetadata,
    progress: &mut dyn FnMut(&Trial),
) -> Result<Report> {
    // Size the workload from a quick look at this model on this machine,
    // then measure the plan's first run on the same server: one model load
    // fewer, which on a slow disk or a large model is minutes.
    let (prompt, n_predict, first) = {
        let spec = LaunchSpec {
            plan,
            ..setup.template.clone()
        };
        let log = setup.log_dir.join("trial-0.log");
        let server = TestServer::start(&spec, &log, setup.load_timeout)?;
        let quick = server.complete(&validate::short_prompt(), 32)?;
        let (tokens, n_predict) = request_size(&quick, plan.context_tokens);
        let prompt = code_prompt(&server, tokens)?;
        // A failed request is kept as it came, so the caller can change the
        // plan the way the server's log points to; `Outcome` keeps only text.
        let mut failed = None;
        let first = timed_outcome(|| {
            sample(&server, &prompt, n_predict).inspect_err(|err| {
                failed = err.downcast_ref::<validate::RequestError>().cloned();
            })
        });
        server.stop();
        if let (Outcome::Failed(_), Some(err)) = (&first, failed) {
            return Err(err.into());
        }
        (prompt, n_predict, first)
    };
    let mut first = Some(first);

    let mut changes = variations(plan, hw, meta);
    if !plan.memory.devices.is_empty() && plan.memory.host_reads_per_token > 0 {
        // Part of the model runs from system RAM: also try where llama.cpp's
        // own fitter would put it.
        if let Ok(fit) = validate::fit_placement(setup.fit_exe, plan, setup.model, meta)
            && fit.context_tokens >= plan.context_tokens
            && (fit.gpu_layers, &fit.tensor_split, &fit.tensor_overrides)
                != (plan.gpu_layers, &plan.tensor_split, &plan.tensor_overrides)
        {
            changes.push(Change::Placement {
                gpu_layers: fit.gpu_layers,
                tensor_split: fit.tensor_split,
                tensor_overrides: fit.tensor_overrides,
            });
        }
    }

    let started = Instant::now();
    let mut runs = 0;
    let mut measure = |p: &LaunchPlan| {
        // `take` leaves `None` behind, so only the first call uses it.
        if let Some(outcome) = first.take() {
            return outcome;
        }
        runs += 1;
        setup.measure(p, &prompt, n_predict, runs)
    };
    let mut fits = |p: &LaunchPlan| setup.fits(p, meta);
    let too_slow = FAR_BELOW_FLOOR * f64::from(setup.floor_tps);
    let chosen = select(plan, changes, &mut measure, &mut fits, too_slow, progress)?;
    let minutes = started.elapsed().as_secs_f64() / 60.0;

    let mut summary = Vec::new();
    let t = &chosen.measured.timed;
    let drafting = if chosen.plan.mtp {
        " with MTP drafting"
    } else {
        ""
    };
    // The prediction is a different quantity: sustained generation, from
    // the benchmark's settled bandwidth, before drafting. These runs last
    // seconds, and many machines run faster at first (bench.rs).
    let predicted = chosen
        .plan
        .predicted_tps
        .map(|p| {
            format!(
                " The plan's {p:.1} tok/s is for sustained generation{}; each run here lasts seconds, and many machines are faster at first, before power or heat limits apply.",
                if chosen.plan.mtp { " before drafting" } else { "" }
            )
        })
        .unwrap_or_default();
    summary.push(format!(
        "Measured with this model here: prefill {:.0} tok/s and generation {:.1} tok/s{drafting}, with a {}-token prompt, in the fastest of its runs (the one least slowed by other work).{predicted}",
        t.prompt_per_second, t.generated_per_second, t.prompt_tokens
    ));
    summary.push(match &chosen.kept {
        None if chosen.too_slow => format!(
            "That is under half of the {} tok/s this workload aims for, so no other settings were tried: the ones the trials change (cache type, micro-batch, threads, MTP drafting) move speed by tens of percent, not the {:.1}× it needs. The launcher uses the planned settings. {}",
            setup.floor_tps,
            f64::from(setup.floor_tps) / t.generated_per_second,
            solver::reach_floor_note(
                chosen.plan.memory.reads_per_token,
                t.generated_per_second,
                setup.floor_tps
            )
        ),
        None => format!(
            "No setting tried was clearly faster than the planned settings, so they stay. A setting is kept only if it beats the planned runs either side of it twice, each time by more than {:.0}% plus their own difference.",
            MIN_GAIN * 100.0
        ),
        Some((labels, score)) => format!(
            "Measured faster than the planned settings twice, so kept: {} (at least {:+.0}%).",
            labels.join(", "),
            (score - 1.0) * 100.0
        ),
    });
    if !chosen.unconfirmed.is_empty() {
        summary.push(format!(
            "Faster once, but not confirmed by a second run, so not kept: {}.",
            chosen.unconfirmed.join(", ")
        ));
    }
    if !chosen.unsettled.is_empty() {
        summary.push(format!(
            "Not judged, because the planned settings' own speed jumped around them each time: {}. Other work on this machine (a build, indexing, another model) is the usual cause; run `tune` again with it idle to measure them.",
            chosen.unsettled.join(", ")
        ));
    }
    summary.extend(drift_note(&chosen.baselines, minutes));

    let mut plan = chosen.plan;
    plan.notes.extend(summary.iter().cloned());
    Ok(Report {
        plan,
        prompt_tokens: chosen.measured.timed.prompt_tokens,
        measured: chosen.measured,
        trials: chosen.trials,
        summary,
        generated_tokens: n_predict,
    })
}

/// The trial loop without the servers: `measure` runs one set of settings
/// on the workload request, and `fits` is llama.cpp's memory check. If the
/// plan's first run generates under `too_slow` tokens per second, no
/// candidate is tried. Kept apart from [`run`] so its decisions can be
/// tested on a simulated machine.
fn select(
    plan: &LaunchPlan,
    changes: Vec<Change>,
    measure: &mut dyn FnMut(&LaunchPlan) -> Outcome,
    fits: &mut dyn FnMut(&LaunchPlan) -> Result<(), String>,
    too_slow: f64,
    progress: &mut dyn FnMut(&Trial),
) -> Result<Selection> {
    let mut log = Log {
        trials: Vec::new(),
        progress,
    };
    let mut outcome = measure(plan);
    if let Outcome::Interrupted(_) = outcome {
        log.push(Trial::baseline("planned settings", outcome));
        outcome = measure(plan);
    }
    let first = match outcome {
        Outcome::Measured(m) => m,
        Outcome::Failed(err) | Outcome::Skipped(err) | Outcome::Interrupted(err) => {
            anyhow::bail!("the planned settings did not run: {err}")
        }
    };
    log.push(Trial::baseline(
        "planned settings",
        Outcome::Measured(first.clone()),
    ));
    // Fail fast: the settings the trials change move speed by tens of
    // percent, so none can lift a plan running under half the floor to
    // it. Only a lighter quant or a smaller model can, and the trials vary
    // neither. Each one would cost a server run at this slow speed.
    if first.timed.generated_per_second < too_slow {
        return Ok(Selection {
            plan: plan.clone(),
            measured: first.clone(),
            kept: None,
            trials: log.trials,
            baselines: vec![first],
            unsettled: Vec::new(),
            unconfirmed: Vec::new(),
            too_slow: true,
        });
    }
    let mut baselines = vec![first];

    // Runs `candidate` if llama.cpp's estimate says it fits, then the plan
    // again, and judges the candidate against the plan runs either side.
    // A closure, so it can use `measure`, `fits` and `plan` without passing
    // them; `log` and `baselines` are passed in because the code around it
    // also uses them.
    let mut bracketed = |candidate: &LaunchPlan,
                         label: String,
                         change: Option<Change>,
                         log: &mut Log,
                         baselines: &mut Vec<Measured>|
     -> Attempt {
        let outcome = match fits(candidate) {
            Err(why) => Outcome::Skipped(why),
            Ok(()) => measure(candidate),
        };
        if matches!(outcome, Outcome::Skipped(_) | Outcome::Failed(_)) {
            // Nothing ran to compare, so the plan need not run again.
            log.push(Trial {
                change,
                label,
                outcome,
                verdict: None,
            });
            return Attempt::DidNotRun;
        }
        let before = baselines.last().expect("the first run succeeded").clone();
        // The plan runs again even after an interrupted candidate, so the
        // next candidate has a recent run before it.
        let again = measure(plan);
        let attempt = match (&outcome, &again) {
            (Outcome::Measured(m), Outcome::Measured(after)) => {
                Attempt::Compared(m.clone(), Verdict::of(m, &before, after))
            }
            // A comparison needs both plan runs either side.
            _ => Attempt::Interrupted,
        };
        log.push(Trial {
            change,
            label,
            outcome,
            verdict: match &attempt {
                Attempt::Compared(_, v) => Some(*v),
                _ => None,
            },
        });
        if let Outcome::Measured(a) = &again {
            baselines.push(a.clone());
        }
        log.push(Trial::baseline("planned settings, again", again));
        attempt
    };

    // Every candidate once, then again, in rounds, those still open. Later
    // rounds come minutes later, so a retry is unlikely to fall in the same
    // spell of other work as the first try.
    let mut tallies: Vec<(Change, Tally)> =
        changes.into_iter().map(|c| (c, Tally::default())).collect();
    for round in 0..MAX_ROUNDS {
        for (change, tally) in tallies.iter_mut().filter(|(_, t)| t.done.is_none()) {
            let mut candidate = plan.clone();
            change.apply(&mut candidate);
            let label = if round == 0 {
                change.label()
            } else {
                format!("{}, again", change.label())
            };
            tally.add(bracketed(
                &candidate,
                label,
                Some(change.clone()),
                &mut log,
                &mut baselines,
            ));
        }
    }

    // The best confirmed change of each kind.
    let mut winners: Vec<(Change, f64, Measured)> = Vec::new();
    let mut unsettled = Vec::new();
    let mut unconfirmed = Vec::new();
    for (change, tally) in tallies {
        match tally.done.unwrap_or(Finding::Unsettled) {
            Finding::Faster(score, m) => {
                match winners.iter_mut().find(|(c, ..)| c.kind() == change.kind()) {
                    Some(best) if best.1 >= score => {}
                    Some(best) => *best = (change, score, m),
                    None => winners.push((change, score, m)),
                }
            }
            Finding::Unsettled => unsettled.push(change.label()),
            Finding::Unconfirmed => unconfirmed.push(change.label()),
            Finding::NotFaster | Finding::DidNotRun => {}
        }
    }

    let Some((change, mut score, mut measured)) =
        winners.iter().max_by(|a, b| a.1.total_cmp(&b.1)).cloned()
    else {
        return Ok(Selection {
            plan: plan.clone(),
            measured: fastest_run(&baselines),
            kept: None,
            trials: log.trials,
            baselines,
            unsettled,
            unconfirmed,
            too_slow: false,
        });
    };
    let mut chosen = plan.clone();
    change.apply(&mut chosen);
    let mut kept = vec![change.label()];
    if winners.len() > 1 {
        // The winners together, judged the same way, and kept only if they
        // beat the best of them alone.
        let mut combined = plan.clone();
        for (c, ..) in &winners {
            c.apply(&mut combined);
        }
        let labels: Vec<String> = winners.iter().map(|(c, ..)| c.label()).collect();
        let mut tally = Tally::default();
        while tally.done.is_none() {
            let label = if tally.rounds == 0 {
                format!("together: {}", labels.join(", "))
            } else {
                "together, again".to_owned()
            };
            tally.add(bracketed(&combined, label, None, &mut log, &mut baselines));
        }
        if let Some(Finding::Faster(s, m)) = tally.done
            && s > score
        {
            chosen = combined;
            measured = m;
            score = s;
            kept = labels;
        }
    }
    Ok(Selection {
        plan: chosen,
        measured,
        kept: Some((kept, score)),
        trials: log.trials,
        baselines,
        unsettled,
        unconfirmed,
        too_slow: false,
    })
}

/// The fastest of `runs`. Other work on a machine only ever slows a run, so
/// the fastest run is the one it disturbed least, and the minimum time is
/// a better estimate than the median or the mean (J. Chen and J. Revels,
/// "Robust benchmarking in noisy environments", IEEE HPEC 2016).
fn fastest_run(runs: &[Measured]) -> Measured {
    // Ranked by the score, so a run is not chosen for one fast measure
    // while the other was badly disturbed.
    let first = &runs[0];
    runs.iter()
        .max_by(|a, b| a.score_against(first).total_cmp(&b.score_against(first)))
        .expect("the plan ran at least once")
        .clone()
}

/// How far the plan's own speed moved over the trials. Useful beyond the
/// trials: the later runs are closer to what a long session sees.
fn drift_note(runs: &[Measured], minutes: f64) -> Option<String> {
    let [first, .., last] = runs else {
        return None;
    };
    let speed = |m: &Measured| m.timed.generated_per_second;
    let (low, high) = runs
        .iter()
        .map(speed)
        .fold((f64::INFINITY, 0.0_f64), |(lo, hi), s| {
            (lo.min(s), hi.max(s))
        });
    let mut note = format!(
        "The planned settings generated {low:.1} to {high:.1} tok/s over {} runs in {minutes:.0} minutes (first {:.1}, last {:.1}).",
        runs.len(),
        speed(first),
        speed(last)
    );
    if speed(last) < speed(first) * (1.0 - MIN_GAIN) {
        note.push_str(
            " Speed fell as the runs went on (power or heat limits, or other work on this machine), so long sessions may see the later figures. Each setting was judged against the planned runs just before and after it, so the slowdown did not decide what was kept.",
        );
    }
    Some(note)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emitter::tests_support::plan;
    use crate::hardware::{CpuInfo, GIB, MemoryInfo};

    fn hw(os: Os, arch: Arch, backend: Backend) -> HardwareProfile {
        HardwareProfile {
            os,
            arch,
            cpu: CpuInfo {
                brand: "test".into(),
                physical_cores: 12,
                performance_cores: 8,
                logical_cores: 12,
            },
            memory: MemoryInfo {
                total_bytes: 64 * GIB,
                available_bytes: 48 * GIB,
            },
            gpus: Vec::new(),
            backend,
            notes: Vec::new(),
        }
    }

    fn meta() -> ModelMetadata {
        serde_json::from_str::<serde_json::Value>(include_str!(
            "../testdata/models/llama-3.1-8b.json"
        ))
        .ok()
        .and_then(|v| serde_json::from_value(v["candidate"]["metadata"].clone()).ok())
        .expect("fixture metadata")
    }

    #[test]
    fn every_change_does_what_it_says() {
        let base = plan();
        for change in [
            Change::Cache(KvCacheType::F16),
            Change::MicroBatch(2048),
            Change::Threads(5),
            Change::Draft(Some(3)),
            Change::Draft(None),
            Change::Placement {
                gpu_layers: 30,
                tensor_split: None,
                tensor_overrides: Vec::new(),
            },
        ] {
            let mut p = base.clone();
            change.apply(&mut p);
            assert_ne!(p, base, "{} changed nothing", change.label());
            // Only the named setting moves.
            let mut back = p.clone();
            back.kv_cache_type = base.kv_cache_type;
            back.ubatch = base.ubatch;
            back.threads = base.threads;
            back.spec_draft_max = base.spec_draft_max;
            back.mtp = base.mtp;
            back.gpu_layers = base.gpu_layers;
            back.tensor_split = base.tensor_split.clone();
            back.tensor_overrides = base.tensor_overrides.clone();
            back.predicted_tps = base.predicted_tps;
            assert_eq!(back, base, "{} changed more", change.label());
        }
    }

    #[test]
    fn trials_respect_the_hard_rules() {
        let meta = meta();
        // Windows ARM64 keeps physical cores - 2 threads (AGENTS.md), so its
        // thread count is never varied, even running all on the CPU.
        let mut cpu_plan = plan();
        cpu_plan.backend = Backend::Cpu;
        let arm = hw(Os::Windows, Arch::Aarch64, Backend::Cpu);
        assert!(
            !variations(&cpu_plan, &arm, &meta)
                .iter()
                .any(|c| matches!(c, Change::Threads(_)))
        );
        // Elsewhere, CPU work makes threads worth trying, never the count
        // already planned.
        let mac = hw(Os::Macos, Arch::Aarch64, Backend::Cpu);
        let threads: Vec<_> = variations(&cpu_plan, &mac, &meta)
            .into_iter()
            .filter_map(|c| match c {
                Change::Threads(n) => Some(n),
                _ => None,
            })
            .collect();
        assert!(!threads.is_empty() && !threads.contains(&cpu_plan.threads));
        assert!(threads.iter().all(|n| (1..=12).contains(n)));
    }

    #[test]
    fn only_settings_that_apply_are_tried() {
        let meta = meta();
        let gpu = hw(Os::Macos, Arch::Aarch64, Backend::Metal);
        // All on the GPU: threads do not matter.
        let mut p = plan();
        p.memory.host_reads_per_token = 0;
        p.mtp = false;
        p.kv_cache_type = KvCacheType::F16;
        let v = variations(&p, &gpu, &meta);
        assert!(!v.iter().any(|c| matches!(c, Change::Threads(_))));
        // No MTP layers in use: no draft lengths.
        assert!(!v.iter().any(|c| matches!(c, Change::Draft(_))));
        // An f16 cache that could be q8_0 is tried as q8_0.
        assert!(v.contains(&Change::Cache(KvCacheType::Q8_0)));
        // Without flash attention llama.cpp builds no quantized cache.
        p.flash_attn = false;
        assert!(
            !variations(&p, &gpu, &meta)
                .iter()
                .any(|c| matches!(c, Change::Cache(_)))
        );
        // With MTP, other draft lengths and drafting off are tried.
        p.mtp = true;
        let drafts: Vec<_> = variations(&p, &gpu, &meta)
            .into_iter()
            .filter(|c| matches!(c, Change::Draft(_)))
            .collect();
        assert_eq!(drafts.len(), 3);
        assert!(drafts.contains(&Change::Draft(None)));
    }

    #[test]
    fn scores_weigh_generation_over_prefill() {
        let m = |pp: f64, tg: f64| Measured {
            load_seconds: 1.0,
            timed: Timed {
                prompt_tokens: 4096,
                prompt_per_second: pp,
                generated_tokens: 256,
                generated_per_second: tg,
                draft: None,
            },
        };
        let base = m(1000.0, 40.0);
        assert!((base.score_against(&base) - 1.0).abs() < 1e-12);
        // 10% faster generation outweighs 10% slower prefill.
        assert!(m(900.0, 44.0).score_against(&base) > 1.0);
        // Doubling prefill alone is worth +30%.
        assert!((m(2000.0, 40.0).score_against(&base) - 1.3).abs() < 1e-12);
    }

    #[test]
    fn requests_take_seconds_on_any_machine() {
        // From a machine reading 1 prompt token a second to one reading
        // 20000, and generating 0.5 to 300 tokens a second.
        for pp in [1.0, 6.0, 50.0, 300.0, 2000.0, 20000.0] {
            for tg in [0.5, 4.4, 15.0, 60.0, 300.0] {
                let quick = Timed {
                    prompt_tokens: 400,
                    prompt_per_second: pp,
                    generated_tokens: 32,
                    generated_per_second: tg,
                    draft: None,
                };
                let (tokens, n_predict) = request_size(&quick, 65_536);
                let case = format!("{pp} / {tg} tok/s: {tokens} + {n_predict} tokens");
                // No request is longer than the stretch allows...
                assert!(
                    tokens as f64 / pp <= PREFILL_SECONDS * MAX_STRETCH + 1e-9,
                    "{case}"
                );
                assert!(
                    f64::from(n_predict) / tg <= GENERATE_SECONDS * MAX_STRETCH + 1e-9,
                    "{case}"
                );
                // ...and where the minimum sizes fit in it, they are kept.
                if pp * PREFILL_SECONDS * MAX_STRETCH >= MIN_PROMPT_TOKENS {
                    assert!(tokens as f64 >= MIN_PROMPT_TOKENS, "{case}");
                }
                if tg * GENERATE_SECONDS * MAX_STRETCH >= MIN_GENERATED_TOKENS {
                    assert!(f64::from(n_predict) >= MIN_GENERATED_TOKENS, "{case}");
                }
                assert!(tokens >= 1 && n_predict >= 1, "{case}");
            }
        }
        // Never more than half the context.
        let fast = Timed {
            prompt_tokens: 400,
            prompt_per_second: 20000.0,
            generated_tokens: 32,
            generated_per_second: 100.0,
            draft: None,
        };
        assert!(request_size(&fast, 4096).0 <= 2048);
    }

    #[test]
    fn a_plan_far_below_the_floor_is_not_tuned() {
        let plan = base_plan();
        // The planned settings generate `tg` tok/s; trials stop below 7.5.
        let run = |tg: f64| {
            let mut runs = 0;
            let mut measure = |_: &LaunchPlan| {
                runs += 1;
                Outcome::Measured(Measured {
                    load_seconds: 1.0,
                    timed: Timed {
                        prompt_tokens: 100,
                        prompt_per_second: 6.0,
                        generated_tokens: 88,
                        generated_per_second: tg,
                        draft: None,
                    },
                })
            };
            let mut fits = |_: &LaunchPlan| Ok(());
            let chosen = select(
                &plan,
                every_kind(),
                &mut measure,
                &mut fits,
                7.5,
                &mut |_| {},
            )
            .expect("the plan runs");
            (chosen, runs)
        };
        // Under it: one run, no candidates, the plan as it was.
        let (chosen, runs) = run(4.4);
        assert!(chosen.too_slow);
        assert_eq!(runs, 1);
        assert_eq!(chosen.trials.len(), 1);
        assert_eq!(chosen.plan, plan);
        // Over it: the candidates are tried.
        let (chosen, runs) = run(8.0);
        assert!(!chosen.too_slow);
        assert!(runs > 1);
    }

    /// Runs the trial loop on a simulated machine: `speed` gives a plan's
    /// true (prefill, generation) speeds, and `machine(k)` scales run `k`
    /// (from 0), for drift or a spell of other work; 0 means the computer
    /// slept through it. Returns the selection and how many runs it made.
    fn simulate_on(
        plan: &LaunchPlan,
        changes: Vec<Change>,
        speed: impl Fn(&LaunchPlan) -> (f64, f64),
        fits: impl Fn(&LaunchPlan) -> bool,
        machine: impl Fn(usize) -> f64,
    ) -> (Selection, usize) {
        let mut runs = 0;
        let mut measure = |p: &LaunchPlan| {
            let machine = machine(runs);
            runs += 1;
            if machine == 0.0 {
                return Outcome::Interrupted("slept".to_owned());
            }
            let (pp, tg) = speed(p);
            Outcome::Measured(Measured {
                load_seconds: 1.0,
                timed: Timed {
                    prompt_tokens: 4096,
                    prompt_per_second: pp * machine,
                    generated_tokens: 256,
                    generated_per_second: tg * machine,
                    draft: None,
                },
            })
        };
        let mut check = |p: &LaunchPlan| {
            if fits(p) {
                Ok(())
            } else {
                Err("over budget".to_owned())
            }
        };
        let chosen = select(plan, changes, &mut measure, &mut check, 0.0, &mut |_| {})
            .expect("the plan runs");
        (chosen, runs)
    }

    /// [`simulate_on`] a machine whose every run is slower than the one
    /// before by the fraction `drift` (negative: faster), as a machine
    /// settling under power or heat limits does.
    fn simulate(
        plan: &LaunchPlan,
        changes: Vec<Change>,
        speed: impl Fn(&LaunchPlan) -> (f64, f64),
        fits: impl Fn(&LaunchPlan) -> bool,
        drift: f64,
    ) -> (Selection, usize) {
        simulate_on(plan, changes, speed, fits, |k| (1.0 - drift).powi(k as i32))
    }

    fn base_plan() -> LaunchPlan {
        let mut p = plan();
        p.kv_cache_type = KvCacheType::F16;
        p.ubatch = None;
        p.mtp = true;
        p.spec_draft_max = 2;
        p
    }

    fn every_kind() -> Vec<Change> {
        vec![
            Change::Cache(KvCacheType::Q8_0),
            Change::MicroBatch(1024),
            Change::MicroBatch(2048),
            Change::Threads(4),
            Change::Draft(Some(1)),
            Change::Draft(None),
        ]
    }

    // Drifts up to the steepest seen on real hardware: none, slow, the
    // M2 Max's fall from 50 to 28 tok/s over 13 runs in one tune (4.4% per
    // run), and a machine that speeds up as it warms its caches.
    const DRIFTS: [f64; 4] = [0.0, 0.02, 0.044, -0.03];

    #[test]
    fn drift_alone_never_makes_a_setting_win() {
        let base = base_plan();
        for drift in DRIFTS {
            // Every setting runs exactly as fast as the plan.
            let (chosen, _) = simulate(&base, every_kind(), |_| (600.0, 50.0), |_| true, drift);
            assert!(
                chosen.kept.is_none(),
                "drift {drift}: kept {:?}",
                chosen.kept
            );
            assert_eq!(chosen.plan, base, "drift {drift}");
        }
    }

    #[test]
    fn faster_settings_win_despite_drift() {
        let base = base_plan();
        // A q8_0 cache generates 20% faster (+14% score), micro-batch 2048
        // reads prompts 60% faster (+18%), and drafting off halves
        // generation. Together they gain both. (Under the steepest drift a
        // gain must clear 6% plus half the 9% between neighbouring plan
        // runs, so smaller gains are not expected to show there.)
        let speed = |p: &LaunchPlan| {
            let mut pp = 600.0;
            let mut tg = 50.0;
            if p.kv_cache_type == KvCacheType::Q8_0 {
                tg *= 1.2;
            }
            if p.ubatch == Some(2048) {
                pp *= 1.6;
            }
            if !p.mtp {
                tg *= 0.5;
            }
            (pp, tg)
        };
        for drift in DRIFTS {
            let (chosen, _) = simulate(&base, every_kind(), speed, |_| true, drift);
            let p = &chosen.plan;
            assert_eq!(p.kv_cache_type, KvCacheType::Q8_0, "drift {drift}");
            assert_eq!(p.ubatch, Some(2048), "drift {drift}");
            assert!(
                p.mtp && p.spec_draft_max == base.spec_draft_max,
                "drift {drift}"
            );
            assert_eq!(p.threads, base.threads, "drift {drift}");
        }
    }

    #[test]
    fn a_combination_must_beat_the_best_single_change() {
        let base = base_plan();
        // Each change alone generates faster (q8_0 by 28%, one-token drafts
        // by 20%, both clear of the drift's allowance), but together they
        // are no faster than the plan, as when two changes relieve the same
        // bottleneck differently.
        let speed = |p: &LaunchPlan| match (p.kv_cache_type == KvCacheType::Q8_0, p.spec_draft_max)
        {
            (true, 1) => (600.0, 50.0),
            (true, _) => (600.0, 64.0),
            (false, 1) => (600.0, 60.0),
            _ => (600.0, 50.0),
        };
        for drift in DRIFTS {
            let (chosen, _) = simulate(&base, every_kind(), speed, |_| true, drift);
            assert!(
                chosen
                    .trials
                    .iter()
                    .any(|t| t.label.starts_with("together")),
                "drift {drift}: the combination was not tried"
            );
            // The best single change stays; the combination does not.
            assert_eq!(
                chosen.plan.kv_cache_type,
                KvCacheType::Q8_0,
                "drift {drift}"
            );
            assert_eq!(
                chosen.plan.spec_draft_max, base.spec_draft_max,
                "drift {drift}"
            );
        }
    }

    #[test]
    fn a_spell_of_other_work_neither_makes_nor_hides_a_winner() {
        let base = base_plan();
        let changes = || vec![Change::Cache(KvCacheType::Q8_0), Change::MicroBatch(1024)];
        // A q8_0 cache generates 20% faster; micro-batch 1024 changes nothing.
        let faster = |p: &LaunchPlan| {
            let q8 = p.kv_cache_type == KvCacheType::Q8_0;
            (600.0, if q8 { 60.0 } else { 50.0 })
        };
        let same = |_: &LaunchPlan| (600.0, 50.0);
        // Runs: 0 plan, 1 q8_0, 2 plan, 3 micro-batch, 4 plan, then later
        // rounds. Spells as seen in real tunes: a first run 40% faster than
        // the rest, as machines often start before power or heat limits
        // apply; one plan run 40% slower; and one candidate run spared by
        // work that slowed everything around it, as when a run measured
        // 11 tok/s between plan runs of 7 and 8 while the machine could do 74.
        let fast_start = |k: usize| if k == 0 { 1.4 } else { 1.0 };
        let slow_plan_run = |k: usize| if k == 2 { 0.6 } else { 1.0 };
        let lucky_run = |k: usize| if k == 1 { 1.5 } else { 1.0 };
        // And the computer sleeping through a candidate's run, or through
        // the plan run after it.
        let slept_candidate = |k: usize| if k == 1 { 0.0 } else { 1.0 };
        let slept_plan_run = |k: usize| if k == 2 { 0.0 } else { 1.0 };
        let spells: [(&str, &dyn Fn(usize) -> f64); 5] = [
            ("fast start", &fast_start),
            ("slow plan run", &slow_plan_run),
            ("lucky run", &lucky_run),
            ("slept through a candidate", &slept_candidate),
            ("slept through a plan run", &slept_plan_run),
        ];
        for (name, machine) in spells {
            let (chosen, _) = simulate_on(&base, changes(), faster, |_| true, machine);
            assert_eq!(chosen.plan.kv_cache_type, KvCacheType::Q8_0, "{name}");
            assert_eq!(chosen.plan.ubatch, base.ubatch, "{name}");
            let (chosen, _) = simulate_on(&base, changes(), same, |_| true, machine);
            assert!(chosen.kept.is_none(), "{name}: kept {:?}", chosen.kept);
        }
        // A machine that never settles leaves the settings unjudged, says
        // so, and keeps the plan.
        let erratic = |k: usize| if k % 4 == 2 { 0.6 } else { 1.0 };
        let (chosen, _) = simulate_on(&base, changes(), same, |_| true, erratic);
        assert!(chosen.kept.is_none(), "kept {:?}", chosen.kept);
        assert_eq!(chosen.unsettled.len(), 2, "{:?}", chosen.unsettled);
    }

    #[test]
    fn opposite_moves_in_prefill_and_generation_are_not_steady() {
        // Plan runs either side of a candidate: generation up 12%, prefill
        // halved. Their scores are within 6% of each other, but the machine
        // was anything but steady, so the comparison must not count.
        let m = |pp: f64, tg: f64| Measured {
            load_seconds: 1.0,
            timed: Timed {
                prompt_tokens: 4096,
                prompt_per_second: pp,
                generated_tokens: 256,
                generated_per_second: tg,
                draft: None,
            },
        };
        let (before, after) = (m(159.0, 7.2), m(82.0, 8.1));
        assert!((after.score_against(&before) - 1.0).abs() < MIN_GAIN);
        let v = Verdict::of(&m(281.0, 11.2), &before, &after);
        assert!(!v.steady() && !v.wins(), "{v:?}");
    }

    #[test]
    fn every_candidate_runs_between_two_plan_runs() {
        let base = base_plan();
        // llama.cpp's estimate rejects micro-batch 2048: it is not run.
        let fits = |p: &LaunchPlan| p.ubatch != Some(2048);
        let (chosen, runs) = simulate(&base, every_kind(), |_| (600.0, 50.0), fits, 0.03);
        let is_plan = |t: &Trial| t.change.is_none() && t.verdict.is_none();
        let trials = &chosen.trials;
        assert!(is_plan(&trials[0]) && is_plan(&trials[trials.len() - 1]));
        // A skipped candidate made no run, so the runs either side of a
        // candidate are the nearest entries that are not skipped.
        let ran = |t: &&Trial| !matches!(t.outcome, Outcome::Skipped(_));
        let mut candidates = 0;
        for (i, t) in trials.iter().enumerate() {
            match &t.outcome {
                Outcome::Measured(_) if !is_plan(t) => {
                    candidates += 1;
                    let before = trials[..i].iter().rev().find(ran);
                    let after = trials[i + 1..].iter().find(ran);
                    assert!(
                        before.is_some_and(is_plan) && after.is_some_and(is_plan),
                        "{}",
                        t.label
                    );
                }
                Outcome::Skipped(_) => assert_eq!(t.change, Some(Change::MicroBatch(2048))),
                _ => {}
            }
        }
        // Each setting that fits ran at least once, retries come on top.
        assert!(candidates >= every_kind().len() - 1);
        // One plan run to start, then one candidate and one plan run each.
        assert_eq!(runs, 1 + 2 * candidates);
        assert_eq!(chosen.baselines.len(), 1 + candidates);
    }

    #[test]
    fn each_measure_takes_its_least_disturbed_reading() {
        let t = |pp: f64, tg: f64, accepted: u64| Timed {
            prompt_tokens: 2048,
            prompt_per_second: pp,
            generated_tokens: 256,
            generated_per_second: tg,
            draft: Some((100, accepted)),
        };
        // Other work slowed the prefill of one request and the generation
        // of another: the best of each is kept, with the draft acceptance
        // that came with the best generation.
        let best = best_of(
            best_of(t(780.0, 50.0, 70), t(400.0, 74.0, 80)),
            t(783.0, 60.0, 75),
        );
        assert_eq!(best.prompt_per_second, 783.0);
        assert_eq!(best.generated_per_second, 74.0);
        assert_eq!(best.draft, Some((100, 80)));
    }

    #[test]
    fn test_prompts_do_not_repeat() {
        // Repeated text would let MTP guess every token and flatter it.
        let blocks: Vec<String> = (0..200).map(code_block).collect();
        let mut unique = blocks.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), blocks.len());
    }
}
