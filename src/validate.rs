//! Checks a plan with llama.cpp itself before the launcher is written.
//!
//! 1. [`fit_print`]: `llama-fit-params --fit-print on` with the plan's exact
//!    flags prints llama.cpp's own memory estimate per device, which is
//!    compared with the solver's budgets. It reads only the model header.
//! 2. [`fit_placement`]: if the plan does not fit, `llama-fit-params`
//!    without the placement flags and with the solver's `--fit-target`
//!    margins finds llama.cpp's own placement, used as the fallback.
//! 3. [`live_check`]: starts `llama-server` on 127.0.0.1 with the launcher's
//!    command line, generates 128 tokens, and reports the measured speeds.
//!    [`TestServer`] does the starting and timing, for `trial.rs` too.

use std::fs::File;
use std::net::TcpListener;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::json;

use crate::emitter::{self, HOST, LaunchSpec};
use crate::gguf::ModelMetadata;
use crate::hardware::MIB;
use crate::solver::{self, LaunchPlan, SERVER_SLOTS};

/// llama.cpp's estimate for one device, in MiB.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceUse {
    /// `MTL0`, `CUDA1`, … or `Host` for system RAM.
    pub device: String,
    pub model_mib: u64,
    pub context_mib: u64,
    pub compute_mib: u64,
    /// The MTP draft context, which llama-fit-params leaves out; see
    /// [`add_draft_context`].
    pub draft_mib: u64,
}

impl DeviceUse {
    pub fn total_bytes(&self) -> u64 {
        (self.model_mib + self.context_mib + self.compute_mib + self.draft_mib) * MIB
    }
}

/// Parses `--fit-print` output: one `NAME model context compute` line per
/// device, then `Host …`. Log lines (which go to stderr anyway) are skipped.
pub fn parse_fit_print(text: &str) -> Vec<DeviceUse> {
    text.lines()
        .filter_map(|line| {
            let parts: Vec<&str> = line.split_whitespace().collect();
            let [device, model, context, compute] = parts.as_slice() else {
                return None;
            };
            Some(DeviceUse {
                device: (*device).to_owned(),
                model_mib: model.parse().ok()?,
                context_mib: context.parse().ok()?,
                compute_mib: compute.parse().ok()?,
                draft_mib: 0,
            })
        })
        .collect()
}

/// The placement `llama-fit-params` chose: `-c N -ngl N [-ts a,b] [-ot "…"]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FitArgs {
    pub context_tokens: u32,
    pub gpu_layers: u32,
    pub tensor_split: Option<Vec<u32>>,
    pub tensor_overrides: Vec<String>,
}

pub fn parse_fit_args(text: &str) -> Option<FitArgs> {
    let line = text
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with("-c "))?;
    let mut words = line.split_whitespace();
    let mut fit = FitArgs {
        context_tokens: 0,
        gpu_layers: 0,
        tensor_split: None,
        tensor_overrides: Vec::new(),
    };
    while let Some(flag) = words.next() {
        match flag {
            "-c" => fit.context_tokens = words.next()?.parse().ok()?,
            "-ngl" => fit.gpu_layers = words.next()?.parse().ok()?,
            "-ts" => {
                fit.tensor_split = Some(
                    words
                        .next()?
                        .split(',')
                        .map(str::parse)
                        .collect::<Result<_, _>>()
                        .ok()?,
                );
            }
            "-ot" => {
                // The rest of the line is one quoted, comma-separated list.
                let rest: Vec<&str> = words.by_ref().collect();
                let list = rest.join(" ");
                fit.tensor_overrides = list
                    .trim_matches('"')
                    .split(',')
                    .map(str::to_owned)
                    .collect();
            }
            _ => return None,
        }
    }
    Some(fit)
}

fn run_fit_params(exe: &Path, args: &[String]) -> Result<String> {
    let output = Command::new(exe)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("starting {}", exe.display()))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: Vec<&str> = stderr.lines().rev().take(12).collect();
        bail!(
            "llama-fit-params failed ({}):\n{}",
            output.status,
            tail.into_iter().rev().collect::<Vec<_>>().join("\n")
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Adds the MTP draft context to llama.cpp's estimate. With
/// `--spec-type draft-mtp` the server creates a second context on the same
/// model (common/speculative.cpp), and fits it together with the main one
/// when it places the model itself (`common_fit_extra_model`), but
/// llama-fit-params passes no extra model to the fitter and `--fit-print`
/// takes none (tools/fit-params/fit-params.cpp, b12977), so its figures
/// leave the draft context out. A Qwen4 plan that fit that estimate then
/// failed to load: the draft context's compute buffer needed 1879 MiB on a
/// GPU with about 2 GiB to spare.
///
/// The draft context has the context length and micro-batch of the main
/// one and runs one block of the same kind plus the output layer, so its
/// compute buffer is about the size of the main context's on the same
/// device (1879 MiB against llama.cpp's 1673 MiB there): the buffer is
/// sized by its largest step and the inputs that persist through the graph,
/// such as the attention mask, which grows with the context. Its cache is
/// one attention layer per MTP block. It sits on the device holding the MTP
/// block, the last GPU with weights (or system RAM with no GPU).
pub fn add_draft_context(uses: &mut [DeviceUse], plan: &LaunchPlan, meta: &ModelMetadata) {
    if !plan.mtp {
        return;
    }
    let gpu = uses
        .iter()
        .rposition(|u| u.device != "Host" && u.model_mib > 0);
    let host = uses.iter().position(|u| u.device == "Host");
    if let Some(i) = gpu.or(host) {
        let cache = solver::mtp_cache_bytes(meta, plan.context_tokens, plan.kv_cache_type);
        uses[i].draft_mib = cache.div_ceil(MIB) + uses[i].compute_mib;
    }
}

/// llama.cpp's memory estimate for the plan exactly as the launcher pins
/// it, plus the MTP draft context ([`add_draft_context`]).
pub fn fit_print(
    exe: &Path,
    plan: &LaunchPlan,
    model: &Path,
    meta: &ModelMetadata,
) -> Result<Vec<DeviceUse>> {
    // llama-fit-params does not accept `--kv-unified` (common/arg.cpp lists
    // it for the server, not this tool), so it sizes one cache per slot. The
    // total is the same for full attention and slightly larger for sliding
    // windows ((slots − 1) extra micro-batches), which errs on the safe side.
    let mut args = emitter::placement_args(plan, model);
    args.extend([
        "-np".to_owned(),
        SERVER_SLOTS.to_string(),
        "--fit-print".to_owned(),
        "on".to_owned(),
    ]);
    let mut uses = parse_fit_print(&run_fit_params(exe, &args)?);
    if uses.is_empty() {
        bail!("llama-fit-params printed no memory estimate");
    }
    add_draft_context(&mut uses, plan, meta);
    Ok(uses)
}

/// A device where llama.cpp expects more than the budget the plan promised.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Overrun {
    pub device: String,
    /// Position in `plan.memory.devices` (and `plan.fit_target_mib`);
    /// `None` for system RAM.
    pub gpu: Option<usize>,
    pub needed_bytes: u64,
    pub usable_bytes: u64,
}

/// Compares llama.cpp's estimate with the plan's budgets. GPU lines come in
/// device order, the same order as `plan.memory.devices`; the last line is
/// system RAM.
pub fn overruns(uses: &[DeviceUse], plan: &LaunchPlan) -> Vec<Overrun> {
    let mut out = Vec::new();
    let (gpus, host): (Vec<&DeviceUse>, Vec<&DeviceUse>) =
        uses.iter().partition(|u| u.device != "Host");
    for (i, (used, planned)) in gpus.iter().zip(&plan.memory.devices).enumerate() {
        if used.total_bytes() > planned.usable_bytes {
            out.push(Overrun {
                device: format!("{} ({})", used.device, planned.name),
                gpu: Some(i),
                needed_bytes: used.total_bytes(),
                usable_bytes: planned.usable_bytes,
            });
        }
    }
    if let Some(host) = host.first()
        && plan.memory.host_usable_bytes > 0
    {
        // With lazy loading, weights are paged in from disk as needed, so
        // only the context and compute buffers must stay resident.
        let needed = if plan.mmap_lazy_load {
            (host.context_mib + host.compute_mib) * MIB
        } else {
            host.total_bytes()
        };
        if needed > plan.memory.host_usable_bytes {
            out.push(Overrun {
                device: "system RAM".to_owned(),
                gpu: None,
                needed_bytes: needed,
                usable_bytes: plan.memory.host_usable_bytes,
            });
        }
    }
    out
}

/// llama.cpp's own placement for the plan's context and cache settings,
/// keeping the solver's per-GPU margins free, and checked against the same
/// estimate as the plan ([`fit_print`]). The fitter cannot see the MTP draft
/// context (see [`add_draft_context`]), so where its placement leaves a GPU
/// over budget, that GPU's margin grows by the overrun and the fitter runs
/// again, up to [`REFITS`] times. The last placement is returned either way;
/// the server's own load is the final check.
pub fn fit_placement(
    exe: &Path,
    plan: &LaunchPlan,
    model: &Path,
    meta: &ModelMetadata,
) -> Result<FitArgs> {
    let mut margins = plan.fit_target_mib.clone();
    let mut fit = fitter(exe, plan, model, &margins)?;
    for _ in 0..REFITS {
        let mut placed = plan.clone();
        apply(&mut placed, &fit);
        let over = overruns(&fit_print(exe, &placed, model, meta)?, &placed);
        let mut grew = false;
        for o in &over {
            if let Some(margin) = o.gpu.and_then(|i| margins.get_mut(i)) {
                *margin += (o.needed_bytes - o.usable_bytes).div_ceil(MIB);
                grew = true;
            }
        }
        if !grew {
            break;
        }
        // A fitter that cannot keep the larger margins free fails; the
        // placement before it stands.
        match fitter(exe, plan, model, &margins) {
            Ok(next) => fit = next,
            Err(_) => break,
        }
    }
    Ok(fit)
}

/// How many times [`fit_placement`] asks the fitter again with larger margins.
const REFITS: usize = 2;

/// One run of llama.cpp's fitter for the plan's context and cache settings,
/// keeping `margins_mib` free on each GPU.
fn fitter(exe: &Path, plan: &LaunchPlan, model: &Path, margins_mib: &[u64]) -> Result<FitArgs> {
    let mut args = vec![
        "-m".to_owned(),
        model.to_string_lossy().into_owned(),
        "-c".to_owned(),
        plan.context_tokens.to_string(),
        "-fa".to_owned(),
        if plan.flash_attn { "on" } else { "off" }.to_owned(),
        "-ctk".to_owned(),
        plan.kv_cache_type.as_flag().to_owned(),
        "-ctv".to_owned(),
        plan.kv_cache_type.as_flag().to_owned(),
        "-np".to_owned(),
        SERVER_SLOTS.to_string(),
    ];
    if let Some(ubatch) = plan.ubatch {
        args.extend(["-ub".to_owned(), ubatch.to_string()]);
    }
    if !margins_mib.is_empty() {
        args.push("--fit-target".to_owned());
        args.push(
            margins_mib
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    let stdout = run_fit_params(exe, &args)?;
    parse_fit_args(&stdout)
        .with_context(|| format!("unexpected llama-fit-params output: {stdout:?}"))
}

/// Puts the fitter's placement into `plan`, without a note.
fn apply(plan: &mut LaunchPlan, fit: &FitArgs) {
    plan.gpu_layers = fit.gpu_layers;
    // The prediction was for the solver's placement, not this one.
    plan.predicted_tps = None;
    plan.tensor_split = fit.tensor_split.clone();
    plan.tensor_overrides = fit.tensor_overrides.clone();
    plan.context_tokens = fit.context_tokens.max(1).min(plan.context_tokens);
}

/// Replaces the plan's placement with llama.cpp's.
pub fn adopt(plan: &mut LaunchPlan, fit: FitArgs) {
    plan.notes.push(format!(
        "llama.cpp's fitter placed the model (-ngl {}{}) because the planned placement did not fit its estimate.",
        fit.gpu_layers,
        fit.tensor_split
            .as_ref()
            .map(|ts| format!(" -ts {}", ts.iter().map(u32::to_string).collect::<Vec<_>>().join(",")))
            .unwrap_or_default()
    ));
    apply(plan, &fit);
}

// ---------------------------------------------------------------------------
// Live check
// ---------------------------------------------------------------------------

/// Kills the server when dropped, so an error or Ctrl-C path cannot leave
/// it running. `Drop` runs on every exit from the owning scope.
struct ServerGuard(Child);

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[derive(Deserialize)]
struct Timings {
    prompt_n: u64,
    prompt_per_second: f64,
    predicted_n: u64,
    predicted_per_second: f64,
    draft_n: Option<u64>,
    draft_n_accepted: Option<u64>,
}

#[derive(Deserialize)]
struct Completion {
    timings: Timings,
}

/// A free loopback port. Another process could take it before the server
/// binds it; the server then fails to start and the error says so.
fn free_port() -> Result<u16> {
    Ok(TcpListener::bind((HOST, 0))?.local_addr()?.port())
}

/// Why a request failed, from what the server answered (`what`, such as
/// `HTTP 500: Compute error.`) and its whole log. The first line of the
/// error is what progress output shows, so it also carries the log's error
/// line that names memory, if there is one: when macOS cannot supply the
/// memory a plan needs, Metal fails mid-request with `Insufficient Memory`,
/// and the server answers only "Compute error.".
fn request_error(what: &str, log: &str) -> RequestError {
    // llama.cpp's log lines read `<time> <level> <text>`; `E` is an error.
    let cause = log.lines().find_map(|line| {
        let mut parts = line.splitn(3, ' ');
        let (_time, level, text) = (parts.next()?, parts.next()?, parts.next()?);
        let lower = text.to_ascii_lowercase();
        (level == "E" && (lower.contains("memory") || lower.contains("alloc"))).then(|| text.trim())
    });
    let mut message = format!("test generation failed: {what}");
    if let Some(cause) = cause {
        message.push_str(&format!(" ({cause})"));
    }
    let lines: Vec<&str> = log.lines().collect();
    RequestError {
        message,
        tail: lines[lines.len().saturating_sub(15)..].join("\n"),
        failure: diagnose(log),
    }
}

/// `HTTP 500: Compute error.`: the status and llama-server's own message
/// (tools/server/server-common.cpp, `format_error_response`), or the body
/// as it is when it is not that JSON.
fn http_failure(status: u16, body: &str) -> String {
    let message = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
        .unwrap_or_else(|| body.trim().to_owned());
    if message.is_empty() {
        format!("HTTP {status}")
    } else {
        format!("HTTP {status}: {message}")
    }
}

/// A server's log as text, empty if it cannot be read. llama.cpp writes
/// bytes, not checked text, and one byte that is not UTF-8 must not hide
/// the rest: `read_to_string` then fails for the whole file, and reading
/// line by line stops at that line, before the errors at the end. So such
/// bytes become U+FFFD instead.
fn read_log(path: &Path) -> String {
    std::fs::read(path)
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
        .unwrap_or_default()
}

fn log_tail(path: &Path, lines: usize) -> String {
    let text = read_log(path);
    let all: Vec<&str> = text.lines().collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

/// What a server's log says about why it failed, while loading the model
/// or while answering a request.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ServerFailure {
    /// llama.cpp's name of a device that ran out of memory (`CUDA1`,
    /// `Vulkan0`, `MTL0`, ...) and the bytes it could not allocate.
    pub out_of_memory: Option<(String, u64)>,
    /// Memory ran out somewhere, with or without a device and size: Metal's
    /// `Insufficient Memory` names neither.
    pub memory: bool,
    /// The MTP draft context could not be created.
    pub draft_context: bool,
}

/// Reads a server log for the causes [`ServerFailure`] names. ggml's graph
/// allocator reports any backend's failure as `failed to allocate <device>
/// buffer of size <bytes>` (ggml-alloc.c); CUDA also reports `allocating
/// <MiB> MiB on device <n>: cudaMalloc failed`, which covers allocations
/// outside the graph allocator, such as the cache.
pub fn diagnose(log: &str) -> ServerFailure {
    let mut failure = ServerFailure::default();
    let mut from_cuda = None;
    for line in log.lines() {
        if line.contains("failed to create MTP context") {
            failure.draft_context = true;
        }
        let lower = line.to_ascii_lowercase();
        if lower.contains("out of memory") || lower.contains("insufficient memory") {
            failure.memory = true;
        }
        if let Some(rest) = line.split("failed to allocate ").nth(1)
            && let Some((device, size)) = rest.split_once(" buffer of size ")
            && let Ok(bytes) = size.trim().parse::<u64>()
        {
            failure.out_of_memory = Some((device.trim().to_owned(), bytes));
        }
        if let Some(rest) = line.split("allocating ").nth(1)
            && rest.contains("cudaMalloc failed")
            && let Some((mib, after)) = rest.split_once(" MiB on device ")
            && let Some((index, _)) = after.split_once(':')
            && let (Ok(mib), Ok(index)) = (mib.trim().parse::<f64>(), index.trim().parse::<u32>())
        {
            from_cuda = Some((format!("CUDA{index}"), (mib * MIB as f64).ceil() as u64));
        }
    }
    // The graph allocator's line gives exact bytes; CUDA's covers the rest.
    if failure.out_of_memory.is_none() {
        failure.out_of_memory = from_cuda;
    }
    failure.memory |= failure.out_of_memory.is_some();
    failure
}

/// The server exited before the model finished loading.
#[derive(Debug, thiserror::Error)]
#[error("llama-server exited ({status}) while loading the model:\n{tail}")]
pub struct LoadError {
    pub status: String,
    /// The end of the server's log.
    pub tail: String,
    pub failure: ServerFailure,
}

/// The model loaded, but a request failed: the server answered with an
/// error, or stopped answering. `Clone` so a trial can hand it on.
#[derive(Debug, Clone, thiserror::Error)]
#[error("{message}\n{tail}")]
pub struct RequestError {
    /// One line: what the server answered, and the log's cause if it names one.
    pub message: String,
    /// The end of the server's log.
    pub tail: String,
    pub failure: ServerFailure,
}

/// The failure behind `err`, if a server failed while loading or answering.
/// `downcast_ref` looks inside the `anyhow::Error`, through any context
/// added on the way, for the typed errors [`TestServer`] returns.
pub fn server_failure(err: &anyhow::Error) -> Option<&ServerFailure> {
    err.downcast_ref::<LoadError>()
        .map(|e| &e.failure)
        .or_else(|| err.downcast_ref::<RequestError>().map(|e| &e.failure))
}

/// How many times a failed run asks llama.cpp's fitter for a new placement.
pub const MAX_REFITS: usize = 2;

/// A change to the plan after a server failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Remedy {
    /// Keep `mib` more free on the plan's GPU `gpu` and ask llama.cpp's
    /// fitter for a placement again (some weights move to other devices).
    Margin { gpu: usize, mib: u64 },
    /// Turn MTP drafting off. The main context is created before the draft
    /// context, so the model itself loads without it.
    DraftOff,
}

/// What to change after `failure`, in order of what it costs; `None` if
/// nothing would help. A GPU that ran out of memory needed more than
/// llama.cpp's own estimate, so it keeps that much more free (at most
/// [`MAX_REFITS`] times). Then, if the MTP draft context is what did not
/// fit, drafting goes.
pub fn remedy(plan: &LaunchPlan, failure: &ServerFailure, refits: usize) -> Option<Remedy> {
    if let Some((device, bytes)) = &failure.out_of_memory
        && refits < MAX_REFITS
        && let Some(gpu) = plan
            .memory
            .devices
            .iter()
            .position(|d| d.backend_device.as_deref() == Some(device.as_str()))
        && gpu < plan.fit_target_mib.len()
    {
        return Some(Remedy::Margin {
            gpu,
            mib: bytes.div_ceil(MIB),
        });
    }
    (failure.draft_context && plan.mtp).then_some(Remedy::DraftOff)
}

/// Runs `attempt` (trials or a live check) with `plan`. If a server fails,
/// changes the plan the way its log points to ([`remedy`]) and tries again,
/// until it runs or nothing is left to change. `fit` is llama.cpp's fitter
/// ([`fit_placement`]); `report` says what changed. Both are parameters so
/// tests can stand in for llama.cpp.
pub fn with_recovery<T>(
    plan: &mut LaunchPlan,
    mut fit: impl FnMut(&LaunchPlan) -> Result<FitArgs>,
    mut attempt: impl FnMut(&LaunchPlan) -> Result<T>,
    report: &mut dyn FnMut(&str),
) -> Result<T> {
    let mut refits = 0;
    loop {
        let err = match attempt(plan) {
            Ok(value) => return Ok(value),
            Err(err) => err,
        };
        let Some(change) = server_failure(&err).and_then(|f| remedy(plan, f, refits)) else {
            return Err(err);
        };
        match change {
            Remedy::Margin { gpu, mib } => {
                refits += 1;
                plan.fit_target_mib[gpu] += mib;
                let d = &plan.memory.devices[gpu];
                let what = format!(
                    "{} ({}) ran out of memory: llama.cpp needed {mib} MiB more there than it estimated. Trying llama.cpp's placement with that much more kept free there…",
                    d.backend_device.as_deref().unwrap_or("A GPU"),
                    d.name
                );
                let placement = fit(plan)?;
                adopt(plan, placement);
                report(&what);
            }
            Remedy::DraftOff => {
                plan.mtp = false;
                plan.notes.push(
                    "MTP drafting is off: its draft context did not fit in memory beside the model."
                        .into(),
                );
                report(
                    "The MTP draft context does not fit beside the model, so drafting is off; trying again without it…",
                );
            }
        }
    }
}

/// A `llama-server` started for a check or a trial: the launcher's command
/// line on a free loopback port, with the model loaded. Dropping it stops
/// the server.
pub struct TestServer {
    guard: ServerGuard,
    client: reqwest::blocking::Client,
    base: String,
    log: std::path::PathBuf,
    pub load_seconds: f64,
}

/// What one request measured.
#[derive(Debug, Clone, PartialEq)]
pub struct Timed {
    pub prompt_tokens: u64,
    pub prompt_per_second: f64,
    pub generated_tokens: u64,
    pub generated_per_second: f64,
    /// MTP drafts proposed and accepted, if speculative decoding ran.
    pub draft: Option<(u64, u64)>,
}

/// What one server run measured: how long the model took to load, and its
/// timed request. Both the live check and each trial produce one.
#[derive(Debug, Clone, PartialEq)]
pub struct Measured {
    pub load_seconds: f64,
    pub timed: Timed,
}

impl Measured {
    /// The benchmark's score ([`crate::bench::speed_score`]) relative to
    /// `reference`. 1.0 means as fast as the reference.
    pub fn score_against(&self, reference: &Self) -> f64 {
        crate::bench::speed_score(
            self.timed.generated_per_second / reference.timed.generated_per_second,
            self.timed.prompt_per_second / reference.timed.prompt_per_second,
        )
    }

    /// The mean speeds of two runs, as one reference to score against.
    pub(crate) fn mean(a: &Self, b: &Self) -> Self {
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

impl TestServer {
    pub fn start(spec: &LaunchSpec, log: &Path, load_timeout: Duration) -> Result<Self> {
        let port = free_port()?;
        let spec = LaunchSpec {
            port,
            ..spec.clone()
        };
        if let Some(dir) = log.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let out = File::create(log).with_context(|| format!("creating {}", log.display()))?;
        let err = out.try_clone()?;
        let started = Instant::now();
        let child = Command::new(&spec.server)
            .args(emitter::server_args(&spec))
            // Checks must not inherit a key: they talk to the server without one.
            .env_remove("LLAMA_API_KEY")
            .stdin(Stdio::null())
            .stdout(out)
            .stderr(err)
            .spawn()
            .with_context(|| format!("starting {}", spec.server.display()))?;
        let mut guard = ServerGuard(child);

        // Loopback traffic must not go through an HTTP proxy from the environment.
        let client = reqwest::blocking::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(900))
            .build()?;
        let base = format!("http://{HOST}:{port}");

        loop {
            if let Some(status) = guard.0.try_wait()? {
                let text = read_log(log);
                return Err(LoadError {
                    status: status.to_string(),
                    tail: log_tail(log, 25),
                    failure: diagnose(&text),
                }
                .into());
            }
            if started.elapsed() > load_timeout {
                bail!(
                    "llama-server did not finish loading within {} s:\n{}",
                    load_timeout.as_secs(),
                    log_tail(log, 25)
                );
            }
            // 503 while loading, 200 once ready.
            if client
                .get(format!("{base}/health"))
                .timeout(Duration::from_secs(5))
                .send()
                .is_ok_and(|r| r.status().is_success())
            {
                break;
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        Ok(Self {
            guard,
            client,
            base,
            log: log.to_owned(),
            load_seconds: started.elapsed().as_secs_f64(),
        })
    }

    /// Reads `prompt` and generates exactly `n_predict` tokens (end of text
    /// is ignored, so every trial does the same work), with no reuse of an
    /// earlier prompt's cache.
    pub fn complete(&self, prompt: &str, n_predict: u32) -> Result<Timed> {
        let response = self
            .client
            .post(format!("{}/completion", self.base))
            .json(&json!({
                "prompt": prompt,
                "n_predict": n_predict,
                "ignore_eos": true,
                "cache_prompt": false,
                "temperature": 0.0,
            }))
            .send();
        let log = || read_log(&self.log);
        // A server that stops answering mid-request has usually crashed
        // (CUDA aborts on an out-of-memory error), so its log says why.
        let response = match response {
            Ok(r) => r,
            Err(err) => return Err(request_error(&format!("no answer ({err})"), &log()).into()),
        };
        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body = response.text().unwrap_or_default();
            return Err(request_error(&http_failure(status, &body), &log()).into());
        }
        let t = response
            .json::<Completion>()
            .context("parsing the test generation")?
            .timings;
        Ok(Timed {
            prompt_tokens: t.prompt_n,
            prompt_per_second: t.prompt_per_second,
            generated_tokens: t.predicted_n,
            generated_per_second: t.predicted_per_second,
            draft: t.draft_n.zip(t.draft_n_accepted),
        })
    }

    /// How many tokens the model's tokenizer makes of `text`.
    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        #[derive(Deserialize)]
        struct Tokens {
            tokens: Vec<serde_json::Value>,
        }
        let tokens: Tokens = self
            .client
            .post(format!("{}/tokenize", self.base))
            .json(&json!({ "content": text }))
            .send()
            .and_then(reqwest::blocking::Response::error_for_status)
            .context("tokenizing a test prompt")?
            .json()?;
        Ok(tokens.tokens.len())
    }

    /// Stops the server now rather than when the value goes out of scope.
    pub fn stop(self) {
        drop(self.guard);
    }
}

/// Starts the server exactly as the launcher would (on a free port), waits
/// for the model to load, and times a 128-token generation.
pub fn live_check(spec: &LaunchSpec, log: &Path, load_timeout: Duration) -> Result<Measured> {
    let server = TestServer::start(spec, log, load_timeout)?;
    let timed = server.complete(&short_prompt(), 128)?;
    let load_seconds = server.load_seconds;
    server.stop();
    Ok(Measured {
        load_seconds,
        timed,
    })
}

/// About 400 tokens of prose and an instruction.
pub fn short_prompt() -> String {
    "The history of computing spans mechanical calculators, vacuum tubes, transistors, \
     integrated circuits and the networked machines of today. "
        .repeat(16)
        + "Summarise this history in one paragraph."
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GIB;
    use crate::solver::{DeviceEstimate, MemoryEstimate};

    #[test]
    fn parses_fit_print_rows() {
        let text = "CUDA0 20480 2048 512\nCUDA1 9000 1024 400\nHost 1200 300 200\n";
        let uses = parse_fit_print(text);
        assert_eq!(uses.len(), 3);
        assert_eq!(uses[0].device, "CUDA0");
        assert_eq!(uses[0].total_bytes(), (20480 + 2048 + 512) * MIB);
        assert_eq!(uses[2].device, "Host");
    }

    #[test]
    fn parses_fitted_arguments() {
        let fit = parse_fit_args(
            "-c 65536 -ngl 42 -ts 23,19 -ot \"blk\\.(3[0-9])\\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU,per_layer_token_embd=CPU\"\n",
        )
        .unwrap();
        assert_eq!(fit.context_tokens, 65536);
        assert_eq!(fit.gpu_layers, 42);
        assert_eq!(fit.tensor_split, Some(vec![23, 19]));
        assert_eq!(fit.tensor_overrides.len(), 2);
        assert_eq!(fit.tensor_overrides[1], "per_layer_token_embd=CPU");

        let single = parse_fit_args("-c 32768 -ngl 99\n").unwrap();
        assert_eq!(single.tensor_split, None);
        assert!(single.tensor_overrides.is_empty());
    }

    /// The Profile B desktop: an RTX 3090 Ti and an RTX 5060 Ti.
    fn two_gpus() -> MemoryEstimate {
        MemoryEstimate {
            devices: vec![
                DeviceEstimate {
                    name: "RTX 3090 Ti".into(),
                    backend_device: Some("CUDA0".into()),
                    layers: 40,
                    planned_bytes: 21 * GIB,
                    usable_bytes: 22 * GIB,
                },
                DeviceEstimate {
                    name: "RTX 5060 Ti".into(),
                    backend_device: Some("CUDA1".into()),
                    layers: 2,
                    planned_bytes: 2 * GIB,
                    usable_bytes: 7 * GIB,
                },
            ],
            host_usable_bytes: 160 * GIB,
            ..MemoryEstimate::default()
        }
    }

    #[test]
    fn flags_devices_over_budget() {
        let plan = LaunchPlan {
            memory: two_gpus(),
            ..crate::emitter::tests_support::plan()
        };
        let uses =
            parse_fit_print("CUDA0 21504 1024 600\nCUDA1 1500 500 300\nHost 11000 200 300\n");
        let over = overruns(&uses, &plan);
        assert_eq!(over.len(), 1, "{over:?}");
        assert!(over[0].device.starts_with("CUDA0"));
        assert_eq!(over[0].gpu, Some(0));
    }

    #[test]
    fn reads_why_a_model_did_not_load() {
        // A Qwen4 server on two GPUs (b12977, CUDA), as it logged.
        let log = "\
0.10.927.303 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1879.35 MiB on device 1: cudaMalloc failed: out of memory
0.10.927.315 E ggml_gallocr_reserve_n_impl: failed to allocate CUDA1 buffer of size 1970638208
0.10.927.325 E graph_reserve: failed to allocate compute buffers
0.10.933.756 E llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers
0.10.933.762 E common_speculative_init_result: failed to create MTP context
";
        let f = diagnose(log);
        assert_eq!(f.out_of_memory, Some(("CUDA1".to_owned(), 1_970_638_208)));
        assert!(f.draft_context);
        // CUDA's own line alone, for an allocation outside the graph allocator.
        let f = diagnose("allocating 512.00 MiB on device 0: cudaMalloc failed: out of memory");
        assert_eq!(f.out_of_memory, Some(("CUDA0".to_owned(), 512 * MIB)));
        assert!(!f.draft_context);
        assert!(f.memory);
        assert_eq!(
            diagnose("srv  server_run_i: model loaded"),
            ServerFailure::default()
        );
    }

    /// The desktop's Qwen4 load failure, as llama-server b12977 logged it.
    const QWEN4_DESKTOP_LOG: &str = "\
0.10.419.272 I common_speculative_init_result: creating MTP draft context against the target model
0.10.927.303 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1879.35 MiB on device 1: cudaMalloc failed: out of memory
0.10.927.315 E ggml_gallocr_reserve_n_impl: failed to allocate CUDA1 buffer of size 1970638208
0.10.927.325 E graph_reserve: failed to allocate compute buffers
0.10.933.756 E llama_init_from_model: failed to initialize the context: failed to allocate compute pp buffers
0.10.933.762 E common_speculative_init_result: failed to create MTP context
0.10.933.771 E srv    load_model: failed to create MTP context
0.10.934.524 E srv  server_run_i: exiting due to model loading error";

    fn load_error(log: &str) -> anyhow::Error {
        LoadError {
            status: "exit code: 1".into(),
            tail: log.into(),
            failure: diagnose(log),
        }
        .into()
    }

    /// A GPU that ran out of memory keeps that much more free, and the
    /// fitter places the model again, at most twice; then MTP drafting goes.
    /// Each step must change the plan the way the log points to.
    #[test]
    fn a_failed_load_degrades_before_it_fails() {
        let mut plan = LaunchPlan {
            memory: two_gpus(),
            mtp: true,
            fit_target_mib: vec![1024, 1024],
            ..crate::emitter::tests_support::plan()
        };
        let short = 1_970_638_208_u64.div_ceil(MIB);
        let mut margins_asked = Vec::new();
        let mut attempts = 0;
        let mut reports = Vec::new();
        let result = with_recovery(
            &mut plan,
            |p| {
                margins_asked.push(p.fit_target_mib.clone());
                Ok(FitArgs {
                    context_tokens: p.context_tokens,
                    gpu_layers: 30 - margins_asked.len() as u32,
                    tensor_split: Some(vec![20, 10]),
                    tensor_overrides: Vec::new(),
                })
            },
            |p| {
                attempts += 1;
                // Fails the same way until drafting is off.
                if p.mtp {
                    Err(load_error(QWEN4_DESKTOP_LOG))
                } else {
                    Ok(attempts)
                }
            },
            &mut |m| reports.push(m.to_owned()),
        );
        assert_eq!(result.unwrap(), 4);
        // CUDA1 is the plan's second GPU; only its margin grows.
        assert_eq!(
            margins_asked,
            vec![vec![1024, 1024 + short], vec![1024, 1024 + 2 * short]]
        );
        assert_eq!(plan.gpu_layers, 28, "the second placement was adopted");
        assert!(!plan.mtp);
        assert_eq!(reports.len(), 3, "{reports:?}");
        assert!(reports[0].starts_with("CUDA1 (RTX 5060 Ti) ran out of memory"));
        assert!(plan.notes.iter().any(|n| n.contains("MTP drafting is off")));
    }

    /// Nothing in the plan would help: the error comes back as it was, so
    /// the caller can still tell a failed request from a failed load.
    #[test]
    fn a_failure_with_no_remedy_is_returned_unchanged() {
        let mut plan = LaunchPlan {
            memory: two_gpus(),
            fit_target_mib: vec![1024, 1024],
            ..crate::emitter::tests_support::plan()
        };
        let metal = "0.14.851.228 E error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)";
        let mut attempts = 0;
        let err = with_recovery(
            &mut plan,
            |_| panic!("no placement can help"),
            |_| -> Result<()> {
                attempts += 1;
                Err(request_error("HTTP 500: Compute error.", metal).into())
            },
            &mut |_| {},
        )
        .unwrap_err();
        assert_eq!(attempts, 1);
        let request = err.downcast_ref::<RequestError>().expect("a request error");
        assert!(request.failure.memory);
        assert_eq!(request.failure.out_of_memory, None);
        // An error that is no server failure is not retried either.
        let mut attempts = 0;
        let err = with_recovery(
            &mut plan,
            |_| panic!("not a server failure"),
            |_| -> Result<()> {
                attempts += 1;
                anyhow::bail!("llama-server did not finish loading within 900 s")
            },
            &mut |_| {},
        )
        .unwrap_err();
        assert_eq!(attempts, 1);
        assert!(server_failure(&err).is_none());
    }

    fn qwen4() -> ModelMetadata {
        serde_json::from_str::<serde_json::Value>(include_str!(
            "../testdata/models/qwen4-35b-a3b.json"
        ))
        .ok()
        .and_then(|v| serde_json::from_value(v["candidate"]["metadata"].clone()).ok())
        .expect("fixture metadata")
    }

    /// A request that fails says why on its first line, which is all the
    /// trial's progress line shows. The log is llama-server b12977's on an
    /// M2 Max that had less free memory than the plan needed.
    #[test]
    fn a_failed_request_names_its_cause_on_the_first_line() {
        let tail = "\
0.08.578.726 I slot launch_slot_: id  0 | task 0 | processing task, is_child = 0
0.14.851.221 E ggml_metal_synchronize: error: command buffer 0 failed with status 5
0.14.851.228 E error: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)
0.15.891.690 E process_ubatch: failed to compute graph, compute status: -1
0.15.891.691 W decode: removing memory module entries for seq_id = 0, pos = [2135, +inf)
0.15.891.705 E srv    send_error: task id = 0, error: Compute error.";
        // tools/server/server-common.cpp, format_error_response.
        let body = r#"{"error":{"code":500,"message":"Compute error.","type":"server_error"}}"#;
        let e = request_error(&http_failure(500, body), tail);
        assert!(
            e.message.contains("HTTP 500: Compute error."),
            "{}",
            e.message
        );
        assert!(e.message.contains("Insufficient Memory"), "{}", e.message);
        assert!(
            !e.message.contains("removing memory module"),
            "{}",
            e.message
        );
        assert!(e.failure.memory);
        let text = e.to_string();
        assert_eq!(text.lines().next(), Some(e.message.as_str()));
        assert!(text.ends_with(tail));
        // No JSON and no matching log line: the status and the body alone.
        assert_eq!(
            http_failure(503, "Loading model"),
            "HTTP 503: Loading model"
        );
        let e = request_error(&http_failure(503, ""), "0.1 I srv ready");
        assert_eq!(e.message, "test generation failed: HTTP 503");
    }

    #[test]
    fn the_draft_context_counts_where_the_mtp_block_is() {
        let meta = qwen4();
        let mut plan = crate::emitter::tests_support::plan();
        plan.mtp = true;
        plan.context_tokens = 524_288;
        plan.kv_cache_type = crate::solver::KvCacheType::Q8_0;
        // llama.cpp's estimate for the Qwen4 plan that failed to load.
        let estimate = "CUDA0 16889 4957 1679\nCUDA1 6608 2100 1673\nHost 15164 0 155\n";
        let mut uses = parse_fit_print(estimate);
        add_draft_context(&mut uses, &plan, &meta);
        let cache = solver::mtp_cache_bytes(&meta, 524_288, plan.kv_cache_type);
        assert!(cache > 0);
        // The MTP block sits with the output layer, on the last GPU with weights.
        assert_eq!(uses[0].draft_mib, 0);
        assert_eq!(uses[1].draft_mib, cache.div_ceil(MIB) + 1673);
        assert_eq!(uses[2].draft_mib, 0);
        assert_eq!(
            uses[1].total_bytes(),
            (6608 + 2100 + 1673 + uses[1].draft_mib) * MIB
        );
        // Everything in RAM: the draft context is there too.
        let mut cpu = parse_fit_print("Host 15164 2100 400\n");
        add_draft_context(&mut cpu, &plan, &meta);
        assert_eq!(cpu[0].draft_mib, cache.div_ceil(MIB) + 400);
        // No drafting, nothing added.
        plan.mtp = false;
        let mut off = parse_fit_print(estimate);
        add_draft_context(&mut off, &plan, &meta);
        assert!(off.iter().all(|u| u.draft_mib == 0));
    }

    #[test]
    fn a_log_with_bytes_that_are_not_utf8_is_still_diagnosed() {
        // llama.cpp writes bytes, not checked text. One stray byte early in
        // the log must not hide the out-of-memory lines at its end.
        let path =
            std::env::temp_dir().join(format!("llama-tuner-test-log-{}.txt", std::process::id()));
        let mut bytes =
            b"0.00.175.516 I srv    load_model: loading model 'C:\\Models\\caf\xe9.gguf'\n"
                .to_vec();
        bytes.extend_from_slice(QWEN4_DESKTOP_LOG.as_bytes());
        std::fs::write(&path, &bytes).unwrap();
        let failure = diagnose(&read_log(&path));
        let tail = log_tail(&path, 25);
        let _ = std::fs::remove_file(&path);
        assert_eq!(
            failure.out_of_memory,
            Some(("CUDA1".to_owned(), 1_970_638_208))
        );
        assert!(failure.draft_context);
        assert!(tail.ends_with("server_run_i: exiting due to model loading error"));
    }
}
