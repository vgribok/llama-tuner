//! CLI entry point: the interactive flow and the final output.
//!
//! `tune` runs the whole pipeline: detect the hardware, install llama.cpp,
//! benchmark, pick and place a quant, download it, check the plan with
//! llama.cpp, and write the launcher. The other commands run single steps.
//! Every interactive choice also has a flag, so `tune --yes` needs no input.

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand, ValueEnum};
use llama_tuner::emitter::{self, LaunchSpec, Shell, Workload};
use llama_tuner::gguf::reader::{GgufModel, read_model};
use llama_tuner::gguf::{ModelMetadata, WeightBreakdown};
use llama_tuner::hardware::{self, GIB, HardwareProfile, fmt_gib};
use llama_tuner::presets::{self, PRESETS};
use llama_tuner::solver::{
    self, BaseFlags, ContextGoal, Headroom, LaunchPlan, ModelCandidate, Preferences,
    QualityPriority, QuantVariant,
};
use llama_tuner::{bench, download, github, hf, paths, trial, validate};
use reqwest::blocking::Client;

/// `llama-tuner` on its own runs `tune`, the command nearly every user
/// wants; the other commands are for inspecting a step. Arguments given
/// without a command go to `tune` (`args_conflicts_with_subcommands` keeps
/// them from being mixed with another command's).
/// This build's version and, for a build made by GitHub Actions, the commit
/// it was built from. Every build of a version unpacks to the same folder
/// name, so without the commit a pasted run cannot say which code produced
/// it. GitHub sets `GITHUB_SHA` for every step of a workflow run: the
/// pushed commit, or for a run started by hand the last commit on the
/// chosen branch (GitHub Docs, "Variables reference" and "Events that
/// trigger workflows"). `option_env!` reads it when this file is compiled.
static VERSION: LazyLock<String> = LazyLock::new(|| {
    let version = env!("CARGO_PKG_VERSION");
    match option_env!("GITHUB_SHA") {
        Some(sha) => format!("{version} (commit {})", sha.get(..7).unwrap_or(sha)),
        None => format!("{version} (local build)"),
    }
});

#[derive(Parser)]
#[command(
    version = VERSION.as_str(),
    about = "Auto-configure and launch llama.cpp for this machine. With no command, runs `tune`.",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,
    #[command(flatten)]
    tune: TuneArgs,
}

#[derive(Args)]
struct TuneArgs {
    /// A Hugging Face repository (ORG/NAME) or a local .gguf file.
    /// Asked interactively if omitted.
    model: Option<String>,
    #[command(flatten)]
    knobs: Knobs,
    #[command(flatten)]
    build: BuildArgs,
    /// Accept defaults for anything not given and do not ask before downloading.
    #[arg(long, short = 'y')]
    yes: bool,
    /// Folder for the launcher script (default: the current folder).
    #[arg(long, value_name = "DIR")]
    out: Option<PathBuf>,
    /// Keep the planned settings instead of measuring alternatives with the
    /// real model (a single run still checks that it loads).
    #[arg(long)]
    skip_trials: bool,
    /// Do not start llama-server at all: no trials and no live check
    /// (llama.cpp's memory estimate still runs).
    #[arg(long)]
    skip_live_check: bool,
}

#[derive(Subcommand)]
enum Command {
    /// Detect CPU, RAM and GPUs and print the hardware profile.
    Detect {
        /// Print machine-readable JSON instead of a human summary.
        #[arg(long)]
        json: bool,
    },
    /// Show what llama-tuner reads from a GGUF model (any shard of a split model).
    Inspect {
        /// A local GGUF file.
        #[arg(required_unless_present = "hf")]
        path: Option<PathBuf>,
        /// A Hugging Face repository (ORG/NAME): lists its quants and reads
        /// one quant's header over HTTP without downloading the model.
        #[arg(long, conflicts_with = "path")]
        hf: Option<String>,
        /// The quant to read from `--hf`, e.g. `Q4_K_M` (default: Q4_K_M or the middle one).
        #[arg(long, requires = "hf")]
        quant: Option<String>,
        /// Dump every metadata key and a tensor-type summary.
        #[arg(long)]
        raw: bool,
        /// Print what the solver reads, as JSON: every quant of `--hf` (or
        /// just `--quant`), or the local file. Test fixtures are made this way.
        #[arg(long, conflicts_with = "raw")]
        json: bool,
        /// The repository's branch or commit for `--hf`, such as the commit a
        /// test fixture records, so it can be read again exactly.
        #[arg(long, requires = "hf", default_value = "main")]
        revision: String,
    },
    /// Install the official llama.cpp build for this machine and list its devices.
    Bootstrap(BuildArgs),
    /// Benchmark this machine with the small probe model (downloads it once, 1.5 GB).
    Bench {
        #[command(flatten)]
        build: BuildArgs,
        /// Run again even if results for this build and hardware are saved.
        #[arg(long)]
        rerun: bool,
    },
    /// Plan a launch without downloading the model (reads its headers only).
    Plan {
        /// A Hugging Face repository (ORG/NAME) or a local .gguf file.
        model: String,
        #[command(flatten)]
        knobs: Knobs,
    },
    /// Choose a model, then plan, download, check and write the launcher (the default).
    Tune(TuneArgs),
}

#[derive(Args, Clone, Default)]
struct BuildArgs {
    /// llama.cpp build: a tag such as b12977, or `newest` (default: the latest stable release).
    #[arg(long, value_name = "TAG")]
    build: Option<String>,
}

impl BuildArgs {
    fn channel(&self) -> github::Channel {
        match self.build.as_deref() {
            None | Some("stable") => github::Channel::Stable,
            Some("newest") => github::Channel::Newest,
            Some(tag) => github::Channel::Build(tag.to_owned()),
        }
    }
}

#[derive(Args, Clone, Default)]
struct Knobs {
    /// Quality versus speed.
    #[arg(long, value_enum)]
    priority: Option<PriorityArg>,
    /// How much memory to leave for everything else.
    #[arg(long, value_enum)]
    headroom: Option<HeadroomArg>,
    /// Context window in tokens: 32K, 64K, 128K, 256K or 512K (or a number).
    /// Without it, the tuner takes as much as fits, up to 256K, without a
    /// lighter quant or more of the model in system RAM.
    #[arg(long, value_parser = parse_context)]
    context: Option<u32>,
    /// What the server is for.
    #[arg(long, value_enum)]
    workload: Option<WorkloadArg>,
    /// VRAM in GiB to keep free on a GPU that drives a display (replaces the headroom preset).
    #[arg(long, value_name = "GiB")]
    display_reserve: Option<u64>,
    /// Use this quant instead of choosing one, e.g. UD-Q4_K_XL.
    #[arg(long)]
    quant: Option<String>,
}

// `ValueEnum` lets clap parse `--priority max-quality` and list the choices
// in `--help`; these mirror the library enums.
#[derive(Clone, Copy, ValueEnum)]
enum PriorityArg {
    /// Best quality that fits in GPU memory and stays fast (the default).
    Auto,
    MaxQuality,
    Balanced,
    MaxSpeed,
}

#[derive(Clone, Copy, ValueEnum)]
enum HeadroomArg {
    Aggressive,
    Balanced,
    Light,
}

#[derive(Clone, Copy, ValueEnum)]
enum WorkloadArg {
    Coding,
    Chat,
    Vision,
}

fn parse_context(text: &str) -> Result<u32, String> {
    let t = text.trim().to_ascii_uppercase();
    let value = match t.strip_suffix('K') {
        Some(k) => k.parse::<u32>().map(|k| k * 1024),
        None => t.parse::<u32>(),
    };
    value
        .ok()
        .filter(|&v| (1024..=1 << 20).contains(&v))
        .ok_or_else(|| format!("{text:?} is not a context size such as 32K or 131072"))
}

// Returning `Result` from `main` means any error propagated with `?` is
// printed (with its `anyhow` context chain) and the process exits non-zero.
fn main() -> Result<()> {
    let cli = Cli::parse();
    // `unwrap_or` takes the fallback by value; `cli.tune` is moved out here,
    // which is fine because nothing uses `cli` afterwards.
    match cli.command.unwrap_or(Command::Tune(cli.tune)) {
        Command::Detect { json } => {
            let profile = hardware::detect()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&profile)?);
            } else {
                println!("llama-tuner {}", *VERSION);
                print!("{profile}");
            }
        }
        Command::Inspect {
            path,
            hf,
            quant,
            raw,
            json,
            revision,
        } => match (path, hf) {
            // The guard only reads `json`; the tuple is matched again inside.
            (path, hf) if json => {
                let source = match (path, hf) {
                    (Some(path), _) => Source::Local(path),
                    (None, Some(repo)) => Source::Hub(repo),
                    (None, None) => unreachable!("clap requires one of them"),
                };
                let client = download::client()?;
                let target = load_target(&client, &source, quant.as_deref(), &revision)?;
                let origin = match &target.hub {
                    Some((repo, _)) => format!("{}@{}", repo.id, repo.commit),
                    None => target.candidate.name.clone(),
                };
                // One line: fixtures are generated, not edited by hand.
                println!(
                    "{}",
                    serde_json::json!({ "source": origin, "candidate": target.candidate })
                );
            }
            (Some(path), _) => {
                let model = read_model(&path)?;
                inspect(&model, &path, raw)?;
            }
            (None, Some(repo)) => inspect_remote(&repo, quant.as_deref(), raw, &revision)?,
            (None, None) => unreachable!("clap requires one of them"),
        },
        Command::Bootstrap(build) => {
            let mut session = Session::new(false)?;
            session.bootstrap(&build)?;
            println!("llama-tuner {}", *VERSION);
            print!("{}", session.hw);
        }
        Command::Bench { build, rerun } => {
            // Asking for a benchmark is consent to fetch the probe it needs.
            let mut session = Session::new(true)?;
            session.bootstrap(&build)?;
            // Held until the end of this block: a sleeping machine would
            // measure nothing useful.
            let _awake = llama_tuner::awake::KeepAwake::new();
            let flags = session.benchmark(rerun, true)?;
            println!("Base flags: {}", describe_flags(&flags));
        }
        Command::Plan { model, knobs } => plan_only(&model, &knobs)?,
        Command::Tune(TuneArgs {
            model,
            knobs,
            build,
            yes,
            out,
            skip_trials,
            skip_live_check,
        }) => tune(
            model,
            knobs,
            build,
            yes,
            out,
            Runs {
                trials: !skip_trials && !skip_live_check,
                live_check: !skip_live_check,
            },
        )?,
    }
    Ok(())
}

/// Lists a repository's GGUF files, then inspects one quant from its header.
fn inspect_remote(repo_id: &str, quant: Option<&str>, raw: bool, revision: &str) -> Result<()> {
    use llama_tuner::{download, hardware::fmt_gib, hf};

    let client = download::client()?;
    let token = hf::token();
    let repo = hf::fetch_repo(&client, repo_id, revision, token.as_deref())?;
    let ggufs = hf::classify(&repo);
    println!("{} @ {}", repo.id, &repo.commit[..12]);
    for q in &ggufs.quants {
        println!(
            "  {:<14} {:>9}  {} shard(s)",
            q.label,
            fmt_gib(q.bytes()),
            q.shards.len()
        );
    }
    for f in ggufs.mmproj.iter().chain(&ggufs.mtp) {
        println!("  {:<14} {:>9}  {}", "(sidecar)", fmt_gib(f.size), f.path);
    }
    for f in &ggufs.other {
        println!(
            "  {:<14} {:>9}  {}",
            "(not a quant)",
            fmt_gib(f.size),
            f.path
        );
    }
    let chosen = match quant {
        Some(label) => ggufs
            .quants
            .iter()
            .find(|q| q.label.eq_ignore_ascii_case(label))
            .ok_or_else(|| anyhow::anyhow!("{} has no {label} quant", repo.id))?,
        None => ggufs
            .quants
            .iter()
            .find(|q| q.label == "Q4_K_M")
            .or_else(|| ggufs.quants.get(ggufs.quants.len() / 2))
            .ok_or_else(|| anyhow::anyhow!("{} has no GGUF quants", repo.id))?,
    };
    println!();
    let model = hf::read_remote_model(&client, &repo, chosen, token.as_deref())?;
    inspect(&model, std::path::Path::new(&chosen.shards[0].path), raw)
}

fn inspect(
    model: &llama_tuner::gguf::reader::GgufModel,
    path: &std::path::Path,
    raw: bool,
) -> Result<()> {
    use llama_tuner::gguf::{self, BlockMemory, ModelMetadata, WeightBreakdown};
    use llama_tuner::hardware::fmt_gib;
    use llama_tuner::solver::{self, KvCacheType};

    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    println!(
        "{name}: {} shard(s), {} tensors, {} on disk",
        model.shards.len(),
        model.tensors.len(),
        fmt_gib(model.file_bytes)
    );

    // Vision projectors (`mmproj-*.gguf`) are not language models: no blocks to place.
    if model.header.get_str("general.architecture") == Some("clip") {
        let projector = model
            .header
            .get_str("clip.projector_type")
            .unwrap_or("unknown");
        println!("  Multimodal projector ({projector}); llama-server loads it with --mmproj");
        if raw {
            print_raw(model);
        }
        return Ok(());
    }

    let meta = ModelMetadata::from_gguf(&model.header)?;
    let w = WeightBreakdown::from_tensors(&meta, &model.tensors)?;
    let mtp = if meta.mtp_block_count > 0 {
        format!(" + {} MTP", meta.mtp_block_count)
    } else {
        String::new()
    };
    println!(
        "  Architecture  {}, {} blocks{mtp}, trained context {} tokens",
        meta.architecture, meta.block_count, meta.context_length
    );

    let count = |f: fn(&BlockMemory) -> bool| meta.blocks.iter().filter(|b| f(b)).count();
    let full = count(|b| matches!(b, BlockMemory::Attention { .. }));
    let sliding = count(|b| matches!(b, BlockMemory::SlidingWindow { .. }));
    let recurrent = count(|b| matches!(b, BlockMemory::Recurrent));
    let mut layout = format!("{full} full attention");
    if sliding > 0 {
        layout += &format!(", {sliding} sliding window");
    }
    if recurrent > 0 {
        layout += &format!(", {recurrent} recurrent");
    }
    println!("  Blocks        {layout}");
    if meta.expert_count > 0 {
        println!(
            "  Experts       {} routed, {} active per token",
            meta.expert_count, meta.expert_used_count
        );
    }

    let mut parts = vec![format!("blocks {}", fmt_gib(w.block_bytes()))];
    if w.expert_bytes() > 0 {
        parts[0] += &format!(" (experts {})", fmt_gib(w.expert_bytes()));
    }
    if w.per_layer_token_embd_bytes > 0 {
        parts.push(format!(
            "per-layer embeddings {}",
            fmt_gib(w.per_layer_token_embd_bytes)
        ));
    }
    parts.push(format!("token_embd {}", fmt_gib(w.token_embd_bytes)));
    parts.push(format!("output {}", fmt_gib(w.output_bytes)));
    if w.mtp_bytes > 0 {
        parts.push(format!("MTP {}", fmt_gib(w.mtp_bytes)));
    }
    println!(
        "  Weights       {}: {}",
        fmt_gib(w.total_bytes),
        parts.join(", ")
    );
    let sampling = gguf::recommended_sampling(&model.header);
    println!("  Sampling      {}", describe_sampling(&sampling));
    let label = gguf::quant_label_from_path(path).unwrap_or_else(|| "unknown quant".into());
    let (stored, quality) = (w.block_bits_per_weight(), w.quality_bits_per_weight());
    // Q4_1 and Q5_1 store bits they do not turn into quality (gguf/mod.rs).
    let worth = if stored - quality > 0.005 {
        format!(", ranked as {quality:.2} for quality")
    } else {
        String::new()
    };
    println!("  Quant         {label}, {stored:.2} bits per weight in the blocks{worth}");
    println!(
        "  Per token     generating reads {:.2} GB, so speed is at most memory bandwidth ÷ that",
        solver::bytes_per_token(&meta, &w) as f64 / 1e9
    );
    let mut contexts: Vec<u32> = [32_768, 131_072, 262_144]
        .iter()
        .map(|&c| c.min(meta.context_length.max(1)))
        .collect();
    contexts.dedup();
    for ctx in contexts {
        let bytes: u64 = solver::block_cache_bytes(&meta, ctx, KvCacheType::F16)
            .iter()
            .sum();
        println!(
            "  Cache @ {:>4}K {} (f16 KV + recurrent state, {} server slots)",
            ctx / 1024,
            fmt_gib(bytes),
            solver::SERVER_SLOTS
        );
    }

    if raw {
        print_raw(model);
    }
    Ok(())
}

/// Every metadata key, then tensors grouped by name pattern and by type.
fn print_raw(model: &llama_tuner::gguf::reader::GgufModel) {
    use llama_tuner::gguf::reader::MetaValue;
    use llama_tuner::hardware::fmt_gib;
    use std::collections::BTreeMap;

    println!("\nMetadata:");
    for (key, value) in &model.header.metadata {
        let shown = match value {
            // `floor_char_boundary` avoids slicing through a UTF-8 character.
            MetaValue::Str(s) if s.len() > 80 => {
                format!("{:?}… ({} bytes)", &s[..s.floor_char_boundary(80)], s.len())
            }
            other => format!("{other:?}"),
        };
        println!("  {key} = {shown}");
    }

    // Block numbers become `N`, so `blk.7.ffn_up_exps.weight` groups with its peers.
    let mut by_pattern = BTreeMap::<String, (u64, u64, String)>::new();
    let mut by_type = BTreeMap::<u32, (u64, u64)>::new();
    for t in &model.tensors {
        let bytes = t.n_bytes().unwrap_or(0);
        let pattern = t
            .name
            .split('.')
            .map(|p| {
                if p.chars().all(|c| c.is_ascii_digit()) {
                    "N"
                } else {
                    p
                }
            })
            .collect::<Vec<_>>()
            .join(".");
        let e = by_pattern.entry(pattern).or_default();
        e.0 += 1;
        e.1 += bytes;
        if e.2.is_empty() {
            e.2 = format!("{} {:?} type {}", t.name, t.dims, t.ggml_type);
        }
        let e = by_type.entry(t.ggml_type).or_default();
        e.0 += 1;
        e.1 += bytes;
    }
    println!("\nTensors by name:");
    for (pattern, (count, bytes, example)) in by_pattern {
        println!(
            "  {pattern:<42} x{count:<4} {:>9}  e.g. {example}",
            fmt_gib(bytes)
        );
    }
    println!("\nTensors by ggml type:");
    for (ty, (count, bytes)) in by_type {
        println!("  type {ty:>2}: {count:>5} tensors, {}", fmt_gib(bytes));
    }
}

// ---------------------------------------------------------------------------
// The pipeline
// ---------------------------------------------------------------------------

/// State shared by the steps of one run.
struct Session {
    hw: HardwareProfile,
    root: PathBuf,
    client: Client,
    cache: hf::Cache,
    install: Option<github::Install>,
    /// Prompts may be shown.
    interactive: bool,
    /// Questions are answered "yes" without asking (`--yes`).
    assume_yes: bool,
}

impl Session {
    fn new(assume_yes: bool) -> Result<Self> {
        let hw = hardware::detect()?;
        Ok(Self {
            hw,
            root: paths::tuner_home()?,
            client: download::client()?,
            cache: hf::Cache::open()?,
            install: None,
            interactive: std::io::stdin().is_terminal() && !assume_yes,
            assume_yes,
        })
    }

    fn confirm(&self, question: &str) -> Result<bool> {
        if self.assume_yes {
            return Ok(true);
        }
        if !self.interactive {
            bail!("{question} Pass --yes to answer yes without a prompt.");
        }
        Ok(inquire::Confirm::new(question)
            .with_default(true)
            .prompt()?)
    }

    fn install(&self) -> Result<&github::Install> {
        self.install
            .as_ref()
            .context("llama.cpp is not installed yet")
    }

    /// Step 1: install llama.cpp (once per build) and put the GPUs in its order.
    fn bootstrap(&mut self, build: &BuildArgs) -> Result<()> {
        let install = match github::resolve(&self.client, &build.channel()) {
            Ok(release) => {
                let selection = github::select_assets(&release, &self.hw)?;
                for note in &selection.notes {
                    println!("Note: {note}");
                }
                println!(
                    "llama.cpp {} ({} build)",
                    release.tag_name, selection.backend
                );
                github::install(&self.client, &release, &selection, &self.root)?
            }
            // Offline: carry on with the newest build already installed.
            Err(err) if build.build.is_none() => match github::newest_installed(&self.root) {
                Some(install) => {
                    println!(
                        "Could not reach GitHub ({err:#}); using the installed build {}.",
                        install.tag
                    );
                    install
                }
                None => return Err(err),
            },
            Err(err) => return Err(err),
        };
        self.use_install(install);
        Ok(())
    }

    /// Adopts an install: its backend, and llama.cpp's device order.
    fn use_install(&mut self, install: github::Install) {
        self.hw.backend = install.backend;
        let listed = std::process::Command::new(install.binary("llama-bench"))
            .arg("--list-devices")
            .stdin(std::process::Stdio::null())
            .output();
        match listed {
            Ok(out) => {
                let text = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                let devices = hardware::reconcile::parse_list_devices(&text);
                if !devices.is_empty() {
                    self.hw.gpus = hardware::reconcile::reconcile(&self.hw.gpus, &devices);
                }
            }
            Err(err) => self
                .hw
                .notes
                .push(format!("Could not list llama.cpp's devices: {err}")),
        }
        self.install = Some(install);
    }

    /// Step 2: the benchmark sweep, or saved results for this build and
    /// hardware. Without the probe model and permission to fetch it, the
    /// defaults are used.
    fn benchmark(&mut self, rerun: bool, allow_download: bool) -> Result<BaseFlags> {
        let install = self.install()?.clone();
        if !rerun && let Some(saved) = bench::load_result(&self.root, &install.tag, &self.hw) {
            println!(
                "Using saved benchmark results: {}",
                describe_scored(&saved.chosen)
            );
            print_bandwidth(&saved.bandwidth);
            bench::apply_bandwidth(&mut self.hw, &saved.bandwidth.gpus);
            return Ok(saved.base_flags());
        }
        let probe = match bench::cached_probe(&self.cache) {
            Some(path) => path,
            None if allow_download
                && self.confirm(
                    "Download the 1.5 GB benchmark model (IBM Granite 3.3 2B, Q4_K_M)?",
                )? =>
            {
                bench::probe_model(&self.client, &self.cache)?
            }
            None => {
                println!(
                    "No benchmark results yet, so default flags are used (run `llama-tuner bench`)."
                );
                return Ok(BaseFlags::default());
            }
        };

        let exe = install.binary("llama-bench");
        let sweeps = bench::sweep_args(&self.hw, &probe, 3);
        let mut runs = Vec::new();
        for (i, args) in sweeps.iter().enumerate() {
            runs.extend(bench::run(
                &exe,
                args,
                &format!("Benchmarking ({}/{})", i + 1, sweeps.len()),
            )?);
        }
        let scored = bench::score(&runs);
        let chosen = bench::choose(&scored).context("the benchmark produced no usable results")?;
        // Memory speed, measured over about 20 s per processor. The number
        // of repetitions comes from a measured speed: the sweep's for the
        // processor it ran on, and a short timing run for the CPU otherwise.
        let mut bandwidth_runs = Vec::new();
        for on in bench::processors(&self.hw) {
            let tps = if on == bench::sweep_processor(&self.hw) {
                chosen.tg_ts
            } else {
                bench::run(
                    &exe,
                    &bench::cpu_timing_args(&probe, &chosen.config),
                    "Timing the CPU",
                )?
                .first()
                .map_or(0.0, |r| r.avg_ts)
            };
            let reps = bench::repetitions_for(tps);
            let label = match on {
                bench::Processor::Gpu => "Measuring GPU memory speed (about 30 s per GPU)",
                bench::Processor::Cpu => "Measuring CPU memory speed (about 30 s)",
            };
            bandwidth_runs.extend(bench::run(
                &exe,
                &bench::bandwidth_args(&self.hw, &probe, &chosen.config, on, reps),
                label,
            )?);
        }
        let bandwidth = bench::measured_bandwidth(&self.hw, &bandwidth_runs);

        println!(
            "Benchmark (probe model, {} prompt + {} generated tokens):",
            512, 128
        );
        for s in &scored {
            let mark = if s.config == chosen.config { "*" } else { " " };
            println!("  {mark} {}", describe_scored(s));
        }
        print_bandwidth(&bandwidth);
        let result =
            bench::BenchResult::new(install.tag.clone(), &self.hw, scored, chosen, bandwidth);
        bench::apply_bandwidth(&mut self.hw, &result.bandwidth.gpus);
        bench::save_result(&self.root, &result)?;
        Ok(result.base_flags())
    }
}

fn print_bandwidth(b: &solver::MeasuredBandwidth) {
    let mut parts: Vec<String> = b
        .gpus
        .iter()
        .map(|(device, gbps)| format!("{device} {gbps} GB/s"))
        .collect();
    if let Some(cpu) = b.cpu {
        parts.push(format!("CPU {cpu} GB/s"));
    }
    if !parts.is_empty() {
        println!(
            "Memory speed during sustained generation: {}",
            parts.join(", ")
        );
    }
}

fn describe_flags(flags: &BaseFlags) -> String {
    format!(
        "-t {} -fa {} -ctk {kv} -ctv {kv}",
        flags.threads.map_or("auto".to_owned(), |t| t.to_string()),
        if flags.flash_attn { "on" } else { "off" },
        kv = flags.kv_cache_type.as_flag()
    )
}

fn describe_scored(s: &bench::Scored) -> String {
    format!(
        "{}: prefill {:.0} tok/s, generation {:.1} tok/s, score {:.3}",
        describe_flags(&s.config.into()),
        s.pp_ts,
        s.tg_ts,
        s.score
    )
}

// ---- the model ------------------------------------------------------------

enum Source {
    Hub(String),
    Local(PathBuf),
}

fn parse_source(text: &str) -> Result<Source> {
    let path = Path::new(text);
    if text.ends_with(".gguf") || path.exists() {
        return Ok(Source::Local(path.to_path_buf()));
    }
    hf::validate_repo_id(text)?;
    Ok(Source::Hub(text.to_owned()))
}

/// A model with every quant the solver may choose from.
struct Target {
    candidate: ModelCandidate,
    /// Hugging Face models: the listing, for downloads.
    hub: Option<(hf::Repo, hf::RepoGgufs)>,
    /// Local models: the file.
    local: Option<PathBuf>,
    /// The publisher's recommended sampling, from the file.
    sampling: Vec<(&'static str, f64)>,
}

impl Target {
    fn quant(&self, label: &str) -> Option<&hf::Quant> {
        self.hub
            .as_ref()?
            .1
            .quants
            .iter()
            .find(|q| q.label == label)
    }

    /// Name clients use, e.g. `Qwen4-35B-A3B-UD-Q4_K_M`.
    fn alias(&self, quant: &str) -> String {
        match &self.hub {
            Some((repo, _)) => {
                let name = repo.id.rsplit('/').next().unwrap_or(&repo.id);
                let name = name
                    .strip_suffix("-GGUF")
                    .or_else(|| name.strip_suffix("-gguf"))
                    .unwrap_or(name);
                format!("{name}-{quant}")
            }
            None => self.candidate.name.clone(),
        }
    }
}

/// How one quant's header differs from the layout the others share.
fn layout_difference(meta: &ModelMetadata, shared: &ModelMetadata) -> String {
    if meta.mtp_block_count != shared.mtp_block_count {
        format!(
            "{} MTP draft blocks instead of {}",
            meta.mtp_block_count, shared.mtp_block_count
        )
    } else if meta.block_count != shared.block_count {
        format!(
            "{} blocks instead of {}",
            meta.block_count, shared.block_count
        )
    } else {
        "a different block layout".to_owned()
    }
}

fn model_metadata(model: &GgufModel) -> Result<(ModelMetadata, WeightBreakdown)> {
    if model.header.get_str("general.architecture") == Some("clip") {
        bail!("this is a vision projector (mmproj), not a language model");
    }
    let meta = ModelMetadata::from_gguf(&model.header)?;
    let weights = WeightBreakdown::from_tensors(&meta, &model.tensors)?;
    Ok((meta, weights))
}

/// `revision` is the Hub branch or commit to read (`main` but for fixtures).
fn load_target(
    client: &Client,
    source: &Source,
    only_quant: Option<&str>,
    revision: &str,
) -> Result<Target> {
    match source {
        Source::Local(path) => {
            let model = read_model(path)?;
            let (metadata, weights) = model_metadata(&model)?;
            let sampling = llama_tuner::gguf::recommended_sampling(&model.header);
            let label =
                llama_tuner::gguf::quant_label_from_path(path).unwrap_or_else(|| "local".into());
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .map(hf_name_without_shard)
                .unwrap_or_else(|| "model".into());
            Ok(Target {
                candidate: ModelCandidate {
                    name,
                    metadata,
                    variants: vec![QuantVariant { label, weights }],
                },
                hub: None,
                local: Some(path.clone()),
                sampling,
            })
        }
        Source::Hub(id) => {
            let token = hf::token();
            let repo = hf::fetch_repo(client, id, revision, token.as_deref())?;
            let ggufs = hf::classify(&repo);
            let has_q8 = ggufs
                .quants
                .iter()
                .any(|q| q.label.eq_ignore_ascii_case("Q8_0"));
            let quants: Vec<hf::Quant> = ggufs
                .quants
                .iter()
                .filter(|q| match only_quant {
                    Some(label) => q.label.eq_ignore_ascii_case(label),
                    // 16- and 32-bit files are no better than Q8_0 and twice the size.
                    None => {
                        !(has_q8
                            && matches!(
                                q.label.to_ascii_uppercase().as_str(),
                                "F16" | "BF16" | "F32"
                            ))
                    }
                })
                .cloned()
                .collect();
            if quants.is_empty() {
                let available: Vec<&str> = ggufs.quants.iter().map(|q| q.label.as_str()).collect();
                bail!(
                    "{id} has no {} (available: {})",
                    only_quant.unwrap_or("GGUF quants"),
                    available.join(", ")
                );
            }
            // Progress goes to stderr, so `inspect --json` output stays clean.
            eprintln!(
                "Reading the headers of {} quant(s) of {id} (no model download yet)…",
                quants.len()
            );
            let models = hf::read_remote_models(client, &repo, &quants, token.as_deref());
            let mut read = Vec::new();
            let mut failed = Vec::new();
            for (quant, model) in quants.iter().zip(models) {
                // `and_then` runs only on success; the header is still at
                // hand there for the sampling settings.
                let parsed = model.and_then(|m| {
                    let (meta, weights) = model_metadata(&m)?;
                    let sampling = llama_tuner::gguf::recommended_sampling(&m.header);
                    Ok((meta, weights, sampling))
                });
                match parsed {
                    Ok((meta, weights, sampling)) => {
                        read.push((quant.label.clone(), meta, weights, sampling))
                    }
                    Err(err) => failed.push((quant.label.clone(), err)),
                }
            }
            if read.is_empty() && !failed.is_empty() {
                // Every quant failed, usually for the same reason: say it
                // once. `swap_remove` moves the element out without a clone.
                let (label, err) = failed.swap_remove(0);
                return Err(err.context(format!("cannot plan {id} ({label} and the other quants)")));
            }
            for (label, err) in &failed {
                eprintln!("  skipping {label}: {err:#}");
            }
            // The planner needs one block layout for all quants. Uploads
            // sometimes strip a part from a few files (unsloth's smallest
            // Qwen3.8-27B quants have no MTP draft block), so keep the layout
            // most quants share and name the others; `--quant` still plans
            // any one of them on its own.
            let shared = read
                .iter()
                .map(|(_, meta, ..)| meta)
                .max_by_key(|meta| read.iter().filter(|(_, other, ..)| other == *meta).count())
                .cloned()
                .with_context(|| format!("could not read any quant of {id}"))?;
            let mut sampling = None;
            let mut variants = Vec::new();
            for (label, meta, weights, file_sampling) in read {
                if meta == shared {
                    sampling.get_or_insert(file_sampling);
                    variants.push(QuantVariant { label, weights });
                } else {
                    eprintln!(
                        "  skipping {label}: its header differs from the other quants ({}); plan it alone with --quant {label}",
                        layout_difference(&meta, &shared)
                    );
                }
            }
            let metadata = shared;
            Ok(Target {
                candidate: ModelCandidate {
                    name: id.clone(),
                    metadata,
                    variants,
                },
                hub: Some((repo, ggufs)),
                local: None,
                sampling: sampling.unwrap_or_default(),
            })
        }
    }
}

fn hf_name_without_shard(name: &str) -> String {
    match llama_tuner::gguf::reader::split_shard_name(name) {
        Some((prefix, _, _)) => prefix.to_owned(),
        None => name.trim_end_matches(".gguf").to_owned(),
    }
}

// ---- choices --------------------------------------------------------------

fn select<T: Copy>(question: &str, options: &[(&str, T)], default: usize) -> Result<T> {
    let labels: Vec<&str> = options.iter().map(|(label, _)| *label).collect();
    let picked = inquire::Select::new(question, labels.clone())
        .with_starting_cursor(default)
        .prompt()?;
    let i = labels
        .iter()
        .position(|l| *l == picked)
        .expect("picked from the list");
    Ok(options[i].1)
}

/// The model menu. With the benchmark's results (`base`), each preset says
/// whether it fits this machine and about how fast it would run, and the
/// menu starts on one that runs well here ([`presets::starting_choice`]).
fn choose_model(session: &Session, base: Option<&BaseFlags>) -> Result<Source> {
    if !session.interactive {
        bail!("name a model: a Hugging Face repository (ORG/NAME) or a local .gguf file");
    }
    let unmeasured = BaseFlags::default();
    let base = base.unwrap_or(&unmeasured);
    let sketches: Vec<solver::Sketch> = PRESETS
        .iter()
        .map(|p| solver::sketch(&session.hw, base, p.weights_b, p.read_b))
        .collect();
    let has_gpu = sketches.iter().any(|s| s.on_gpu);
    let mut repos: Vec<String> = PRESETS.iter().map(|p| p.repo.to_owned()).collect();
    let mut labels: Vec<String> = PRESETS
        .iter()
        .zip(&sketches)
        .map(|(p, s)| {
            let here = if !s.fits {
                " (too large for this computer)".to_owned()
            } else if let Some(t) = s.tps {
                let slow = if t < solver::FAR_BELOW_FLOOR * f64::from(solver::CHAT_SPEED_FLOOR_TPS)
                {
                    ", too slow here"
                } else if has_gpu && !s.on_gpu {
                    ", partly in system RAM"
                } else {
                    ""
                };
                format!(" (about {t:.0} tok/s{slow})")
            } else {
                String::new()
            };
            format!("{}{here}  [{}]", p.label, p.repo)
        })
        .collect();
    if sketches.iter().any(|s| s.tps.is_some()) {
        println!(
            "\nSpeeds below are rough guides for 4- to 5-bit quants, from this machine's measured memory speed, early in a conversation and before MTP drafting. The plan checks the real files."
        );
    }
    let start = presets::starting_choice(&sketches, solver::CHAT_SPEED_FLOOR_TPS);
    let mut cached: Vec<String> = session
        .cache
        .local_ggufs()
        .into_iter()
        .map(|(repo, _)| repo)
        .collect();
    cached.dedup();
    for repo in cached {
        if !repos.contains(&repo) && repo != bench::PROBE_REPO {
            labels.push(format!("Downloaded earlier  [{repo}]"));
            repos.push(repo);
        }
    }
    labels.push("Another Hugging Face repository…".into());
    labels.push("A local GGUF file…".into());
    let picked = inquire::Select::new("Model:", labels.clone())
        .with_starting_cursor(start)
        .prompt()?;
    let i = labels
        .iter()
        .position(|l| *l == picked)
        .expect("picked from the list");
    if let Some(repo) = repos.get(i) {
        return Ok(Source::Hub(repo.clone()));
    }
    if i == repos.len() {
        let id = inquire::Text::new("Repository (ORG/NAME):").prompt()?;
        hf::validate_repo_id(id.trim())?;
        return Ok(Source::Hub(id.trim().to_owned()));
    }
    let path = inquire::Text::new("Path to a .gguf file (any shard):").prompt()?;
    Ok(Source::Local(PathBuf::from(path.trim())))
}

struct Choices {
    prefs: Preferences,
    workload: Workload,
    /// `None` when the user chose the context; then `prefs` holds it.
    context_goal: Option<ContextGoal>,
}

fn choose_knobs(session: &Session, knobs: &Knobs, target: &Target) -> Result<Choices> {
    let ask = session.interactive;
    let priority = match knobs.priority {
        Some(PriorityArg::Auto) => QualityPriority::Auto,
        Some(PriorityArg::MaxQuality) => QualityPriority::MaxQuality,
        Some(PriorityArg::Balanced) => QualityPriority::Balanced,
        Some(PriorityArg::MaxSpeed) => QualityPriority::MaxSpeed,
        None if ask && target.candidate.variants.len() > 1 => select(
            "Quality or speed:",
            &[
                (
                    "Auto (recommended): best quality that fits in GPU memory and stays fast",
                    QualityPriority::Auto,
                ),
                (
                    "Max Quality (5.25+ bits per weight: Q5–Q8)",
                    QualityPriority::MaxQuality,
                ),
                (
                    "Balanced (4–5.25 bits: Q4 / IQ4)",
                    QualityPriority::Balanced,
                ),
                (
                    "Max Speed / low footprint (under 4 bits)",
                    QualityPriority::MaxSpeed,
                ),
            ],
            0,
        )?,
        // Auto accepts any single quant (`--quant`, or a local file) that
        // fits, whatever its tier.
        None => QualityPriority::Auto,
    };
    let has_mmproj = target
        .hub
        .as_ref()
        .is_some_and(|(_, g)| !g.mmproj.is_empty());
    let workload = match knobs.workload {
        Some(WorkloadArg::Coding) => Workload::CodingAgents,
        Some(WorkloadArg::Chat) => Workload::FastChat,
        Some(WorkloadArg::Vision) => Workload::Vision,
        None if ask => {
            let mut options = vec![
                (
                    "Coding & Agents (tool calls, MTP drafts, aims for 30 tok/s)",
                    Workload::CodingAgents,
                ),
                ("Chat (aims for 15 tok/s)", Workload::FastChat),
            ];
            if has_mmproj {
                options.push(("Vision (attach the image projector)", Workload::Vision));
            }
            select("Workload:", &options, 0)?
        }
        None => Workload::CodingAgents,
    };
    let goal = if workload == Workload::CodingAgents {
        solver::CODING_CONTEXT
    } else {
        solver::CHAT_CONTEXT
    };
    let trained = target.candidate.metadata.context_length;
    // `None` stands for "let the tuner choose".
    let context: Option<u32> = match knobs.context {
        Some(c) => Some(c),
        None if ask => {
            let auto_label = format!(
                "Auto (recommended): as much as fits, up to {}K, without slowing the model",
                goal.steps(trained)[0] / 1024
            );
            let mut options: Vec<(&str, Option<u32>)> = vec![(auto_label.as_str(), None)];
            let sizes = [
                ("32K", 32_768),
                ("64K", 65_536),
                ("128K", 131_072),
                ("256K", 262_144),
                ("512K", 524_288),
            ];
            options.extend(
                sizes
                    .iter()
                    .filter(|&&(_, c)| trained == 0 || c <= trained)
                    .map(|&(label, c)| (label, Some(c))),
            );
            select("Context window:", &options, 0)?
        }
        None => None,
    };
    let headroom = match knobs.headroom {
        Some(HeadroomArg::Aggressive) => Headroom::Aggressive,
        Some(HeadroomArg::Balanced) => Headroom::Balanced,
        Some(HeadroomArg::Light) => Headroom::Light,
        None if ask => select(
            "Memory to leave for other apps:",
            &[
                (
                    "Aggressive (most memory for the model)",
                    Headroom::Aggressive,
                ),
                ("Balanced", Headroom::Balanced),
                ("Light / background (keep plenty free)", Headroom::Light),
            ],
            1,
        )?,
        None => Headroom::Balanced,
    };
    Ok(Choices {
        prefs: Preferences {
            headroom,
            priority,
            // With the context left to the tuner, the solver tries sizes
            // from the goal; this is only its floor.
            context_tokens: context.unwrap_or(goal.floor),
            display_vram_reserve_override: knobs.display_reserve.map(|g| g * GIB),
            mtp: workload == Workload::CodingAgents,
            speed_floor_tps: if workload == Workload::CodingAgents {
                solver::CODING_SPEED_FLOOR_TPS
            } else {
                solver::CHAT_SPEED_FLOOR_TPS
            },
        },
        workload,
        context_goal: context.is_none().then_some(goal),
    })
}

// ---- planning -------------------------------------------------------------

/// Solves, keeping MTP only if the chosen quant carries the draft layer.
/// With a context goal the solver chooses the context too; without one it
/// uses `prefs.context_tokens`.
fn solve(
    hw: &HardwareProfile,
    target: &Target,
    prefs: &Preferences,
    base: &BaseFlags,
    goal: Option<ContextGoal>,
) -> Result<LaunchPlan> {
    let run = |prefs: &Preferences| match goal {
        Some(goal) => solver::solve_auto_context(hw, &target.candidate, prefs, base, goal),
        None => solver::solve(hw, &target.candidate, prefs, base),
    };
    let mut plan = run(prefs)?;
    let has_mtp = target
        .candidate
        .variants
        .iter()
        .find(|v| v.label == plan.quant)
        .is_some_and(|v| v.weights.mtp_bytes > 0);
    if plan.mtp && !has_mtp {
        plan = run(&Preferences {
            mtp: false,
            ..prefs.clone()
        })?;
    }
    plan.notes.push(sampling_note(&target.sampling));
    Ok(plan)
}

/// The plan for the same quant at the next shorter context the goal
/// allows, for when llama.cpp's own estimate says the plan does not fit.
/// `None` without a goal, at the goal's floor, or if no shorter context
/// keeps the quant (which is already downloaded).
fn at_shorter_context(
    hw: &HardwareProfile,
    target: &Target,
    prefs: &Preferences,
    base: &BaseFlags,
    goal: Option<ContextGoal>,
    plan: &LaunchPlan,
) -> Option<LaunchPlan> {
    let goal = goal?;
    goal.steps(target.candidate.metadata.context_length)
        .into_iter()
        .filter(|&c| c < plan.context_tokens)
        .find_map(|context_tokens| {
            let fixed = Preferences {
                context_tokens,
                ..prefs.clone()
            };
            let mut shorter = solve(hw, target, &fixed, base, None).ok()?;
            (shorter.quant == plan.quant).then(|| {
                shorter.notes.push(format!(
                    "The context is {context_tokens} tokens: llama.cpp's own estimate showed {} would not fit. `--context` sets another size.",
                    plan.context_tokens
                ));
                shorter
            })
        })
}

/// `temp 1.0, top-k 20, top-p 0.95`, or a statement that the file has none.
fn describe_sampling(sampling: &[(&str, f64)]) -> String {
    if sampling.is_empty() {
        return "none recommended in the file".into();
    }
    sampling
        .iter()
        .map(|(name, value)| format!("{name} {value}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Where the server's sampling comes from. The launcher sets none: good
/// values differ by model, and llama.cpp applies the file's own.
fn sampling_note(sampling: &[(&str, f64)]) -> String {
    if sampling.is_empty() {
        "Sampling: the file recommends no settings, so llama.cpp's defaults apply unless your client sends its own. If the model card recommends values, set them in your client or pass them to the launcher (e.g. --temp 0.6).".into()
    } else {
        format!(
            "Sampling: the publisher's recommended settings from the file ({}), which llama.cpp applies unless your client sends its own.",
            describe_sampling(sampling)
        )
    }
}

/// Whether the vision projector must stay on the CPU: it may use the first
/// GPU only if reserving room for it there leaves the model's placement
/// unchanged.
fn mmproj_on_cpu(
    hw: &HardwareProfile,
    target: &Target,
    prefs: &Preferences,
    base: &BaseFlags,
    plan: &LaunchPlan,
    bytes: u64,
) -> bool {
    let mut trial = hw.clone();
    // The projector's weights plus room for its compute buffers.
    let extra = bytes + 512 * hardware::MIB;
    let Some(gpu) = trial.gpus.iter_mut().find(|g| hw.backend.can_use(g)) else {
        return true;
    };
    gpu.vram_total_bytes = gpu.vram_total_bytes.saturating_sub(extra);
    gpu.vram_free_bytes = gpu.vram_free_bytes.map(|f| f.saturating_sub(extra));
    // The same context as the plan, so only the projector's room differs.
    let prefs = Preferences {
        context_tokens: plan.context_tokens,
        ..prefs.clone()
    };
    match solve(&trial, target, &prefs, base, None) {
        Ok(p) => {
            !(p.quant == plan.quant
                && p.gpu_layers == plan.gpu_layers
                && p.tensor_split == plan.tensor_split
                && p.tensor_overrides == plan.tensor_overrides)
        }
        Err(_) => true,
    }
}

fn print_plan(plan: &LaunchPlan, target: &Target) {
    let download = target
        .quant(&plan.quant)
        .map(|q| format!(", {} file", fmt_gib(q.bytes())))
        .unwrap_or_default();
    println!(
        "\nPlan: {} ({:.2} bits per weight, {} tier{download})",
        plan.quant,
        plan.bits_per_weight,
        plan.tier.label()
    );
    if let Some(tps) = plan.predicted_tps {
        println!(
            "  Speed        about {tps:.0} tok/s predicted for sustained generation early in a conversation (before MTP drafting)"
        );
    }
    println!(
        "  Context      {} tokens; cache {} ({} on GPUs)",
        plan.context_tokens,
        fmt_gib(plan.memory.cache_bytes),
        fmt_gib(plan.memory.cache_on_gpu_bytes)
    );
    for d in &plan.memory.devices {
        println!(
            "  {:<12} {} layers, {} of {} usable",
            d.name,
            d.layers,
            fmt_gib(d.planned_bytes),
            fmt_gib(d.usable_bytes)
        );
    }
    let lazy = if plan.memory.ple_on_disk {
        "; per-layer embeddings read from disk"
    } else {
        ""
    };
    println!(
        "  System RAM   {} of {} usable{lazy}",
        fmt_gib(plan.memory.host_bytes),
        fmt_gib(plan.memory.host_usable_bytes)
    );
    for note in &plan.notes {
        println!("  Note: {note}");
    }
}

fn plan_only(model: &str, knobs: &Knobs) -> Result<()> {
    let mut session = Session::new(false)?;
    // Planning makes no downloads: use an installed build if there is one.
    let base = match github::newest_installed(&session.root) {
        Some(install) => {
            session.use_install(install);
            session.benchmark(false, false)?
        }
        None => {
            println!(
                "llama.cpp is not installed yet, so the GPU order is not verified (run `llama-tuner bootstrap`)."
            );
            BaseFlags::default()
        }
    };
    let target = load_target(
        &session.client,
        &parse_source(model)?,
        knobs.quant.as_deref(),
        "main",
    )?;
    let choices = choose_knobs(&session, knobs, &target)?;
    let plan = solve(
        &session.hw,
        &target,
        &choices.prefs,
        &base,
        choices.context_goal,
    )?;
    print_plan(&plan, &target);
    Ok(())
}

// ---- tune -----------------------------------------------------------------

fn tune(
    model: Option<String>,
    knobs: Knobs,
    build: BuildArgs,
    yes: bool,
    out: Option<PathBuf>,
    runs: Runs,
) -> Result<()> {
    let mut session = Session::new(yes)?;
    println!("llama-tuner {}", *VERSION);
    print!("{}", session.hw);

    let mut source = model.as_deref().map(parse_source).transpose()?;
    // Choosing from the menu: measure this machine first, so the menu can
    // say which models fit it and how fast they would run.
    let mut base = None;
    if source.is_none() && session.interactive {
        base = Some(measure_machine(&mut session, &build)?);
    }

    // Until a model is taken: a model far too slow here is caught before
    // its download, and the menu comes back.
    let (target, choices, mut plan, mmproj_file, mmproj_cpu) = loop {
        let source = match source.take() {
            Some(source) => source,
            None => choose_model(&session, base.as_ref())?,
        };
        // Interactively, a model that cannot be read or does not fit sends
        // the user back to the menu; otherwise it ends the run.
        let interactive = session.interactive;
        let back_to_menu = move |err: anyhow::Error| -> Result<()> {
            if !interactive {
                return Err(err);
            }
            println!("{err:#}\nChoose another model.");
            Ok(())
        };
        let target = match load_target(&session.client, &source, knobs.quant.as_deref(), "main") {
            Ok(target) => target,
            Err(err) => {
                back_to_menu(err)?;
                continue;
            }
        };
        let choices = choose_knobs(&session, &knobs, &target)?;
        if base.is_none() {
            base = Some(measure_machine(&mut session, &build)?);
        }
        let base = base.as_ref().expect("measured above");

        println!("\nStep 3: plan");
        let plan = match solve(
            &session.hw,
            &target,
            &choices.prefs,
            base,
            choices.context_goal,
        ) {
            Ok(plan) => plan,
            Err(err) => {
                back_to_menu(err)?;
                continue;
            }
        };
        let mut mmproj_file = None;
        let mut mmproj_cpu = false;
        if choices.workload == Workload::Vision {
            let picked = target
                .hub
                .as_ref()
                .and_then(|(_, g)| hf::pick_mmproj(&g.mmproj))
                .cloned();
            match picked {
                Some(file) => {
                    mmproj_cpu =
                        mmproj_on_cpu(&session.hw, &target, &choices.prefs, base, &plan, file.size);
                    mmproj_file = Some(file);
                }
                None => {
                    println!("Note: this model has no vision projector; Vision mode adds nothing.")
                }
            }
        }
        print_plan(&plan, &target);
        if solver::far_below_floor(&plan, choices.prefs.speed_floor_tps)
            && !keep_slow_model(&session, &plan)?
        {
            continue;
        }
        break (target, choices, plan, mmproj_file, mmproj_cpu);
    };
    let base = base.expect("measured before planning");

    // From here on nothing waits for the user, so keep the machine from
    // idling into sleep until `tune` returns (the guard is dropped then).
    // A leading `_` keeps the value alive; a bare `_` would drop it at once.
    let _awake = llama_tuner::awake::KeepAwake::new();

    // Download what is missing.
    let model_path = match (&target.hub, &target.local) {
        (_, Some(path)) => path.clone(),
        (Some((repo, _)), None) => {
            let quant = target
                .quant(&plan.quant)
                .expect("the solver picks from the listing");
            let mut files: Vec<&hf::RepoFile> = quant.shards.iter().collect();
            files.extend(mmproj_file.as_ref());
            let missing: Vec<&hf::RepoFile> = files
                .iter()
                .copied()
                .filter(|f| session.cache.cached(repo, f).is_none())
                .collect();
            let bytes: u64 = missing.iter().map(|f| f.size).sum();
            if bytes > 0 {
                if let Some(free) = paths::free_disk_bytes(&session.cache.root)
                    && free < bytes + 2 * GIB
                {
                    bail!(
                        "the download needs {} but only {} is free under {}",
                        fmt_gib(bytes),
                        fmt_gib(free),
                        session.cache.root.display()
                    );
                }
                if !session.confirm(&format!("Download {} ({})?", plan.quant, fmt_gib(bytes)))? {
                    bail!("stopped before downloading");
                }
            }
            let token = hf::token();
            let mut first = None;
            for file in &quant.shards {
                let path = session
                    .cache
                    .download(&session.client, repo, file, token.as_deref())?;
                first.get_or_insert(path);
            }
            first.expect("a quant has at least one shard")
        }
        (None, None) => unreachable!("a target is local or on the Hub"),
    };
    let mmproj_path = match (&mmproj_file, &target.hub) {
        (Some(file), Some((repo, _))) => Some(session.cache.download(
            &session.client,
            repo,
            file,
            hf::token().as_deref(),
        )?),
        _ => None,
    };

    // Check the plan with llama.cpp itself.
    println!("\nStep 4: check");
    let install = session.install()?.clone();
    let meta = &target.candidate.metadata;
    let shorter = |plan: &LaunchPlan| {
        at_shorter_context(
            &session.hw,
            &target,
            &choices.prefs,
            &base,
            choices.context_goal,
            plan,
        )
    };
    let fitted = check_plan(&install, &mut plan, &model_path, &target, &shorter)?;
    let alias = target.alias(&plan.quant);
    let parts = SpecParts {
        server: install.binary("llama-server"),
        model: model_path.clone(),
        alias,
        workload: choices.workload,
        mmproj: mmproj_path.clone(),
        mmproj_on_cpu: mmproj_cpu,
    };
    let log_dir = session.root.join("logs");
    let timeout = Duration::from_secs(900);
    let fit_exe = install.binary("llama-fit-params");
    // Step 5, or a single live run. A closure, so that one place below
    // decides what a failure means.
    let mut measure = || -> Result<Option<validate::LiveResult>> {
        // A request that failed after the model loaded is not a placement
        // problem (a GPU short of memory was already handled by recovery),
        // so llama.cpp's fitter would not help it.
        let refit =
            |err: &anyhow::Error| !fitted && err.downcast_ref::<validate::RequestError>().is_none();
        let log = log_dir.join("live-check.log");
        let check = |plan: &LaunchPlan| validate::live_check(&parts.spec(plan), &log, timeout);
        if runs.trials {
            println!("\nStep 5: measure settings with the real model");
            println!(
                "  Each run starts llama-server on 127.0.0.1, reads a code prompt and generates text; this takes a few minutes."
            );
            let outcome = load_with_recovery(&mut plan, &fit_exe, &model_path, meta, |plan| {
                let template = parts.spec(plan);
                let setup = trial::Setup {
                    template: &template,
                    fit_exe: &fit_exe,
                    model: &model_path,
                    log_dir: &log_dir,
                    load_timeout: timeout,
                    floor_tps: choices.prefs.speed_floor_tps,
                };
                trial::run(&setup, plan, &session.hw, meta, &mut print_trial)
            });
            match outcome {
                Ok(report) => {
                    for note in &report.summary {
                        println!("  {note}");
                    }
                    let t = &report.measured.timed;
                    let live = validate::LiveResult {
                        load_seconds: report.measured.load_seconds,
                        prompt_tokens: t.prompt_tokens,
                        prompt_per_second: t.prompt_per_second,
                        generated_tokens: t.generated_tokens,
                        generated_per_second: t.generated_per_second,
                        draft: t.draft,
                    };
                    plan = report.plan;
                    Ok(Some(live))
                }
                Err(err) if refit(&err) => {
                    println!("  {err:#}");
                    println!("  Asking llama.cpp's fitter for a placement instead…");
                    let fit = validate::fit_placement(&fit_exe, &plan, &model_path, meta)?;
                    validate::adopt(&mut plan, fit);
                    load_with_recovery(&mut plan, &fit_exe, &model_path, meta, check).map(Some)
                }
                Err(err) => Err(err),
            }
        } else if runs.live_check {
            match load_with_recovery(&mut plan, &fit_exe, &model_path, meta, check) {
                Ok(result) => Ok(Some(result)),
                Err(err) if refit(&err) => {
                    println!("The planned placement did not run: {err:#}");
                    println!("Asking llama.cpp's fitter for a placement instead…");
                    let fit = validate::fit_placement(&fit_exe, &plan, &model_path, meta)?;
                    validate::adopt(&mut plan, fit);
                    load_with_recovery(&mut plan, &fit_exe, &model_path, meta, check).map(Some)
                }
                Err(err) => Err(err),
            }
        } else {
            Ok(None)
        }
    };
    let live = match measure() {
        Ok(live) => live,
        // The model loaded but its requests failed: degrade to the planned
        // settings, which llama.cpp's estimate accepted, rather than end
        // without a launcher. A model that does not load at all still fails.
        Err(err) => match err.downcast_ref::<validate::RequestError>() {
            Some(request) => {
                unmeasured(request, &mut plan, &session.hw, &log_dir);
                None
            }
            None => return Err(err),
        },
    };
    let spec = parts.spec(&plan);
    if let Some(r) = &live {
        println!(
            "Live run: loaded in {:.0} s; prefill {:.0} tok/s ({} tokens), generation {:.1} tok/s ({} tokens)",
            r.load_seconds,
            r.prompt_per_second,
            r.prompt_tokens,
            r.generated_per_second,
            r.generated_tokens
        );
        if let Some((drafted, accepted)) = r.draft {
            println!("  MTP drafts accepted: {accepted} of {drafted}");
        }
        if !runs.trials
            && let Some(tps) = plan.predicted_tps
        {
            println!(
                "  The plan predicted about {tps:.0} tok/s sustained. A 128-token check runs in the first few seconds, which on many machines are faster than what follows, before power or heat limits apply."
            );
        }
    }

    // Step 6: the launcher.
    let dir = match out {
        Some(dir) => dir,
        None => std::env::current_dir()?,
    };
    let launcher = emitter::write_launcher(&dir, &spec)?;
    println!("\nWrote {}", launcher.display());
    println!(
        "\nCommand:\n  {}\n",
        emitter::command_line(&spec, Shell::for_this_os())
    );
    print!("{}", emitter::ide_snippet(&spec));
    if Shell::for_this_os() == Shell::PowerShell {
        println!(
            "\nIf PowerShell refuses to run scripts: powershell -ExecutionPolicy Bypass -File \"{}\"",
            launcher.display()
        );
    }
    Ok(())
}

/// Says why step 5 could not measure the settings, and notes it in the
/// plan (the launcher's header carries the plan's notes). The model loaded,
/// so the launcher keeps the settings llama.cpp's estimate accepted.
fn unmeasured(
    err: &validate::RequestError,
    plan: &mut LaunchPlan,
    hw: &HardwareProfile,
    log_dir: &Path,
) {
    println!("  The settings could not be measured: {}", err.message);
    // RAM is what other apps compete for; with unified memory (Apple
    // Silicon) the GPU's share is RAM too.
    let unified = hw.gpus.iter().any(|g| g.unified_memory);
    let ram = (unified || plan.memory.devices.is_empty())
        .then(hardware::available_memory_bytes)
        .flatten()
        .map(|free| {
            format!(
                " {} of RAM is free now, and the plan needs about {}.",
                fmt_gib(free),
                fmt_gib(plan.memory.ram_needed_bytes(unified))
            )
        })
        .unwrap_or_default();
    let why = if err.failure.memory {
        format!(
            "The server ran out of memory while answering.{ram} Close other apps (virtual machines take the most) and run `tune` again to measure these settings."
        )
    } else {
        format!(
            "The server logs are in {}; running `tune` again will measure these settings.",
            log_dir.display()
        )
    };
    println!("  {why}");
    println!(
        "  The launcher uses the planned settings anyway: the model loaded, and llama.cpp's estimate says they fit."
    );
    plan.notes.push(format!(
        "Not measured: the model loaded, but its test requests failed ({}). {why}",
        err.message.trim_start_matches("test generation failed: ")
    ));
}

/// Which `llama-server` runs `tune` makes.
#[derive(Clone, Copy)]
struct Runs {
    /// Measure alternative settings with the real model.
    trials: bool,
    /// At least check once that the model loads and runs.
    live_check: bool,
}

/// One line per trial, as it finishes.
/// Steps 1 and 2: llama.cpp and the benchmark, with the machine kept awake.
fn measure_machine(session: &mut Session, build: &BuildArgs) -> Result<BaseFlags> {
    let _awake = llama_tuner::awake::KeepAwake::new();
    println!("\nStep 1: llama.cpp");
    session.bootstrap(build)?;
    println!("\nStep 2: benchmark");
    session.benchmark(false, true)
}

/// Whether to go on with a plan predicted far below the workload's speed
/// floor, whose note (printed with the plan) says what would reach it.
fn keep_slow_model(session: &Session, plan: &LaunchPlan) -> Result<bool> {
    if session.assume_yes {
        println!("Continuing with {} because of --yes.", plan.quant);
        return Ok(true);
    }
    if !session.interactive {
        bail!(
            "{} is predicted to run under half the speed this workload aims for here (see the note above); choose a smaller model or a lighter quant, or pass --yes to tune it anyway",
            plan.quant
        );
    }
    let go_on = format!("Continue with {} anyway", plan.quant);
    select(
        "This model would be far too slow here (see the note above). What now?",
        &[("Choose another model", false), (go_on.as_str(), true)],
        0,
    )
}

/// Runs `attempt` (trials or a live check) with `plan`, changing the plan
/// the way a failed server's log points to ([`validate::with_recovery`]).
fn load_with_recovery<T>(
    plan: &mut LaunchPlan,
    fit_exe: &Path,
    model: &Path,
    meta: &ModelMetadata,
    attempt: impl FnMut(&LaunchPlan) -> Result<T>,
) -> Result<T> {
    validate::with_recovery(
        plan,
        |p| validate::fit_placement(fit_exe, p, model, meta),
        attempt,
        &mut |change| println!("  {change}"),
    )
}

fn print_trial(t: &trial::Trial) {
    let what = match &t.outcome {
        trial::Outcome::Measured(m) => format!(
            "prefill {:>6.0} tok/s   generation {:>6.1} tok/s{}",
            m.timed.prompt_per_second,
            m.timed.generated_per_second,
            m.timed
                .draft
                .filter(|&(n, _)| n > 0)
                .map(|(n, a)| format!("   drafts accepted {:.0}%", a as f64 * 100.0 / n as f64))
                .unwrap_or_default()
        ),
        trial::Outcome::Skipped(why) => format!("skipped: {why}"),
        trial::Outcome::Failed(why) => {
            format!("did not run: {}", why.lines().next().unwrap_or_default())
        }
        trial::Outcome::Interrupted(why) => format!("did not count: {why}"),
    };
    // A candidate's score against the planned runs either side of it, and
    // the gain it needed; or why the comparison did not count.
    let verdict = t
        .verdict
        .map(|v| {
            if v.steady() {
                format!(
                    "   {:+.0}% (needs over +{:.0}%)",
                    (v.score - 1.0) * 100.0,
                    v.needed * 100.0
                )
            } else {
                format!(
                    "   not judged: the planned runs either side differed by {:.0}% in score",
                    v.plan_spread * 100.0
                )
            }
        })
        .unwrap_or_default();
    println!("  {:<34} {what}{verdict}", t.label);
}

/// The parts of a [`LaunchSpec`] that do not depend on the plan. A spec
/// borrows its plan, so after a refit it is rebuilt around the new plan.
struct SpecParts {
    server: PathBuf,
    model: PathBuf,
    alias: String,
    workload: Workload,
    mmproj: Option<PathBuf>,
    mmproj_on_cpu: bool,
}

impl SpecParts {
    // The explicit `'a` says the spec lives no longer than the plan it borrows.
    fn spec<'a>(&self, plan: &'a LaunchPlan) -> LaunchSpec<'a> {
        LaunchSpec {
            server: self.server.clone(),
            model: self.model.clone(),
            alias: self.alias.clone(),
            plan,
            workload: self.workload,
            port: emitter::DEFAULT_PORT,
            mmproj: self.mmproj.clone(),
            mmproj_on_cpu: self.mmproj_on_cpu,
            mtp_sidecar: None,
        }
    }
}

/// Compares the plan with llama.cpp's own memory estimate. If it does not
/// fit, first tries the same quant at a shorter context (when the tuner
/// chose the context, `shorter` offers one), so a longer context never
/// costs placement; then switches to llama.cpp's fitter. Returns whether it
/// switched to the fitter.
///
/// `&dyn Fn(...)` is a borrowed closure: the caller's environment (the
/// hardware, the model, the preferences) stays with the caller.
fn check_plan(
    install: &github::Install,
    plan: &mut LaunchPlan,
    model: &Path,
    target: &Target,
    shorter: &dyn Fn(&LaunchPlan) -> Option<LaunchPlan>,
) -> Result<bool> {
    let exe = install.binary("llama-fit-params");
    loop {
        if fits_estimate(&exe, plan, model, target, install)? {
            return Ok(false);
        }
        match shorter(plan) {
            Some(next) => {
                println!(
                    "  Trying {} tokens of context with the same placement rules…",
                    next.context_tokens
                );
                *plan = next;
            }
            None => break,
        }
    }
    println!("  Asking llama.cpp's fitter for a placement instead…");
    let fit = validate::fit_placement(&exe, plan, model, &target.candidate.metadata)?;
    validate::adopt(plan, fit);
    Ok(true)
}

/// Prints llama.cpp's estimate for `plan` and whether it fits.
fn fits_estimate(
    exe: &Path,
    plan: &LaunchPlan,
    model: &Path,
    target: &Target,
    install: &github::Install,
) -> Result<bool> {
    let uses = match validate::fit_print(exe, plan, model, &target.candidate.metadata) {
        Ok(uses) => uses,
        Err(err) => {
            if format!("{err:#}").contains("unknown model architecture") {
                bail!(
                    "this model's architecture ({}) is newer than llama.cpp {}. Try `--build newest`, or wait for the next stable release.",
                    target.candidate.metadata.architecture,
                    install.tag
                );
            }
            return Err(err);
        }
    };
    let over = validate::overruns(&uses, plan);
    for u in &uses {
        let draft = if u.draft_mib > 0 {
            format!(", MTP draft context about {} MiB", u.draft_mib)
        } else {
            String::new()
        };
        println!(
            "  llama.cpp estimate {:<6} {} (weights {} MiB, cache {} MiB, compute {} MiB{draft})",
            u.device,
            fmt_gib(u.total_bytes()),
            u.model_mib,
            u.context_mib,
            u.compute_mib
        );
    }
    if over.is_empty() {
        println!("  The plan fits llama.cpp's estimate.");
        return Ok(true);
    }
    for o in &over {
        println!(
            "  {} would need {}, but {} is usable",
            o.device,
            fmt_gib(o.needed_bytes),
            fmt_gib(o.usable_bytes)
        );
    }
    Ok(false)
}
