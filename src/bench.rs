//! Micro-benchmark sweep: runs `llama-bench -o json` on a small probe model
//! to pick the thread count, flash attention and KV cache type, and to
//! measure the memory bandwidth each GPU and the CPU really achieve, which
//! the solver uses to predict generation speed.
//!
//! The sweep follows the requirements: threads `[P, max(1, P − 2)]` where P
//! is the performance-core count, flash attention on and off, KV cache f16
//! and q8_0. A quantized V cache needs flash attention, so q8_0 runs only
//! with it on. Each configuration is scored `0.7 × tg + 0.3 × pp`, with
//! each speed first divided by the best seen in the sweep so the weights
//! mean what they say (raw prefill speeds are 10–30× generation speeds and
//! would otherwise decide the result alone).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::hardware::{Arch, Backend, HardwareProfile};
use crate::hf;
use crate::solver::{BaseFlags, KvCacheType, MeasuredBandwidth};

/// The probe: a 2B dense model, small enough to download quickly (1.5 GB)
/// and run anywhere, big enough that timings are stable.
pub const PROBE_REPO: &str = "ibm-granite/granite-3.3-2b-instruct-GGUF";
pub const PROBE_FILE: &str = "granite-3.3-2b-instruct-Q4_K_M.gguf";

/// Prompt and generation lengths for each test.
const PROMPT_TOKENS: u32 = 512;
const GEN_TOKENS: u32 = 128;

/// Seconds llama-bench pauses before each test (`--delay`). On an M2 Max,
/// back-to-back tests ran about 25% slower than the first one whatever the
/// setting, so without a pause the sweep ranks tests by their position;
/// 10 s brought every test back to the same speed.
const COOL_OFF_SECONDS: u32 = 10;

/// How long each bandwidth test aims to generate, in seconds. Many
/// machines start fast and slow down once power or heat limits apply, and
/// how soon varies by vendor, cooling and settings (an M2 Max GPU slowed by
/// 25–40% after 4–6 s; laptop CPU and GPU boost windows commonly last tens
/// of seconds). Only the second half of the test counts, so the figure is
/// the speed a long generation sees once it has settled. Repetitions are
/// worked out from a measured speed, so the test lasts about this long on
/// any hardware.
const BANDWIDTH_TEST_SECONDS: f64 = 20.0;

/// Bounds on repetitions per bandwidth test: enough for a median, and a cap
/// for very fast GPUs.
const MIN_REPETITIONS: u32 = 8;
const MAX_REPETITIONS: u32 = 200;

/// Tokens in the short run that times the CPU before its bandwidth test.
const TIMING_TOKENS: u32 = 32;

/// Configurations scoring within this share of the best count as a tie.
/// Repeated llama-bench runs typically vary by about 1%.
const TIE: f64 = 0.02;

/// Downloads the probe into the Hugging Face cache (once) and returns its path.
pub fn probe_model(client: &Client, cache: &hf::Cache) -> Result<PathBuf> {
    let token = hf::token();
    let repo = hf::fetch_repo(client, PROBE_REPO, "main", token.as_deref())?;
    let file = repo
        .files
        .iter()
        .find(|f| f.path == PROBE_FILE)
        .with_context(|| format!("{PROBE_REPO} no longer has {PROBE_FILE}"))?;
    cache.download(client, &repo, file, token.as_deref())
}

/// The probe if it is already cached, without touching the network.
pub fn cached_probe(cache: &hf::Cache) -> Option<PathBuf> {
    cache
        .local_ggufs()
        .into_iter()
        .find(|(repo, path)| repo == PROBE_REPO && path.ends_with(PROBE_FILE))
        .map(|(_, path)| path)
}

/// One result object from `llama-bench -o json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchRun {
    pub n_threads: u32,
    /// -1 auto, 0 off, 1 on.
    pub flash_attn: i32,
    pub type_k: String,
    pub type_v: String,
    pub n_gpu_layers: i32,
    /// `auto`, or the devices used, e.g. `CUDA1`.
    #[serde(default)]
    pub devices: String,
    pub n_prompt: u32,
    pub n_gen: u32,
    pub model_size: u64,
    /// Mean tokens per second over the repetitions.
    pub avg_ts: f64,
    #[serde(default)]
    pub stddev_ts: f64,
    /// Tokens per second of each repetition, in the order they ran.
    #[serde(default)]
    pub samples_ts: Vec<f64>,
}

impl BenchRun {
    /// The speed once it has settled: the median of the repetitions that
    /// started in the second half of the run's time (at least the last
    /// three), or the mean if there are fewer than four repetitions.
    pub fn settled_ts(&self) -> f64 {
        let samples = &self.samples_ts;
        if samples.len() < 4 || samples.iter().any(|&ts| ts <= 0.0) {
            return self.avg_ts;
        }
        let seconds = |ts: f64| f64::from(self.n_gen) / ts;
        let half = samples.iter().map(|&ts| seconds(ts)).sum::<f64>() / 2.0;
        let mut elapsed = 0.0;
        let mut late = Vec::new();
        for &ts in samples {
            if elapsed >= half {
                late.push(ts);
            }
            elapsed += seconds(ts);
        }
        if late.len() < 3 {
            late = samples[samples.len() - 3..].to_vec();
        }
        late.sort_by(f64::total_cmp);
        late[late.len() / 2]
    }
}

/// Repetitions that make a bandwidth test last about
/// [`BANDWIDTH_TEST_SECONDS`] at `tokens_per_second`.
pub fn repetitions_for(tokens_per_second: f64) -> u32 {
    let reps = BANDWIDTH_TEST_SECONDS * tokens_per_second / f64::from(GEN_TOKENS);
    if reps.is_finite() {
        // `as` saturates for out-of-range floats, so this cannot wrap.
        (reps.ceil() as u32).clamp(MIN_REPETITIONS, MAX_REPETITIONS)
    } else {
        MIN_REPETITIONS
    }
}

pub fn parse_runs(json: &str) -> Result<Vec<BenchRun>> {
    serde_json::from_str(json).context("parsing llama-bench JSON output")
}

/// `-ngl` for the sweep: everything on the GPU, or nothing.
fn sweep_gpu_layers(hw: &HardwareProfile) -> &'static str {
    // AGENTS.md: no GPU offload on Windows ARM64.
    if hw.backend == Backend::Cpu || hw.is_windows_arm64() {
        "0"
    } else {
        "99"
    }
}

fn thread_counts(hw: &HardwareProfile) -> Vec<u32> {
    let p = hw.cpu.performance_cores.max(1);
    let mut counts = vec![p, p.saturating_sub(2).max(1)];
    counts.dedup();
    counts
}

/// The `llama-bench` invocations for the sweep, each a list of arguments.
pub fn sweep_args(hw: &HardwareProfile, probe: &Path, repetitions: u32) -> Vec<Vec<String>> {
    let threads = thread_counts(hw)
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let common = |extra: &[&str]| -> Vec<String> {
        let mut args: Vec<String> = [
            "-m",
            &probe.to_string_lossy(),
            "-o",
            "json",
            "-r",
            &repetitions.to_string(),
            "-p",
            &PROMPT_TOKENS.to_string(),
            "-n",
            &GEN_TOKENS.to_string(),
            "-t",
            &threads,
            "-ngl",
            sweep_gpu_layers(hw),
            "--delay",
            &COOL_OFF_SECONDS.to_string(),
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        args.extend(extra.iter().map(|s| s.to_string()));
        args
    };
    vec![
        common(&["-fa", "on,off", "-ctk", "f16", "-ctv", "f16"]),
        common(&["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]),
    ]
}

/// Whether the sweep itself runs on the CPU (no GPU offload).
fn sweep_on_cpu(hw: &HardwareProfile) -> bool {
    sweep_gpu_layers(hw) == "0"
}

/// Where a bandwidth test runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Processor {
    /// Every GPU; with two or more, `-dev A,B` measures each on its own.
    Gpu,
    /// The CPU alone (`-ngl 0`).
    Cpu,
}

/// Where the sweep ran, and so whose speed it already measured.
pub fn sweep_processor(hw: &HardwareProfile) -> Processor {
    if sweep_on_cpu(hw) {
        Processor::Cpu
    } else {
        Processor::Gpu
    }
}

/// The processors to measure: the GPU, unless the sweep itself ran on the
/// CPU, and always the CPU.
pub fn processors(hw: &HardwareProfile) -> Vec<Processor> {
    if sweep_on_cpu(hw) {
        vec![Processor::Cpu]
    } else {
        vec![Processor::Gpu, Processor::Cpu]
    }
}

/// One bandwidth test with the sweep's chosen flags: `repetitions` × 128
/// generated tokens after a cool-off pause.
pub fn bandwidth_args(
    hw: &HardwareProfile,
    probe: &Path,
    chosen: &Config,
    on: Processor,
    repetitions: u32,
) -> Vec<String> {
    let mut args = generation_args(probe, chosen, repetitions, GEN_TOKENS);
    args.extend(["--delay".to_owned(), COOL_OFF_SECONDS.to_string()]);
    let ids = gpu_devices(hw);
    let devices = ids.join(",");
    let placement: &[&str] = match on {
        Processor::Gpu if ids.len() >= 2 => &["-ngl", "99", "-dev", &devices],
        Processor::Gpu => &["-ngl", "99"],
        Processor::Cpu => &["-ngl", "0"],
    };
    args.extend(placement.iter().map(|s| s.to_string()));
    args
}

/// A short CPU run whose speed sets the repetitions of the CPU test.
pub fn cpu_timing_args(probe: &Path, chosen: &Config) -> Vec<String> {
    let mut args = generation_args(probe, chosen, 1, TIMING_TOKENS);
    args.extend(["-ngl".to_owned(), "0".to_owned()]);
    args
}

fn generation_args(probe: &Path, chosen: &Config, repetitions: u32, tokens: u32) -> Vec<String> {
    [
        "-m",
        &probe.to_string_lossy(),
        "-o",
        "json",
        "-r",
        &repetitions.to_string(),
        "-p",
        "0",
        "-n",
        &tokens.to_string(),
        "-t",
        &chosen.threads.to_string(),
        "-fa",
        if chosen.flash_attn { "on" } else { "off" },
        "-ctk",
        chosen.kv_cache_type.as_flag(),
        "-ctv",
        chosen.kv_cache_type.as_flag(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// Runs `llama-bench` with `args` and returns its results.
pub fn run(exe: &Path, args: &[String], label: &str) -> Result<Vec<BenchRun>> {
    let spinner = ProgressBar::new_spinner().with_style(
        ProgressStyle::with_template("{spinner} {msg} ({elapsed})").expect("valid template"),
    );
    spinner.set_message(label.to_owned());
    spinner.enable_steady_tick(Duration::from_millis(120));
    let output = Command::new(exe)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("starting {}", exe.display()));
    spinner.finish_and_clear();
    let output = output?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: Vec<&str> = stderr.lines().rev().take(15).collect();
        bail!(
            "llama-bench failed ({}):\n{}",
            output.status,
            tail.into_iter().rev().collect::<Vec<_>>().join("\n")
        );
    }
    parse_runs(&String::from_utf8_lossy(&output.stdout))
}

// ---------------------------------------------------------------------------
// Scoring
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Config {
    pub threads: u32,
    pub flash_attn: bool,
    pub kv_cache_type: KvCacheType,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Scored {
    pub config: Config,
    /// Prefill speed, tokens per second.
    pub pp_ts: f64,
    /// Generation speed, tokens per second.
    pub tg_ts: f64,
    /// [`speed_score`] of tg/best tg and pp/best pp; 1.0 means best at both.
    pub score: f64,
}

/// The score of a run: generation counts 0.7 and prefill 0.3, each given
/// as a ratio to a reference, so 1.0 means as fast as the reference at
/// both. Raw prefill speeds are 10–30× generation speeds and would decide
/// alone. The sweep ranks its configurations with it and the trials rank
/// settings with it (AGENTS.md), so both call this one function. It is a
/// weighted sum, so it also weighs two measures' errors.
pub fn speed_score(generation: f64, prefill: f64) -> f64 {
    0.7 * generation + 0.3 * prefill
}

fn kv_type(name: &str) -> Option<KvCacheType> {
    match name {
        "f16" => Some(KvCacheType::F16),
        "q8_0" => Some(KvCacheType::Q8_0),
        "q4_0" => Some(KvCacheType::Q4_0),
        _ => None,
    }
}

/// Scores every configuration that has both a prefill and a generation
/// result, best first.
pub fn score(runs: &[BenchRun]) -> Vec<Scored> {
    let mut by_config: Vec<(Config, Option<f64>, Option<f64>)> = Vec::new();
    for run in runs
        .iter()
        .filter(|r| r.devices == "auto" || r.devices.is_empty())
    {
        let Some(kv) = kv_type(&run.type_k).filter(|_| run.type_k == run.type_v) else {
            continue;
        };
        let config = Config {
            threads: run.n_threads,
            flash_attn: run.flash_attn == 1,
            kv_cache_type: kv,
        };
        let i = match by_config.iter().position(|(c, _, _)| *c == config) {
            Some(i) => i,
            None => {
                by_config.push((config, None, None));
                by_config.len() - 1
            }
        };
        if run.n_prompt > 0 && run.n_gen == 0 {
            by_config[i].1 = Some(run.avg_ts);
        } else if run.n_gen > 0 && run.n_prompt == 0 {
            by_config[i].2 = Some(run.avg_ts);
        }
    }
    let complete: Vec<(Config, f64, f64)> = by_config
        .into_iter()
        .filter_map(|(c, pp, tg)| Some((c, pp?, tg?)))
        .filter(|(_, pp, tg)| pp.is_finite() && tg.is_finite() && *pp > 0.0 && *tg > 0.0)
        .collect();
    let best_pp = complete.iter().map(|c| c.1).fold(0.0, f64::max);
    let best_tg = complete.iter().map(|c| c.2).fold(0.0, f64::max);
    let mut scored: Vec<Scored> = complete
        .into_iter()
        .map(|(config, pp_ts, tg_ts)| Scored {
            config,
            pp_ts,
            tg_ts,
            score: speed_score(tg_ts / best_tg, pp_ts / best_pp),
        })
        .collect();
    scored.sort_by(|a, b| b.score.total_cmp(&a.score));
    scored
}

/// The configuration to use. Among those within `TIE` of the best, prefer
/// flash attention on (smaller compute buffers), then an f16 cache, then
/// fewer threads (more left for the OS).
///
/// The sweep runs with an almost empty cache, where the cache type cannot
/// show its cost: a q8_0 cache generates as fast as f16 there, and slower
/// deep into a conversation on most hardware measured. On an M2 Max, 11%
/// slower at 32K and 64K tokens for Llama 3.1 8B (testdata/measured/depth.json);
/// on one A100, 55% of f16's speed at 64K, as published by others (sotaaz.com,
/// "llama.cpp KV Cache Quantization, Measured on One A100"). So a tie keeps f16; the solver still
/// gives a quant q8_0 when f16 does not fit it.
pub fn choose(scored: &[Scored]) -> Option<Scored> {
    let best = scored.first()?.score;
    scored
        .iter()
        .filter(|s| s.score >= best * (1.0 - TIE))
        // `max_by_key` compares the tuples field by field, so each field only
        // breaks ties left by the ones before it.
        .max_by_key(|s| {
            (
                s.config.flash_attn,
                s.config.kv_cache_type == KvCacheType::F16,
                std::cmp::Reverse(s.config.threads),
            )
        })
        .copied()
}

impl From<Config> for BaseFlags {
    fn from(c: Config) -> Self {
        Self {
            threads: Some(c.threads),
            flash_attn: c.flash_attn,
            kv_cache_type: c.kv_cache_type,
            bandwidth: MeasuredBandwidth::default(),
        }
    }
}

/// Bandwidth a generation run achieved once settled, in GB/s. The probe
/// ties its output layer to its input embeddings, so each token reads the
/// whole file once and speed × file size is the bytes moved per second.
fn achieved_gbps(run: &BenchRun) -> u32 {
    (run.settled_ts() * run.model_size as f64 / 1e9).round() as u32
}

/// The GPUs' llama.cpp device names, in llama.cpp's order. The bandwidth
/// tests run on these, and [`measured_bandwidth`] credits their results to
/// them, so both must read the same list.
fn gpu_devices(hw: &HardwareProfile) -> Vec<&str> {
    hw.gpus
        .iter()
        .filter_map(|g| g.backend_device.as_deref())
        .collect()
}

/// What the bandwidth tests measured. A GPU run on `auto` devices ran on the
/// only GPU; a `-dev` run names its device. Timing runs are ignored.
pub fn measured_bandwidth(hw: &HardwareProfile, runs: &[BenchRun]) -> MeasuredBandwidth {
    let ids = gpu_devices(hw);
    let generation = runs
        .iter()
        .filter(|r| r.n_gen == GEN_TOKENS && r.n_prompt == 0);
    let gpus = generation
        .clone()
        .filter(|r| r.n_gpu_layers > 0)
        .filter_map(|r| {
            let device = match (r.devices.as_str(), ids.as_slice()) {
                ("auto" | "", [only]) => (*only).to_owned(),
                ("auto" | "", _) => return None,
                (named, _) if !named.contains('/') => named.to_owned(),
                _ => return None,
            };
            Some((device, achieved_gbps(r)))
        })
        .collect();
    MeasuredBandwidth {
        gpus,
        cpu: generation
            .clone()
            .find(|r| r.n_gpu_layers == 0)
            .map(achieved_gbps),
    }
}

// ---------------------------------------------------------------------------
// Results cache
// ---------------------------------------------------------------------------

/// Bumped whenever the sweep measures something new, so results saved by
/// an older version are measured again instead of read with gaps.
/// Version 2 added the CPU run and single-GPU bandwidth; version 3 takes
/// bandwidth from the settled second half of a timed test.
const RESULT_VERSION: u32 = 3;

/// A finished sweep, saved so later runs can skip it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchResult {
    /// Results without the field are from version 1.
    #[serde(default = "version_1")]
    pub version: u32,
    pub build: String,
    pub hardware_key: String,
    /// The architecture llama.cpp ran as. Results without it come from
    /// versions that used llama.cpp built for the tuner's own architecture.
    #[serde(default)]
    pub arch: Option<Arch>,
    pub scored: Vec<Scored>,
    pub chosen: Scored,
    pub bandwidth: MeasuredBandwidth,
}

fn version_1() -> u32 {
    1
}

impl BenchResult {
    pub fn new(
        build: String,
        hw: &HardwareProfile,
        scored: Vec<Scored>,
        chosen: Scored,
        bandwidth: MeasuredBandwidth,
    ) -> Self {
        Self {
            version: RESULT_VERSION,
            build,
            hardware_key: hardware_key(hw),
            arch: Some(hw.arch),
            scored,
            chosen,
            bandwidth,
        }
    }

    /// The flags to launch with, carrying the measured bandwidth.
    pub fn base_flags(&self) -> BaseFlags {
        BaseFlags {
            bandwidth: self.bandwidth.clone(),
            ..self.chosen.config.into()
        }
    }
}

/// Identifies the hardware a result belongs to: CPU, GPUs and backend.
/// Free memory is left out because it changes from run to run.
pub fn hardware_key(hw: &HardwareProfile) -> String {
    let gpus: Vec<String> = hw
        .gpus
        .iter()
        .map(|g| {
            format!(
                "{}|{}|{}",
                g.name,
                g.vram_total_bytes,
                g.backend_device.as_deref().unwrap_or("")
            )
        })
        .collect();
    let text = format!(
        "{}|{}|{}|{}|{}|{}",
        hw.cpu.brand,
        hw.cpu.physical_cores,
        hw.cpu.performance_cores,
        hw.memory.total_bytes,
        hw.backend,
        gpus.join(";")
    );
    let digest = Sha256::digest(text.as_bytes());
    digest[..8].iter().map(|b| format!("{b:02x}")).collect()
}

fn result_path(root: &Path, build: &str, key: &str) -> PathBuf {
    root.join("bench").join(format!("{build}-{key}.json"))
}

pub fn load_result(root: &Path, build: &str, hw: &HardwareProfile) -> Option<BenchResult> {
    let bytes = std::fs::read(result_path(root, build, &hardware_key(hw))).ok()?;
    // A result from an older version, or one that no longer parses, is
    // treated as missing, so the sweep runs again.
    serde_json::from_slice::<BenchResult>(&bytes)
        .ok()
        .filter(|r| r.version == RESULT_VERSION && measured_natively(r, hw))
}

/// Whether `result` was measured with the llama.cpp build `hw` runs. The
/// hardware key cannot tell: under emulation the CPU reports the same
/// made-up name either way.
fn measured_natively(result: &BenchResult, hw: &HardwareProfile) -> bool {
    // Before the field existed, llama.cpp was always built for the tuner's
    // own architecture, which is the machine's unless it is emulated.
    result.arch.unwrap_or(Arch::current()) == hw.arch
}

pub fn save_result(root: &Path, result: &BenchResult) -> Result<()> {
    let path = result_path(root, &result.build, &result.hardware_key);
    std::fs::create_dir_all(path.parent().expect("has a parent"))?;
    std::fs::write(&path, serde_json::to_vec_pretty(result)?)
        .with_context(|| format!("writing {}", path.display()))
}

/// Applies measured bandwidth to the matching GPUs, so the solver fills the
/// GPU that is really fastest first.
pub fn apply_bandwidth(hw: &mut HardwareProfile, measured: &[(String, u32)]) {
    for gpu in &mut hw.gpus {
        if let Some((_, gbps)) = measured
            .iter()
            .find(|(dev, _)| Some(dev.as_str()) == gpu.backend_device.as_deref())
        {
            gpu.bandwidth_gbps = Some(*gbps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::Os;

    /// Output shape of llama-bench (b12977) `-o json`, trimmed to the fields
    /// we read plus a few we ignore.
    fn sample() -> &'static str {
        r#"[
  {"build_commit": "abc", "build_number": 12977, "n_threads": 8, "flash_attn": 1, "type_k": "f16", "type_v": "f16",
   "n_gpu_layers": 99, "devices": "auto", "n_prompt": 512, "n_gen": 0, "model_size": 1545303328,
   "avg_ts": 3000.0, "stddev_ts": 12.0, "samples_ts": [2990.0, 3010.0]},
  {"n_threads": 8, "flash_attn": 1, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99, "devices": "auto",
   "n_prompt": 0, "n_gen": 128, "model_size": 1545303328, "avg_ts": 100.0, "stddev_ts": 0.5},
  {"n_threads": 8, "flash_attn": 0, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99, "devices": "auto",
   "n_prompt": 512, "n_gen": 0, "model_size": 1545303328, "avg_ts": 3300.0, "stddev_ts": 10.0},
  {"n_threads": 8, "flash_attn": 0, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99, "devices": "auto",
   "n_prompt": 0, "n_gen": 128, "model_size": 1545303328, "avg_ts": 90.0, "stddev_ts": 0.5},
  {"n_threads": 8, "flash_attn": 1, "type_k": "q8_0", "type_v": "q8_0", "n_gpu_layers": 99, "devices": "auto",
   "n_prompt": 512, "n_gen": 0, "model_size": 1545303328, "avg_ts": 2990.0, "stddev_ts": 10.0},
  {"n_threads": 8, "flash_attn": 1, "type_k": "q8_0", "type_v": "q8_0", "n_gpu_layers": 99, "devices": "auto",
   "n_prompt": 0, "n_gen": 128, "model_size": 1545303328, "avg_ts": 99.5, "stddev_ts": 0.5}
]"#
    }

    #[test]
    fn scores_on_normalised_speeds() {
        let scored = score(&parse_runs(sample()).unwrap());
        assert_eq!(scored.len(), 3);
        // Raw 0.7·tg + 0.3·pp would rank flash attention off first
        // (1053 vs 970) on prefill alone, despite 10% slower generation.
        let fa_off = scored.iter().find(|s| !s.config.flash_attn).unwrap();
        let fa_on = scored
            .iter()
            .find(|s| s.config.flash_attn && s.config.kv_cache_type == KvCacheType::F16)
            .unwrap();
        assert!(fa_on.score > fa_off.score);
        assert!((fa_on.score - (0.7 + 0.3 * 3000.0 / 3300.0)).abs() < 1e-9);
    }

    #[test]
    fn near_ties_keep_the_f16_cache() {
        let chosen = choose(&score(&parse_runs(sample()).unwrap())).unwrap();
        // q8_0 is within 0.5% of f16 with an empty cache, which says nothing
        // about its cost deep into a conversation, so f16 stays.
        assert_eq!(chosen.config.kv_cache_type, KvCacheType::F16);
        assert!(chosen.config.flash_attn);
        assert_eq!(BaseFlags::from(chosen.config).threads, Some(8));
    }

    fn generation_run(devices: &str, gpu_layers: i32, samples: &[f64]) -> BenchRun {
        BenchRun {
            n_threads: 8,
            flash_attn: 1,
            type_k: "f16".into(),
            type_v: "f16".into(),
            n_gpu_layers: gpu_layers,
            devices: devices.into(),
            n_prompt: 0,
            n_gen: 128,
            model_size: 1_543_556_592,
            avg_ts: samples.iter().sum::<f64>() / samples.len() as f64,
            stddev_ts: 0.0,
            samples_ts: samples.to_vec(),
        }
    }

    fn with_gpus(ids: &[&str]) -> HardwareProfile {
        use crate::hardware::{CpuInfo, GIB, GpuInfo, GpuVendor, MemoryInfo};
        HardwareProfile {
            os: Os::Windows,
            arch: Arch::X86_64,
            cpu: CpuInfo {
                brand: "AMD Ryzen 9 9950X".into(),
                physical_cores: 16,
                performance_cores: 16,
                logical_cores: 32,
            },
            memory: MemoryInfo {
                total_bytes: 192 * GIB,
                available_bytes: 160 * GIB,
            },
            gpus: ids
                .iter()
                .map(|id| {
                    let mut gpu = GpuInfo::new("NVIDIA GeForce RTX", GpuVendor::Nvidia, 24 * GIB);
                    gpu.backend_device = Some((*id).to_owned());
                    gpu
                })
                .collect(),
            backend: Backend::Cuda,
            notes: Vec::new(),
        }
    }

    #[test]
    fn results_measured_under_emulation_are_not_reused() {
        let chosen = choose(&score(&parse_runs(sample()).unwrap())).unwrap();
        let mut hw = with_gpus(&[]);
        hw.arch = Arch::current();
        let result = BenchResult::new(
            "b1".into(),
            &hw,
            Vec::new(),
            chosen,
            MeasuredBandwidth::default(),
        );
        assert!(measured_natively(&result, &hw));
        // The same machine seen natively after an emulated run (or the
        // other way round): llama.cpp was another build, so measure again.
        let mut other = hw.clone();
        other.arch = match hw.arch {
            Arch::Aarch64 => Arch::X86_64,
            _ => Arch::Aarch64,
        };
        assert!(!measured_natively(&result, &other));
        // Results saved before the field existed ran llama.cpp built for
        // the tuner's own architecture: valid unless the tuner is emulated.
        let old = BenchResult {
            arch: None,
            ..result
        };
        assert!(measured_natively(&old, &hw));
        assert!(!measured_natively(&old, &other));
    }

    #[test]
    fn bandwidth_comes_from_the_settled_speed() {
        // The probe on an M2 Max (b12977): five fast repetitions (about
        // 5 s), then 82–100 tok/s for as long as we measured. The mean
        // (104 tok/s) would claim 161 GB/s.
        let m2_max = [
            127.8, 129.7, 129.2, 125.5, 123.7, 108.8, 97.8, 90.1, 96.5, 94.7, 92.8, 82.8, 99.5,
            98.0, 87.7, 83.5,
        ];
        let runs = [
            generation_run("auto", 99, &m2_max),
            generation_run("auto", 0, &[43.0, 44.9, 45.8, 42.7, 41.6, 42.3, 44.5, 42.9]),
        ];
        let measured = measured_bandwidth(&with_gpus(&["MTL0"]), &runs);
        // The run took 20.1 s; repetitions starting after 10 s have a
        // median of 92.8 tok/s.
        assert_eq!(measured.gpus, vec![("MTL0".to_owned(), 143)]);
        // 23.6 s on the CPU; the second half's median is 42.9 tok/s.
        assert_eq!(measured.cpu, Some(66));
    }

    #[test]
    fn short_runs_fall_back_to_the_mean() {
        let run = generation_run("auto", 99, &[100.0, 90.0, 80.0]);
        assert_eq!(run.settled_ts(), 90.0);
    }

    #[test]
    fn measures_bandwidth_per_device() {
        let runs = [
            generation_run("CUDA0", 99, &[520.0; 10]),
            generation_run("CUDA1", 99, &[230.0; 10]),
        ];
        let measured = measured_bandwidth(&with_gpus(&["CUDA0", "CUDA1"]), &runs);
        assert_eq!(
            measured.gpus,
            vec![("CUDA0".to_owned(), 803), ("CUDA1".to_owned(), 355)]
        );
        assert_eq!(measured.cpu, None, "no CPU run, no CPU figure");
    }

    #[test]
    fn bandwidth_tests_last_about_twenty_seconds_on_any_hardware() {
        // An M2 Max GPU (125 tok/s), a desktop RTX card (500), a laptop CPU (25).
        assert_eq!(repetitions_for(125.0), 20);
        assert_eq!(repetitions_for(500.0), 79);
        assert_eq!(repetitions_for(25.0), MIN_REPETITIONS);
        assert_eq!(repetitions_for(1e9), MAX_REPETITIONS);
        assert_eq!(repetitions_for(f64::NAN), MIN_REPETITIONS);
    }

    #[test]
    fn bandwidth_tests_cover_each_gpu_and_the_cpu() {
        let chosen = Config {
            threads: 16,
            flash_attn: true,
            kv_cache_type: KvCacheType::Q8_0,
        };
        let hw = with_gpus(&["CUDA0", "CUDA1"]);
        assert_eq!(processors(&hw), vec![Processor::Gpu, Processor::Cpu]);
        let probe = Path::new("p.gguf");
        let gpu = bandwidth_args(&hw, probe, &chosen, Processor::Gpu, 79).join(" ");
        assert!(
            gpu.contains("-r 79 -p 0 -n 128 -t 16 -fa on -ctk q8_0 -ctv q8_0 --delay 10"),
            "{gpu}"
        );
        assert!(gpu.ends_with("-ngl 99 -dev CUDA0,CUDA1"), "{gpu}");
        let cpu = bandwidth_args(&hw, probe, &chosen, Processor::Cpu, 8).join(" ");
        assert!(cpu.ends_with("--delay 10 -ngl 0"), "{cpu}");
        let timing = cpu_timing_args(probe, &chosen).join(" ");
        assert!(timing.contains("-r 1 -p 0 -n 32") && timing.ends_with("-ngl 0"));

        let one = bandwidth_args(&with_gpus(&["MTL0"]), probe, &chosen, Processor::Gpu, 20);
        assert!(one.join(" ").ends_with("--delay 10 -ngl 99"));
    }

    #[test]
    fn timing_runs_do_not_count_as_measurements() {
        let mut timing = generation_run("auto", 0, &[50.0]);
        timing.n_gen = TIMING_TOKENS;
        let measured = measured_bandwidth(&with_gpus(&["MTL0"]), &[timing]);
        assert_eq!(measured.cpu, None);
    }

    #[test]
    fn sweep_follows_the_requirements() {
        use crate::hardware::{CpuInfo, GIB, MemoryInfo};
        let hw = HardwareProfile {
            os: Os::Windows,
            arch: Arch::Aarch64,
            cpu: CpuInfo {
                brand: "Snapdragon X Elite".into(),
                physical_cores: 12,
                performance_cores: 12,
                logical_cores: 12,
            },
            memory: MemoryInfo {
                total_bytes: 32 * GIB,
                available_bytes: 20 * GIB,
            },
            gpus: Vec::new(),
            backend: Backend::Cpu,
            notes: Vec::new(),
        };
        let runs = sweep_args(&hw, Path::new("probe.gguf"), 3);
        assert_eq!(runs.len(), 2);
        let joined = runs[0].join(" ");
        assert!(joined.contains("-t 12,10"), "{joined}");
        assert!(joined.contains("-ngl 0"));
        assert!(
            joined.contains("--delay 10"),
            "pauses so tests do not inherit a slowdown"
        );
        assert!(joined.contains("-fa on,off -ctk f16 -ctv f16"));
        assert!(runs[1].join(" ").contains("-fa on -ctk q8_0 -ctv q8_0"));
        let chosen = Config {
            threads: 10,
            flash_attn: true,
            kv_cache_type: KvCacheType::F16,
        };
        assert_eq!(
            processors(&hw),
            vec![Processor::Cpu],
            "no GPU test without GPU offload"
        );
        let cpu = bandwidth_args(&hw, Path::new("probe.gguf"), &chosen, Processor::Cpu, 8);
        assert!(cpu.join(" ").ends_with("-ngl 0"));
    }
}
