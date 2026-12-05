//! Micro-benchmark sweep: runs `llama-bench -o json` on a small probe model
//! to pick the thread count, flash attention and KV cache type, and (with
//! several GPUs) to measure each GPU's real speed.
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

use crate::hardware::{Arch, Backend, HardwareProfile, Os};
use crate::hf;
use crate::solver::{BaseFlags, KvCacheType};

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
}

pub fn parse_runs(json: &str) -> Result<Vec<BenchRun>> {
    serde_json::from_str(json).context("parsing llama-bench JSON output")
}

/// `-ngl` for the sweep: everything on the GPU, or nothing.
fn sweep_gpu_layers(hw: &HardwareProfile) -> &'static str {
    // AGENTS.md: no GPU offload on Windows ARM64.
    if hw.backend == Backend::Cpu || (hw.os == Os::Windows && hw.arch == Arch::Aarch64) {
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

/// One generation test per GPU (`-dev A,B` runs each device on its own),
/// or `None` with fewer than two GPUs.
pub fn device_args(hw: &HardwareProfile, probe: &Path, repetitions: u32) -> Option<Vec<String>> {
    let ids: Vec<&str> = hw
        .gpus
        .iter()
        .filter_map(|g| g.backend_device.as_deref())
        .collect();
    if ids.len() < 2 || sweep_gpu_layers(hw) == "0" {
        return None;
    }
    let p = hw.cpu.performance_cores.max(1).to_string();
    let args = [
        "-m",
        &probe.to_string_lossy(),
        "-o",
        "json",
        "-r",
        &repetitions.to_string(),
        "-p",
        "0",
        "-n",
        &GEN_TOKENS.to_string(),
        "-t",
        &p,
        "-ngl",
        "99",
        "-fa",
        "on",
        "-dev",
        &ids.join(","),
        "--delay",
        &COOL_OFF_SECONDS.to_string(),
    ];
    Some(args.iter().map(|s| s.to_string()).collect())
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
    /// 0.7 × tg/best tg + 0.3 × pp/best pp; 1.0 means best at both.
    pub score: f64,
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
            score: 0.7 * tg_ts / best_tg + 0.3 * pp_ts / best_pp,
        })
        .collect();
    scored.sort_by(|a, b| b.score.total_cmp(&a.score));
    scored
}

/// The configuration to use. Among those within [`TIE`] of the best, prefer
/// ones that save memory or CPU at no measurable cost: flash attention on
/// (smaller compute buffers), then a q8_0 cache (half the size of f16, with
/// negligible quality loss), then fewer threads (more left for the OS).
pub fn choose(scored: &[Scored]) -> Option<Scored> {
    let best = scored.first()?.score;
    scored
        .iter()
        .filter(|s| s.score >= best * (1.0 - TIE))
        .max_by_key(|s| {
            (
                s.config.flash_attn,
                s.config.kv_cache_type == KvCacheType::Q8_0,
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
        }
    }
}

/// Measured memory bandwidth per device in GB/s: generating a token reads
/// every weight once, so speed × model size is the bandwidth achieved.
pub fn device_bandwidth(runs: &[BenchRun]) -> Vec<(String, u32)> {
    runs.iter()
        .filter(|r| {
            r.n_gen > 0 && r.n_prompt == 0 && r.devices != "auto" && !r.devices.contains('/')
        })
        .map(|r| {
            (
                r.devices.clone(),
                (r.avg_ts * r.model_size as f64 / 1e9).round() as u32,
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Results cache
// ---------------------------------------------------------------------------

/// A finished sweep, saved so later runs can skip it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchResult {
    pub build: String,
    pub hardware_key: String,
    pub scored: Vec<Scored>,
    pub chosen: Scored,
    /// `(llama.cpp device, GB/s)`.
    pub device_bandwidth: Vec<(String, u32)>,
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
    serde_json::from_slice(&bytes).ok()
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
    fn near_ties_prefer_the_smaller_cache() {
        let chosen = choose(&score(&parse_runs(sample()).unwrap())).unwrap();
        // q8_0 is within 0.5% of f16, so its half-size cache wins.
        assert_eq!(chosen.config.kv_cache_type, KvCacheType::Q8_0);
        assert!(chosen.config.flash_attn);
        assert_eq!(BaseFlags::from(chosen.config).threads, Some(8));
    }

    #[test]
    fn measures_bandwidth_per_device() {
        let runs = parse_runs(
            r#"[{"n_threads": 16, "flash_attn": 1, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99,
                 "devices": "CUDA0", "n_prompt": 0, "n_gen": 128, "model_size": 1545303328, "avg_ts": 520.0},
                {"n_threads": 16, "flash_attn": 1, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 99,
                 "devices": "CUDA1", "n_prompt": 0, "n_gen": 128, "model_size": 1545303328, "avg_ts": 230.0}]"#,
        )
        .unwrap();
        assert_eq!(
            device_bandwidth(&runs),
            vec![("CUDA0".to_owned(), 804), ("CUDA1".to_owned(), 355)]
        );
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
        assert_eq!(device_args(&hw, Path::new("probe.gguf"), 3), None);
    }
}
