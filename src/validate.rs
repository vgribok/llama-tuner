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
use std::io::{BufRead, BufReader};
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

#[derive(Debug, Clone, PartialEq)]
pub struct LiveResult {
    pub load_seconds: f64,
    pub prompt_tokens: u64,
    pub prompt_per_second: f64,
    pub generated_tokens: u64,
    pub generated_per_second: f64,
    /// MTP drafts proposed and accepted, if speculative decoding ran.
    pub draft: Option<(u64, u64)>,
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

/// Why a request failed: one line, then the end of the server's log.
/// Progress output shows only the first line, so it carries the server's
/// own message and the log's error line that names memory, if there is
/// one. For example, when macOS cannot supply the memory a plan needs,
/// Metal fails mid-request with `Insufficient Memory`, and the server
/// answers only "Compute error.".
fn request_failure(status: u16, body: &str, tail: &str) -> String {
    let message = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().map(str::to_owned))
        .unwrap_or_else(|| body.trim().to_owned());
    // llama.cpp's log lines read `<time> <level> <text>`; `E` is an error.
    let cause = tail.lines().find_map(|line| {
        let mut parts = line.splitn(3, ' ');
        let (_time, level, text) = (parts.next()?, parts.next()?, parts.next()?);
        let lower = text.to_ascii_lowercase();
        (level == "E" && (lower.contains("memory") || lower.contains("alloc"))).then(|| text.trim())
    });
    let mut first = format!("test generation failed: HTTP {status}");
    if !message.is_empty() {
        first.push_str(&format!(": {message}"));
    }
    if let Some(cause) = cause {
        first.push_str(&format!(" ({cause})"));
    }
    format!("{first}\n{tail}")
}

fn log_tail(path: &Path, lines: usize) -> String {
    let Ok(file) = File::open(path) else {
        return String::new();
    };
    let all: Vec<String> = BufReader::new(file).lines().map_while(Result::ok).collect();
    all[all.len().saturating_sub(lines)..].join("\n")
}

/// What a server's log says about why the model did not load.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LoadFailure {
    /// llama.cpp's name of a device that ran out of memory (`CUDA1`,
    /// `Vulkan0`, `MTL0`, ...) and the bytes it could not allocate.
    pub out_of_memory: Option<(String, u64)>,
    /// The MTP draft context could not be created.
    pub draft_context: bool,
}

/// Reads a server log for the causes [`LoadFailure`] names. ggml's graph
/// allocator reports any backend's failure as `failed to allocate <device>
/// buffer of size <bytes>` (ggml-alloc.c); CUDA also reports `allocating
/// <MiB> MiB on device <n>: cudaMalloc failed`, which covers allocations
/// outside the graph allocator, such as the cache.
pub fn diagnose(log: &str) -> LoadFailure {
    let mut failure = LoadFailure::default();
    let mut from_cuda = None;
    for line in log.lines() {
        if line.contains("failed to create MTP context") {
            failure.draft_context = true;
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
    failure
}

/// The server exited before the model finished loading.
#[derive(Debug, thiserror::Error)]
#[error("llama-server exited ({status}) while loading the model:\n{tail}")]
pub struct LoadError {
    pub status: String,
    /// The end of the server's log.
    pub tail: String,
    pub failure: LoadFailure,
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
                let text = std::fs::read_to_string(log).unwrap_or_default();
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
            .send()
            .context("sending a test prompt")?;
        if !response.status().is_success() {
            let status = response.status().as_u16();
            let body = response.text().unwrap_or_default();
            bail!(
                "{}",
                request_failure(status, &body, &log_tail(&self.log, 15))
            );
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
pub fn live_check(spec: &LaunchSpec, log: &Path, load_timeout: Duration) -> Result<LiveResult> {
    let server = TestServer::start(spec, log, load_timeout)?;
    let t = server.complete(&short_prompt(), 128)?;
    let load_seconds = server.load_seconds;
    server.stop();
    Ok(LiveResult {
        load_seconds,
        prompt_tokens: t.prompt_tokens,
        prompt_per_second: t.prompt_per_second,
        generated_tokens: t.generated_tokens,
        generated_per_second: t.generated_per_second,
        draft: t.draft,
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

    #[test]
    fn flags_devices_over_budget() {
        let plan_memory = MemoryEstimate {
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
        };
        let plan = LaunchPlan {
            memory: plan_memory,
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
        assert_eq!(
            diagnose("srv  server_run_i: model loaded"),
            LoadFailure::default()
        );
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
        let text = request_failure(500, body, tail);
        let first = text.lines().next().unwrap();
        assert!(first.contains("HTTP 500: Compute error."), "{first}");
        assert!(first.contains("Insufficient Memory"), "{first}");
        assert!(!first.contains("removing memory module"), "{first}");
        assert!(text.ends_with(tail));
        // No JSON and no matching log line: the status and the body alone.
        let first = request_failure(503, "Loading model", "0.1 I srv ready");
        assert_eq!(
            first.lines().next(),
            Some("test generation failed: HTTP 503: Loading model")
        );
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
}
