//! Writes the `llama-server` launcher and prints IDE connection settings.
//!
//! [`server_args`] is the single source of the command line: the launcher
//! scripts and the live check in `validate.rs` both use it, so what was
//! validated is what the script runs.
//!
//! The server only listens on this machine: `--host 127.0.0.1` is explicit
//! (llama.cpp's default is the same, but defaults change), `--cors-origins
//! localhost` refuses requests from other web pages (llama.cpp's default is
//! `*`), and `--tools`, which would let the model run commands, is never
//! emitted. No key is written anywhere: llama-server reads `LLAMA_API_KEY`
//! from the environment if the user wants one.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::solver::{LaunchPlan, SERVER_SLOTS};

pub const HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 9931;

/// What the server is tuned for (Requirements §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Workload {
    /// Tool-calling templates, the model's recommended coding samplers, and
    /// MTP speculative decoding when the model has it.
    #[default]
    CodingAgents,
    /// No thinking phase, a little more varied sampling.
    FastChat,
    /// Loads the vision projector.
    Vision,
}

/// Everything needed to build the command line.
#[derive(Debug, Clone)]
pub struct LaunchSpec<'a> {
    pub server: PathBuf,
    /// The model's first shard; llama.cpp finds the others.
    pub model: PathBuf,
    /// Name clients use in the `model` field.
    pub alias: String,
    pub plan: &'a LaunchPlan,
    pub workload: Workload,
    pub port: u16,
    /// Vision projector, used with [`Workload::Vision`].
    pub mmproj: Option<PathBuf>,
    /// Keep the projector on the CPU because VRAM is fully used.
    pub mmproj_on_cpu: bool,
    /// Stand-alone MTP draft head, for a model file without its own.
    pub mtp_sidecar: Option<PathBuf>,
}

fn s(text: impl Into<String>) -> String {
    text.into()
}

/// Model placement and performance flags, as pinned by the solver.
pub fn placement_args(plan: &LaunchPlan, model: &Path) -> Vec<String> {
    let mut args = vec![
        s("-m"),
        model.to_string_lossy().into_owned(),
        s("-c"),
        plan.context_tokens.to_string(),
        s("-ngl"),
        plan.gpu_layers.to_string(),
    ];
    if let Some(split) = &plan.tensor_split {
        args.push(s("-ts"));
        args.push(
            split
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    for rule in &plan.tensor_overrides {
        args.push(s("-ot"));
        args.push(rule.clone());
    }
    args.extend([
        s("-t"),
        plan.threads.to_string(),
        s("-fa"),
        s(if plan.flash_attn { "on" } else { "off" }),
        s("-ctk"),
        s(plan.kv_cache_type.as_flag()),
        s("-ctv"),
        s(plan.kv_cache_type.as_flag()),
    ]);
    if plan.mmap_lazy_load {
        args.extend([s("--load-mode"), s("mmap"), s("--lazy-mode"), s("on")]);
    }
    args
}

/// The full `llama-server` argument list (without the program itself).
pub fn server_args(spec: &LaunchSpec) -> Vec<String> {
    let mut args = placement_args(spec.plan, &spec.model);
    // Placement is pinned above, so the automatic fitter would only log
    // that it has nothing to do.
    args.extend([s("--fit"), s("off")]);
    args.extend([
        s("-np"),
        SERVER_SLOTS.to_string(),
        s("-a"),
        spec.alias.clone(),
        s("--host"),
        s(HOST),
        s("--port"),
        spec.port.to_string(),
        s("--cors-origins"),
        s("localhost"),
    ]);
    match spec.workload {
        Workload::CodingAgents => {
            args.extend(
                [
                    "--jinja",
                    "--temp",
                    "0.6",
                    "--top-p",
                    "0.95",
                    "--top-k",
                    "20",
                    "--repeat-penalty",
                    "1.0",
                ]
                .map(s),
            );
            if spec.plan.mtp {
                if let Some(sidecar) = &spec.mtp_sidecar {
                    args.extend([s("-md"), sidecar.to_string_lossy().into_owned()]);
                }
                args.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"].map(s));
            }
        }
        Workload::FastChat => {
            args.extend(["--jinja", "--reasoning-budget", "0", "--temp", "0.7"].map(s))
        }
        Workload::Vision => {
            args.push(s("--jinja"));
            if let Some(mmproj) = &spec.mmproj {
                args.extend([s("--mmproj"), mmproj.to_string_lossy().into_owned()]);
                args.extend([s("--image-min-tokens"), s("1024")]);
                if spec.mmproj_on_cpu {
                    args.push(s("--no-mmproj-offload"));
                }
            }
        }
    }
    args
}

// ---------------------------------------------------------------------------
// Scripts
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shell {
    /// `start-llama-server.sh` for macOS.
    Posix,
    /// `start-llama-server.ps1` for Windows.
    PowerShell,
}

impl Shell {
    pub fn for_this_os() -> Self {
        if cfg!(windows) {
            Self::PowerShell
        } else {
            Self::Posix
        }
    }

    pub fn file_name(self) -> &'static str {
        match self {
            Self::Posix => "start-llama-server.sh",
            Self::PowerShell => "start-llama-server.ps1",
        }
    }

    /// Quotes one argument so the shell passes it through unchanged.
    fn quote(self, arg: &str) -> String {
        let plain = !arg.is_empty()
            && arg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"-_./=:,+".contains(&b));
        match self {
            // Inside '…' nothing is special except ' itself, written '\''.
            Self::Posix if plain => arg.to_owned(),
            Self::Posix => format!("'{}'", arg.replace('\'', r"'\''")),
            // In PowerShell, a bare word can still be parsed as an operator,
            // so always quote; inside '…' a ' is written ''.
            Self::PowerShell => format!("'{}'", arg.replace('\'', "''")),
        }
    }
}

/// Groups `-flag value` pairs onto one line for readability.
fn lines(args: &[String]) -> Vec<Vec<&str>> {
    let mut out: Vec<Vec<&str>> = Vec::new();
    for arg in args {
        let starts_flag = arg.starts_with('-') && arg.parse::<f64>().is_err();
        match out.last_mut() {
            Some(line) if !starts_flag && line.len() == 1 => line.push(arg),
            _ => out.push(vec![arg]),
        }
    }
    out
}

pub fn render(spec: &LaunchSpec, shell: Shell) -> String {
    let args = server_args(spec);
    let plan = spec.plan;
    let mut header = vec![
        format!(
            "Generated by llama-tuner {} for {}.",
            env!("CARGO_PKG_VERSION"),
            spec.alias
        ),
        format!(
            "{} quant, {:.2} bits per weight, {} backend, {} tokens of context.",
            plan.quant, plan.bits_per_weight, plan.backend, plan.context_tokens
        ),
        format!(
            "Serves http://{HOST}:{}/v1 to this machine only.",
            spec.port
        ),
        "To require an API key, set LLAMA_API_KEY in the environment before starting;".to_owned(),
        "llama-server reads it from there, so no key is stored in this file.".to_owned(),
        "Extra arguments are passed through to llama-server.".to_owned(),
    ];
    header.extend(plan.notes.iter().map(|n| format!("Note: {n}")));

    let mut out = String::new();
    let body: Vec<String> = lines(&args)
        .iter()
        .map(|line| {
            line.iter()
                .map(|a| shell.quote(a))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    match shell {
        Shell::Posix => {
            out.push_str("#!/bin/sh\n");
            for h in &header {
                out.push_str(&format!("# {h}\n"));
            }
            out.push_str(&format!(
                "exec {} \\\n",
                shell.quote(&spec.server.to_string_lossy())
            ));
            for line in &body {
                out.push_str(&format!("  {line} \\\n"));
            }
            out.push_str("  \"$@\"\n");
        }
        Shell::PowerShell => {
            for h in &header {
                out.push_str(&format!("# {h}\r\n"));
            }
            out.push_str(&format!(
                "& {} `\r\n",
                shell.quote(&spec.server.to_string_lossy())
            ));
            for line in &body {
                out.push_str(&format!("  {line} `\r\n"));
            }
            out.push_str("  @args\r\nexit $LASTEXITCODE\r\n");
        }
    }
    out
}

/// The whole command on one line, quoted for `shell`, for display.
pub fn command_line(spec: &LaunchSpec, shell: Shell) -> String {
    let program = shell.quote(&spec.server.to_string_lossy());
    let program = match shell {
        Shell::Posix => program,
        Shell::PowerShell => format!("& {program}"),
    };
    std::iter::once(program)
        .chain(server_args(spec).iter().map(|a| shell.quote(a)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Writes the launcher for this OS into `dir` and returns its path.
pub fn write_launcher(dir: &Path, spec: &LaunchSpec) -> Result<PathBuf> {
    let shell = Shell::for_this_os();
    let path = dir.join(shell.file_name());
    fs::create_dir_all(dir)?;
    fs::write(&path, render(spec, shell)).with_context(|| format!("writing {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755))?;
    }
    Ok(path)
}

/// Connection settings for editors and agents.
pub fn ide_snippet(spec: &LaunchSpec) -> String {
    let base = format!("http://{HOST}:{}", spec.port);
    let alias = &spec.alias;
    format!(
        "\
OpenAI-compatible endpoint: {base}/v1   model: {alias}
API key: any text, unless you set LLAMA_API_KEY for the server (then use that value).

  Cline / Roo Code   API Provider \"OpenAI Compatible\", Base URL {base}/v1, Model ID {alias}
  Continue           in config.yaml:
                       models:
                         - name: {alias}
                           provider: openai
                           model: {alias}
                           apiBase: {base}/v1
  Claude Code        ANTHROPIC_BASE_URL={base} ANTHROPIC_MODEL={alias} claude
                     (llama-server serves the Anthropic Messages API at /v1/messages)
"
    )
}

/// A sample plan shared by the emitter and validator tests.
#[cfg(test)]
pub(crate) mod tests_support {
    use crate::hardware::Backend;
    use crate::solver::{KvCacheType, LaunchPlan, MemoryEstimate, QualityTier};

    pub fn plan() -> LaunchPlan {
        LaunchPlan {
            quant: "UD-Q4_K_M".into(),
            bits_per_weight: 5.21,
            tier: QualityTier::Balanced,
            backend: Backend::Cuda,
            predicted_tps: Some(41.0),
            context_tokens: 65_536,
            gpu_layers: 42,
            tensor_split: Some(vec![23, 19]),
            tensor_overrides: vec![
                r"blk\.(2[7-9]|3[0-9])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU".into(),
                "per_layer_token_embd=CPU".into(),
            ],
            fit_target_mib: vec![1024, 5632],
            threads: 16,
            flash_attn: true,
            kv_cache_type: KvCacheType::Q8_0,
            mmap_lazy_load: true,
            mtp: true,
            memory: MemoryEstimate::default(),
            notes: vec!["The 5060 Ti keeps 8 GiB free for the display.".into()],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::plan;
    use super::*;

    fn spec(plan: &LaunchPlan) -> LaunchSpec<'_> {
        LaunchSpec {
            server: PathBuf::from("/Users/me/.llama-tuner/bin/b12977/llama-server"),
            model: PathBuf::from("/Users/me/models/Qwen4 35B/Qwen4-UD-Q4_K_M-00001-of-00002.gguf"),
            alias: "Qwen4-35B-A3B-UD-Q4_K_M".into(),
            plan,
            workload: Workload::CodingAgents,
            port: DEFAULT_PORT,
            mmproj: None,
            mmproj_on_cpu: false,
            mtp_sidecar: None,
        }
    }

    fn value_of<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        let i = args.iter().position(|a| a == flag)?;
        args.get(i + 1).map(String::as_str)
    }

    #[test]
    fn binds_to_loopback_with_safe_defaults() {
        let plan = plan();
        let args = server_args(&spec(&plan));
        assert_eq!(value_of(&args, "--host"), Some("127.0.0.1"));
        assert_eq!(value_of(&args, "--port"), Some("9931"));
        assert_eq!(value_of(&args, "--cors-origins"), Some("localhost"));
        assert_eq!(value_of(&args, "--fit"), Some("off"));
        assert!(
            !args
                .iter()
                .any(|a| a == "--tools" || a == "--api-key" || a.contains("0.0.0.0"))
        );
    }

    #[test]
    fn pins_the_solver_placement() {
        let plan = plan();
        let args = server_args(&spec(&plan));
        assert_eq!(value_of(&args, "-c"), Some("65536"));
        assert_eq!(value_of(&args, "-ngl"), Some("42"));
        assert_eq!(value_of(&args, "-ts"), Some("23,19"));
        assert_eq!(args.iter().filter(|a| *a == "-ot").count(), 2);
        assert_eq!(value_of(&args, "-ctv"), Some("q8_0"));
        assert_eq!(value_of(&args, "--lazy-mode"), Some("on"));
        assert_eq!(value_of(&args, "--spec-type"), Some("draft-mtp"));
        assert_eq!(value_of(&args, "-np"), Some("4"));
    }

    #[test]
    fn workloads_set_their_flags() {
        let plan = LaunchPlan {
            mtp: false,
            ..plan()
        };
        let mut spec = spec(&plan);
        assert!(
            !server_args(&spec).iter().any(|a| a == "--spec-type"),
            "MTP off"
        );

        spec.workload = Workload::FastChat;
        assert_eq!(
            value_of(&server_args(&spec), "--reasoning-budget"),
            Some("0")
        );

        spec.workload = Workload::Vision;
        spec.mmproj = Some(PathBuf::from("/m/mmproj-F16.gguf"));
        spec.mmproj_on_cpu = true;
        let args = server_args(&spec);
        assert_eq!(value_of(&args, "--mmproj"), Some("/m/mmproj-F16.gguf"));
        assert_eq!(value_of(&args, "--image-min-tokens"), Some("1024"));
        assert!(args.iter().any(|a| a == "--no-mmproj-offload"));
    }

    #[test]
    fn quotes_for_each_shell() {
        assert_eq!(Shell::Posix.quote("-ngl"), "-ngl");
        assert_eq!(
            Shell::Posix.quote(r"blk\.(1[0-9])=CPU"),
            r"'blk\.(1[0-9])=CPU'"
        );
        assert_eq!(Shell::Posix.quote("it's"), r"'it'\''s'");
        assert_eq!(Shell::PowerShell.quote("it's"), "'it''s'");
        assert_eq!(
            Shell::PowerShell.quote(r"C:\Program Files\x.exe"),
            r"'C:\Program Files\x.exe'"
        );
    }

    #[test]
    fn renders_runnable_scripts() {
        let plan = plan();
        let sh = render(&spec(&plan), Shell::Posix);
        assert!(sh.starts_with("#!/bin/sh\n"));
        assert!(sh.contains("exec /Users/me/.llama-tuner/bin/b12977/llama-server \\\n"));
        assert!(sh.contains(
            "  -m '/Users/me/models/Qwen4 35B/Qwen4-UD-Q4_K_M-00001-of-00002.gguf' \\\n"
        ));
        assert!(
            sh.contains(
                r"  -ot 'blk\.(2[7-9]|3[0-9])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU' \"
            )
        );
        assert!(sh.contains("  --host 127.0.0.1 \\\n"));
        assert!(sh.trim_end().ends_with("\"$@\""));
        assert!(sh.contains("# Note: The 5060 Ti keeps 8 GiB free"));

        let ps = render(&spec(&plan), Shell::PowerShell);
        assert!(ps.contains("& '/Users/me/.llama-tuner/bin/b12977/llama-server' `\r\n"));
        assert!(ps.contains("  '--host' '127.0.0.1' `\r\n"));
        assert!(ps.contains("  @args\r\nexit $LASTEXITCODE\r\n"));
    }

    /// The script must parse: `sh -n` checks syntax without running it.
    #[cfg(unix)]
    #[test]
    fn posix_script_passes_sh_syntax_check() {
        let plan = plan();
        let dir = std::env::temp_dir().join(format!("llama-tuner-emit-{}", std::process::id()));
        let path = write_launcher(&dir, &spec(&plan)).unwrap();
        let status = std::process::Command::new("sh")
            .arg("-n")
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        fs::remove_dir_all(&dir).unwrap();
    }
}
