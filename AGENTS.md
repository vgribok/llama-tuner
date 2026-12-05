# AGENTS.md — Guidance for AI Coding Agents (Claude Code / Opus 5.5)

## Project Identity & Developer Context
* **Project:** `llama-tuner` — a cross-platform Rust CLI for auto-configuring and launching `llama.cpp`.
* **Developer Background:** Experienced systems engineer (10 years of C++ in the 1990s) learning modern Rust. Write idiomatic, clean, well-structured Rust, and explain non-obvious Rust idioms (ownership, lifetimes, `Result`/`?` error propagation, traits, async/blocking boundaries) concisely in code comments where helpful without over-explaining basic programming concepts.

## Hard Architectural Constraints (DO NOT VIOLATE)
1. **Official Prebuilt Binaries ONLY:** Never generate code that clones `llama.cpp`, runs `cmake`, or invokes a C/C++ compiler. Always fetch official release archives from `https://github.com`.
2. **Zero External Runtime Dependencies:** The compiled Rust binary must run standalone on clean macOS (Apple Silicon), Windows x64, and Windows ARM64 systems without requiring Python, PowerShell, or Node.js at runtime.
3. **Cross-Platform Compilation Safety:** Platform-specific APIs (e.g., Windows WMI/DXGI or macOS `sysctl`) must be cleanly isolated behind `#[cfg(target_os = "windows")]` and `#[cfg(target_os = "macos")]` modules so `cargo check` passes cleanly on all targets.

## Recommended Crate Stack
Keep dependencies lean, well-maintained, and fast to compile:
* **CLI & Interactive Menu:** `clap` (derive) + `inquire` (or `dialoguer`) for interactive prompts.
* **HTTP & Downloads:** `reqwest` (blocking client with `rustls-tls` to avoid OpenSSL cross-compile headaches on Windows ARM64) + `indicatif` for download progress bars.
* **Archives:** `zip` crate for extracting official `.zip` release bundles.
* **Serialization:** `serde` + `serde_json` (for GitHub API, `llama-bench -o json`, and config persistence).
* **System Info:** `sysinfo` for cross-platform CPU core counts and total/available RAM, supplemented by targeted OS probes (`nvidia-smi`, `Win32_VideoController` / `powershell` or `wmi` crate on Windows, `sysctl` / `system_profiler` on macOS).
* **Error Handling:** `anyhow` for application-level errors with rich context (`with_context(...)`), `thiserror` for structured domain errors (e.g., `MemoryFitError`, `UnsupportedHardwareError`).

## Module Structure
Organize the codebase cleanly into focused modules:
```text
src/
├── main.rs              # CLI entry point, TUI orchestration, final script output
├── hardware/
│   ├── mod.rs           # Unified HardwareProfile struct (OS, Arch, RAM, GPUs, Backend)
│   ├── macos.rs         # Apple Silicon Metal, P-core vs E-core count, unified memory
│   ├── windows.rs       # NVIDIA (nvidia-smi), AMD/Intel (Vulkan/WMI), ARM64 detection
│   └── reconcile.rs     # Parses `llama-bench --list-devices` to align GPU indices
├── github.rs            # Fetches latest llama.cpp release, selects asset, extracts zip
├── bench.rs             # Downloads Granite probe GGUF, runs `llama-bench -o json`, scores runs
├── gguf.rs              # Parses GGUF metadata (local file or HTTP range header) for tensor sizes
├── solver.rs            # Computes quant selection, --tensor-split, -ot CPU offload rules, KV size
└── emitter.rs           # Writes start-llama-server.ps1 / .sh and prints IDE config
```

## Key Domain Rules for the Solver (`src/solver.rs`)
* **Display-Attached GPU VRAM Reserve:** On Windows, GPUs driving monitors (especially 4K HDR) lose significant VRAM to DWM/desktop apps. Subtract user-configured reserve (default 4–8 GB on primary display GPU) *before* computing `--tensor-split` ratios.
* **Bandwidth-Aware Tensor Splitting:** On heterogeneous multi-GPU setups (e.g., RTX 3090 Ti 24 GB @ 1,008 GB/s + RTX 5060 Ti 16 GB @ 448 GB/s), weight `--tensor-split` by usable VRAM capped by driver reserve (e.g., `0.75,0.25` when 24 GB and 8 GB are usable).
* **Hybrid / MoE Offload Rules (`-ot`):**
  * If a model contains `per_layer_token_embd` (e.g., Qwen4 Engram) and total model size exceeds usable VRAM, emit `-ot "per_layer_token_embd=CPU"` first (virtually zero tok/s penalty).
  * If active weights + KV cache still exceed usable VRAM but fit in system RAM, progressively offload top MoE expert layers via `-ot "blk\.(<range>)\.ffn_.*_exps\.=CPU"` while keeping attention layers and KV cache in VRAM.
* **KV Cache Sizing:** Read `block_count` and `attention.head_count_kv` from GGUF metadata (accounting for hybrid linear-attention layers where KV heads are 0 on recurrent layers, such as Qwen4's 3:1 Gated DeltaNet + QSA ratio) rather than assuming dense transformer KV formulas.
* **Windows ARM64 Safeguards:** Never enable GPU offload (`-ngl 0`) on Windows ARM64; always set `-t` to `physical_cores - 2` (leaving headroom for OS + NVMe paging) and add `--load-mode mmap --lazy-mode on` when model size > 70% of physical RAM.

## Development & Verification Workflow
1. Always run `cargo clippy --all-targets` and `cargo test` after making changes.
2. Include unit tests in `src/solver.rs` covering three canonical hardware profiles:
   * **Profile A:** macOS M2 Max (96 GB Unified RAM, 38-core Metal GPU)
   * **Profile B:** Windows x64 Dual-GPU (RTX 3090 Ti 24 GB + RTX 5060 Ti 16 GB with 8 GB reserve, 192 GB DDR5)
   * **Profile C:** Windows ARM64 Laptop (Snapdragon X Elite, 12 cores, 32 GB RAM)
3. Ensure `llama-server` commands generated by `emitter.rs` default to `--cors-origins localhost` and `--port 9931`.
