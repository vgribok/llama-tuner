# AGENTS.md — Guidance for AI Coding Agents (Claude Code / Opus 5.5)

## Project Identity & Developer Context
* **Project:** `llama-tuner` — a cross-platform Rust CLI for auto-configuring and launching `llama.cpp`.
* **Developer Background:** Experienced systems engineer (10 years of C++ in the 1990s) learning modern Rust. Write idiomatic, clean, well-structured Rust, and explain non-obvious Rust idioms (ownership, lifetimes, `Result`/`?` error propagation, traits, async/blocking boundaries) concisely in code comments where helpful without over-explaining basic programming concepts.
* **Source of truth for llama.cpp behaviour:** the llama.cpp source of the release being targeted (`common/arg.cpp` for flags, `src/llama-model.cpp` for layer placement, `ggml/src/gguf.cpp` for the file format). Check flags and defaults there before relying on them; they change between releases.

## Hard Architectural Constraints (DO NOT VIOLATE)
1. **Official Prebuilt Binaries ONLY:** Never generate code that clones `llama.cpp`, runs `cmake`, or invokes a C/C++ compiler. Always fetch official release archives from `https://github.com/ggml-org/llama.cpp/releases`.
   * Release scheme (since v1.x): the stable release is tagged `vX.Y.Z` and carries only `nightly-tag.txt`, which names the build tag (`bNNNNN`) holding its binaries. Build tags are marked pre-release. Default to the stable release's build; allow pinning a build tag.
   * Verify every downloaded asset against the SHA-256 `digest` GitHub publishes for it before extracting. Refuse archive entries that would land outside the target directory.
   * Windows CUDA builds need the matching `cudart-llama-bin-win-cuda-<ver>-x64.zip` extracted alongside. Choose CUDA 13.x only if the driver is R580+ and every NVIDIA GPU has compute capability ≥ 7.5; otherwise CUDA 12.4.
2. **Zero External Runtime Dependencies:** The compiled Rust binary must run standalone on clean macOS (Apple Silicon), Windows x64, and Windows ARM64 systems without requiring Python, PowerShell, or Node.js at runtime.
3. **Cross-Platform Compilation Safety:** Platform-specific APIs (e.g., Windows DXGI or macOS `sysctl`) must be cleanly isolated behind `#[cfg(target_os = "windows")]` and `#[cfg(target_os = "macos")]` modules so `cargo clippy` passes cleanly on all targets, including cross-target checks from a Mac. Avoid dependencies whose build scripts compile C for Windows targets.
4. **Local-Only Server:** Generated launchers bind `llama-server` to `--host 127.0.0.1` explicitly and use `--cors-origins localhost` (llama.cpp's own default is `*`). Never emit `--tools` (it lets the model run shell commands and edit files). Never write an API key or token into a generated file; if the user wants auth, llama.cpp reads `LLAMA_API_KEY` from the environment.

## Recommended Crate Stack
Keep dependencies lean, well-maintained, and fast to compile:
* **CLI & Interactive Menu:** `clap` (derive) + `inquire` for interactive prompts.
* **HTTP & Downloads:** `reqwest` blocking client + `indicatif` progress bars + `sha2` for digest checks. TLS is chosen per OS: `native-tls` (SChannel, built into Windows: no OpenSSL and no C toolchain at build time) on Windows; `rustls` with the OS certificate store on macOS. Do not use `rustls` on Windows: its `aws-lc-rs` provider needs clang-cl to build for Windows ARM64.
* **Archives:** `zip` (deflate only) for Windows `.zip` bundles; `tar` + `flate2` for macOS `.tar.gz` bundles, which contain symlinks.
* **Serialization:** `serde` + `serde_json` (for GitHub and Hugging Face APIs, `llama-bench -o json`, and config persistence).
* **System Info:** `sysinfo` for cross-platform CPU core counts and total/available RAM, supplemented by targeted OS probes (`nvidia-smi` and DXGI on Windows, `sysctl` / `system_profiler` on macOS). Prefer DXGI to WMI: `Win32_VideoController.AdapterRAM` is 32-bit and caps at 4 GiB.
* **Error Handling:** `anyhow` for application-level errors with rich context (`with_context(...)`), `thiserror` for structured domain errors (e.g., `SolverError`, `GgufError`).
* **GGUF:** a hand-written parser in `src/gguf/reader.rs`, by design. It streams from any `Read` (local file or HTTP range requests), bounds every allocation by limits rather than by counts in the file, and rejects duplicate keys and tensor names as llama.cpp does. Existing crates were evaluated: none combines streaming over HTTP with those protections, and the most reputable one (`candle-core`) pulls in a full ML framework. GGUF v2 and v3 only; llama.cpp itself rejects v1.

## Module Structure
Organize the codebase cleanly into focused modules:
```text
src/
├── main.rs              # CLI entry point, interactive flow, final output
├── lib.rs               # Library root; all logic lives here so it is unit-testable
├── paths.rs             # ~/.llama-tuner layout and the Hugging Face cache location
├── download.rs          # Shared HTTP client, verified downloads with progress, HTTP range reader
├── hardware/
│   ├── mod.rs           # Unified HardwareProfile struct (OS, Arch, RAM, GPUs, Backend)
│   ├── macos.rs         # Apple Silicon Metal, P-core vs E-core count, unified memory
│   ├── windows.rs       # DXGI adapters and VRAM budget, nvidia-smi
│   └── reconcile.rs     # Parses `llama-bench --list-devices` to align GPU indices
├── github.rs            # Picks the llama.cpp release and asset, verifies, extracts safely
├── hf.rs                # Hugging Face Hub: repo file listing (sizes, SHA-256), cache, downloads
├── gguf/
│   ├── mod.rs           # Block layout, cache geometry and weight breakdown from GGUF metadata
│   └── reader.rs        # GGUF binary format; split (sharded) models
├── bench.rs             # Downloads the Granite probe GGUF, runs `llama-bench -o json`, scores runs
├── solver.rs            # Quant selection, per-GPU placement, -ngl / -ts / -ot, cache sizes
├── validate.rs          # 128-token live check on 127.0.0.1; `llama-fit-params` cross-check
└── emitter.rs           # Writes start-llama-server.ps1 / .sh and prints IDE config
```

## Key Domain Rules for the Solver (`src/solver.rs`)
* **Placement is pinned:** the launcher sets `-c`, `-ngl`, `-ts` and `-ot` explicitly, so runs are repeatable and the script is readable, and passes `--fit off`: llama.cpp's fitter only adjusts unset arguments and aborts once `-ngl` is set, so leaving it on only costs a dry run and logs a misleading warning. `validate.rs` checks the pinned plan against llama.cpp's own per-device estimate (`llama-fit-params --fit-print on` with the same flags); if a device is over budget, or the live check fails to load, it adopts the placement `llama-fit-params` finds with the solver's per-GPU `--fit-target` margins.
* **How llama.cpp places layers:** input-layer tensors (`token_embd`, `per_layer_token_embd`) always stay on the CPU. With `-ngl N`, the output layer plus the last `N − 1` layers go to GPUs, and MTP ("NextN") draft blocks count as layers, so "everything" is `block_count + mtp_blocks + 1`. GPUs take contiguous runs of layers in device order; the output layer sits on the last GPU used.
* **Per-GPU budgets from measured use:** a GPU driving monitors keeps free the larger of the headroom allowance (Aggressive 1 GiB, Balanced 4 GiB, Light 50%, or the user's override) and its current use plus room to grow (1–2 GiB). Other GPUs keep current use + 1 GiB. Unified memory (Apple Silicon) is one pool, counted once, capped by Metal's working-set limit. System RAM keeps the headroom preset free, capped at a share of total RAM and never below 4 GiB.
* **Tensor split as layer counts, fastest GPU first:** check each GPU against its own budget and fill the fastest one first; with layer split each token passes through every GPU in turn, so bytes on the faster card cost less time. Write `--tensor-split` as layer counts (e.g. `-ts 23,19`), which llama.cpp honours exactly, never as pooled-VRAM ratios.
* **Offload order:** move the routed MoE experts of more and more blocks to RAM before moving any whole block, so attention and caches stay in VRAM. Use llama.cpp's own expert pattern, `blk\.(<range>)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU`; `ffn_.*_exps` misses `chexps` tensors. Dense models move whole bottom blocks via `-ngl`.
* **Per-layer embeddings (Qwen4 Engram / PLE):** already on the CPU by llama.cpp's rule, so `-ot "per_layer_token_embd=CPU"` changes nothing; emit it only as documentation when the model exceeds usable VRAM. Tables over 4 GiB (or any size with `--lazy-mode on`) are read from disk on demand and cost almost no RAM.
* **Cache sizing:** read the block layout from GGUF metadata (`attention.recurrent_layers`, `full_attention_interval`, `sliding_window_pattern`, per-layer `head_count_kv`), never a dense-transformer formula. Many files omit the pattern because llama.cpp hard-codes it per architecture in `src/models/<arch>.cpp` (Gemma 3: 5 sliding : 1 full; gpt-oss: alternating; Qwen3-Next/Qwen3.5/Qwen4: every 4th block full attention). `gguf/mod.rs` mirrors those defaults; an unknown architecture falls back to full attention everywhere, which overestimates and is safe. Re-check the table when moving to a new llama.cpp release. Full attention: KV per token (MLA: one compressed row; plus any sparse-attention indexer key). Sliding window: one window per server slot plus a micro-batch. Recurrent (Gated DeltaNet, Mamba): fixed f32 state per slot. The MTP draft context has its own cache.
* **Quant tiers by bits per weight** in the repeating blocks, not by name (Unsloth dynamic quants run 0.5–0.8 bits heavier than their names: `UD-Q4_K_XL` is 5.5, `UD-Q3_K_XL` 4.3): Max Quality ≥ 5.25 (Q5–Q8), Balanced ≥ 4.0 (Q4 / IQ4), Max Speed below. Best BPW wins within a tier (capped at Q8_0's 8.5); Max Speed prefers a quant that fits entirely in VRAM. Fall back only to lighter tiers.
* **mmap / lazy loading:** add `--load-mode mmap --lazy-mode on` when the weights resident in system RAM (counting the PLE table) exceed 70% of physical RAM, on any platform.
* **Windows ARM64 Safeguards:** Never enable GPU offload (`-ngl 0`) on Windows ARM64; always set `-t` to `physical_cores - 2` (leaving headroom for OS + NVMe paging).
* **Benchmark scoring (`bench.rs`):** score `0.7 × tg + 0.3 × pp` on speeds divided by the best of the sweep; raw prefill speeds are 10–30× generation speeds and would decide alone. Within 2% of the best, prefer flash attention on, then a q8_0 KV cache, then fewer threads. Pass `--delay 10`: back-to-back tests on an M2 Max ran ~25% slower than the first, so without a pause the sweep ranks positions, not settings. With two or more GPUs, `-dev A,B` measures each one; speed × model size is its achieved bandwidth, which replaces the table value for fill order.
* **Device order (`reconcile.rs`):** `llama-bench --list-devices` is authoritative. Skip entries with 0 MiB (e.g. `BLAS: Accelerate` on macOS): accelerators hold no layers and do not count in `-ts`.

## Development & Verification Workflow
1. After every change run `cargo fmt`, `cargo clippy --all-targets` (natively and with `--target x86_64-pc-windows-msvc` and `--target aarch64-pc-windows-msvc`), and `cargo test`.
2. Include unit tests in `src/solver.rs` covering three canonical hardware profiles:
   * **Profile A:** macOS M2 Max (96 GB Unified RAM, 38-core Metal GPU)
   * **Profile B:** Windows x64 Dual-GPU (RTX 3090 Ti 24 GB + RTX 5060 Ti 16 GB with 8 GB reserve, 192 GB DDR5)
   * **Profile C:** Windows ARM64 Laptop (Snapdragon X Elite, 12 cores, 32 GB RAM)
3. Anchor model fixtures to real files. Ignored tests check them when `LLAMA_TUNER_TEST_GGUF` / `LLAMA_TUNER_TEST_QWEN4` point at a local GGUF; run them with `cargo test -- --ignored`.
4. Ensure `llama-server` commands generated by `emitter.rs` default to `--host 127.0.0.1`, `--cors-origins localhost` and `--port 9931`.
