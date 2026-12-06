# Requirements: `llama-tuner` (Cross-Platform `llama.cpp` Auto-Configurer & Launcher)

## 1. Overview & Goal
`llama-tuner` is a standalone, zero-dependency Rust CLI tool that detects local hardware across **macOS (Apple Silicon)**, **Windows x64**, and **Windows ARM64**, downloads the best **official prebuilt `llama.cpp` release**, runs automated micro-benchmarks via `llama-bench` using a small probe model, and generates an optimal, hardware-tailored `llama-server` configuration for a user-selected target GGUF model.

## 2. Scope & Non-Goals
* **In Scope:**
  * Official prebuilt binary releases from `ggml-org/llama.cpp` GitHub Releases API only.
  * Hardware discovery for macOS Apple Silicon (Metal), Windows x64 (NVIDIA CUDA, AMD/Intel Vulkan, CPU fallback), and Windows ARM64 (CPU/mmap mode).
  * Interactive terminal UI (TUI) for user preference "knobs and dials."
  * Automated parameter sweep via `llama-bench -o json`.
  * GGUF metadata inspection (local or remote HTTP range-request header parsing) to compute exact VRAM/RAM fit, `--tensor-split`, and `-ot` CPU-offload regexes.
  * Exporting ready-to-run launcher scripts (`.ps1` / `.sh`) and OpenAI-compatible endpoint summaries.
* **Out of Scope (Strict):**
  * **No building `llama.cpp` from source** (`cmake`, `git clone`, C++ compilers are never invoked). If an upstream model is newer than the latest official prebuilt release, inform the user clearly and exit gracefully.
  * No custom inference engine implementation; wraps `llama-bench` and `llama-server`.

## 3. Target Platforms & Official Binary Mapping
The tool must query `https://github.com` and select the matching official asset:

1. **macOS (`aarch64-apple-darwin`):**
   * Asset pattern: `llama-*-bin-macos-arm64.zip` (Metal enabled).
   * Detection: `sysctl` (`hw.memsize`, `hw.perflevel0.physicalcpu`, `machdep.cpu.brand_string`) and `system_profiler SPDisplaysDataType -json`.
2. **Windows x64 (`x86_64-pc-windows-msvc`):**
   * **Priority 1 — NVIDIA GPU(s) detected:** Asset pattern `llama-*-bin-win-cuda-12.*-x64.zip` (plus matching `cudart-llama-bin-win-cuda-12.*-x64.zip` if distributed separately in the release).
   * **Priority 2 — AMD Radeon or Intel Arc discrete/integrated GPU detected (no NVIDIA):** Asset pattern `llama-*-bin-win-vulkan-x64.zip`.
   * **Priority 3 — CPU-only / No Vulkan-capable GPU:** Asset pattern `llama-*-bin-win-cpu-x64.zip` (AVX2).
   * Detection:
     * System RAM: Windows GlobalMemoryStatusEx / `sysinfo`.
     * NVIDIA GPUs: `nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits`.
     * Non-NVIDIA GPUs (AMD/Intel) & Display-Attached GPUs: Windows DXGI / WMI (`Win32_VideoController`) + `llama-bench --list-devices` post-download to verify exact Vulkan/CUDA device indices and available VRAM.
3. **Windows ARM64 (`aarch64-pc-windows-msvc`):**
   * Asset pattern: `llama-*-bin-win-arm64.zip` (native Oryon/ARM64 CPU build; avoids OpenCL instability).
   * Detection: Core count and physical RAM via `sysinfo` / Win32 API.

## 4. User-Facing "Knobs & Dials" (Interactive Menu)
Present a clean interactive TUI menu (using `dialoguer` or `inquire`) exposing:
1. **Target Model Selection:**
   * Curated presets (e.g., `unsloth/Qwen4-35B-A3B-GGUF`, `Qwen3.5` / `GPT-OSS` / `Granite` presets) OR custom Hugging Face repo (`org/repo`) / local `.gguf` path.
2. **System Memory Headroom (Reserve):**
   * *Aggressive* (reserve 8 GB RAM; 1 GB display VRAM)
   * *Balanced* (reserve 24 GB RAM; 2–4 GB display VRAM — default)
   * *Light / Background* (reserve 32+ GB RAM; 50% VRAM cap on primary display GPU)
3. **Quality vs. Speed Priority:**
   * *Auto* (default): chosen from this machine's measured memory speed and the model's own figures; see AGENTS.md.
   * *Max Quality* (prefer `Q6_K` / `UD-Q6_K_XL` / `Q8_0`)
   * *Balanced* (prefer `UD-Q4_K_XL` / `Q4_K_M` / `UD-IQ4_XS`)
   * *Max Speed / Low Footprint* (prefer `UD-IQ3_XXS` / `IQ3_M`)
4. **Target Context Window:**
   * *Auto* (default): the longest context, from the workload's floor up to 256K, that fits without changing the rest of the plan; see AGENTS.md.
   * `32K` (32768) | `64K` (65536) | `128K` (131072) | `256K` (262144) | `512K` (524288)
5. **Workload Mode:**
   * *Coding & Agents* (enables `--jinja`, preserves reasoning, enables `--spec-type draft-mtp --spec-draft-n-max 2` when model supports MTP)
   * *Fast Chat* (aims for reading speed; thinking is left to the model's template and to each request, as in every workload, rather than turned off for the server)
   * Sampling (temperature, top-k, top-p, ...) is never set by the tuner: llama.cpp applies the publisher's recommended values from the GGUF (`general.sampling.*`), which differ by model. The plan states whether the file carries them.
   * *Multimodal / Vision* (downloads/attaches `mmproj`, sets `--image-min-tokens 1024`, places `mmproj` on CPU via `--no-mmproj-offload` if VRAM is constrained)

## 5. Multi-Step Calibration & Solver Workflow
1. **Step 1 — Hardware Probe & Binary Bootstrap:**
   * Detect OS, architecture, CPU P-cores, total/free RAM, and GPUs (CUDA, Vulkan, or Metal).
   * Download & extract the official prebuilt `llama.cpp` release to `~/.llama-tuner/bin/<release-tag>/`.
   * Run `<llama-bench> --list-devices` to reconcile OS GPU ordering with `llama.cpp`'s internal device indices.
2. **Step 2 — Micro-Benchmark Sweep (`llama-bench`):**
   * Download a small, fast probe GGUF (e.g., IBM Granite 3.3 2B Instruct `Q4_K_M`, ~1.5 GB) if not already cached.
   * Run `llama-bench -m probe.gguf -o json` across candidate hardware settings:
     * Thread counts: `[P_cores, max(1, P_cores - 2)]`
     * Flash Attention: `[-fa 1, -fa 0]`
     * KV Cache types: `[f16, q8_0]`
     * Multi-GPU tensor splits (if ≥ 2 GPUs): proportional to *available* (post-reserve) VRAM weighted by memory bandwidth tier.
   * Score candidates (`0.7 * tg_tps + 0.3 * pp_tps`) to lock in the hardware-optimal base flags.
3. **Step 3 — Target Model Memory Solver:**
   * Inspect target GGUF metadata (architecture, layer count, KV head count, `per_layer_token_embd` / MoE expert tensor sizes, MTP support).
   * Select the highest-quality quantization matching the user's Priority Profile that fits within `(Usable_VRAM + Usable_RAM)`.
   * Automatically generate:
     * `--tensor-split` ratios accounting for Windows display VRAM usage on primary GPUs.
     * `-ot` tensor offload rules (e.g., `per_layer_token_embd=CPU` for Engram models, or `blk\.(N..M)\.ffn_.*_exps\.=CPU` to spill top MoE expert layers into system DDR5 when VRAM is full).
     * `--load-mode mmap --lazy-mode on` when model + Engram exceeds physical RAM headroom (e.g., 32 GB ARM64 laptops).
4. **Step 4 — Measured Settings (with the real model):**
   * Once the chosen quant is downloaded, run `llama-server` on 127.0.0.1 with the planned settings and with one setting changed at a time (cache type, micro-batch, threads, MTP draft length, llama.cpp's own placement), on a workload-shaped request; keep what measures faster by more than the run-to-run noise. The quant itself stays predicted: measuring it would mean downloading every file. See AGENTS.md, Trials.
5. **Step 5 — Verification & Output:**
   * Run the chosen settings live (the measured run above, or a brief 128-token check when trials are skipped, or a dry-run option) and print:
     * Estimated prefill (`pp`) and generation (`tg`) tokens/sec.
     * Exact `llama-server` CLI command.
     * Generated `start-llama-server.ps1` (Windows) and `start-llama-server.sh` (macOS/bash) scripts.
     * Client connection snippet (`http://127.0.0`) for VS Code extensions (Cline, Roo Code, Continue, Claude Code).
