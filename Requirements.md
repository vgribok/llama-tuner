# Requirements: `llama-tuner` (Cross-Platform `llama.cpp` Auto-Configurer & Launcher)

This file says what the tool must do. `AGENTS.md` says how and why, with the measurements and sources behind each rule; the sections it names are cited here as "AGENTS.md, *name*".

## 1. Overview & Goal
`llama-tuner` is a standalone Rust CLI for **macOS (Apple Silicon)**, **Windows x64** and **Windows ARM64**. It:

1. detects the machine's hardware;
2. installs the matching **official prebuilt `llama.cpp` build**;
3. measures the machine with `llama-bench` and a small probe model;
4. chooses the quantization of a user-selected GGUF model that fits and runs well here, and places it in GPU memory and RAM;
5. measures the remaining settings with the real model on `llama-server`;
6. writes a launcher script for a local, OpenAI-compatible `llama-server`.

It must reach good settings for any GGUF llama.cpp can run, from the file's own metadata and this machine's measurements. No model is treated specially (AGENTS.md, *No model is special*).

## 2. Scope & Non-Goals
* **In Scope:**
  * Official prebuilt releases of `ggml-org/llama.cpp` from GitHub, verified against the SHA-256 digests GitHub publishes.
  * Hardware discovery for macOS Apple Silicon (Metal), Windows x64 (NVIDIA CUDA, AMD/Intel Vulkan, CPU) and Windows ARM64 (CPU only).
  * An interactive terminal menu for the choices in §4. Every choice is also a flag, and `--yes` accepts the defaults.
  * A benchmark sweep via `llama-bench -o json`, and sustained memory-bandwidth tests.
  * GGUF header inspection, from a local file or over HTTP range requests without downloading the model, to compute fit, layer placement (`-ngl`, `-ts`, `-ot`), cache size and predicted speed.
  * Trials of settings with the real model on `llama-server`.
  * Launcher scripts (`.sh` / `.ps1`) and connection settings for coding assistants.
  * Commands that run one step alone: `detect`, `inspect`, `bootstrap`, `bench`, `plan`. With no command, `tune` runs.
* **Out of Scope (Strict):**
  * **No building `llama.cpp` from source** (`git clone`, `cmake` and C/C++ compilers are never invoked). If the model's architecture is newer than the installed build, say so and suggest `--build newest`.
  * No inference engine of its own: the tool wraps `llama-bench`, `llama-fit-params` and `llama-server`.
  * No runtime dependencies on the target machine: no Python, PowerShell, Node.js or Visual C++ Redistributable. Windows builds link the C runtime statically.
  * No network exposure: every server the tool starts or writes a launcher for listens on 127.0.0.1 only (§6).

## 3. Target Platforms & Official Binary Mapping
The tool takes the latest stable llama.cpp release (`vX.Y.Z`), reads its `nightly-tag.txt` for the build tag (`bNNNNN`) that holds the binaries, and installs that build into `~/.llama-tuner/bin/<build>/`. `--build <tag>` pins a build; `--build newest` takes the newest one.

1. **macOS (`aarch64-apple-darwin`):**
   * Asset: `llama-<build>-bin-macos-arm64.tar.gz` (Metal). The archive contains symlinks.
   * Detection: `sysctl` (`hw.memsize`, `hw.perflevel0.physicalcpu`, `machdep.cpu.brand_string`, and `iogpu.wired_limit_mb` for Metal's working-set limit) and `system_profiler SPDisplaysDataType -json`.
2. **Windows x64 (`x86_64-pc-windows-msvc`):**
   * **NVIDIA GPU present:** `llama-<build>-bin-win-cuda-<ver>-x64.zip`, with `cudart-llama-bin-win-cuda-<ver>-x64.zip` extracted alongside. Use CUDA 13.x only if the driver is R580+ and every NVIDIA GPU has compute capability ≥ 7.5; otherwise use CUDA 12.x (12.4 in current releases). If no CUDA build suits the driver, use Vulkan.
   * **AMD or Intel GPU, no NVIDIA:** `llama-<build>-bin-win-vulkan-x64.zip`.
   * **No usable GPU:** `llama-<build>-bin-win-cpu-x64.zip`.
   * Detection:
     * CPU cores and RAM: `sysinfo`.
     * Every display adapter: DXGI, for vendor, dedicated VRAM, the OS's current VRAM budget, and whether a monitor is attached. Not WMI: `Win32_VideoController.AdapterRAM` is 32-bit and caps at 4 GiB.
     * NVIDIA GPUs: `nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap --format=csv,noheader,nounits`, retried without the last two fields on drivers that reject them.
3. **Windows ARM64 (`aarch64-pc-windows-msvc`):**
   * Asset: `llama-<build>-bin-win-cpu-arm64.zip`, whatever GPU is present.
   * Never offload to the GPU (`-ngl 0`); always use `physical_cores − 2` threads.
   * The architecture is the machine's, not the program's. `IsWow64Process2` reports ARM64 even when the x64 build of llama-tuner runs under emulation. That build must then still install the ARM64 llama.cpp, apply these rules, and say so.

On every platform, `llama-bench --list-devices` after installation is authoritative for device order. Entries with 0 MiB (for example `BLAS: Accelerate`) hold no layers and do not count in `-ts`.

## 4. User-Facing "Knobs & Dials" (Interactive Menu and Flags)
The menu uses `inquire`. Press Enter to accept a default.

1. **Model** (positional argument):
   * The menu offers the presets in `src/presets.rs` (Qwen3.8 27B, Qwen4 35B-A3B, Gemma 4 26B-A4B, Gemma 4 12B, Qwen3.5 9B, GPT-OSS 20B and 120B, Qwen3.8 Flash-Next), models downloaded earlier, any Hugging Face repository (`org/name`), or a local `.gguf` file.
   * When the model is chosen from the menu, steps 1 and 2 (§5) run first. Each preset then shows whether it fits this machine and about how fast it would run. The menu starts on the first preset in the list that fits and reaches the chat speed floor; without one, on the fastest that fits.
   * A model that cannot be read or planned returns the user to the menu.
2. **System Memory Headroom (`--headroom`):**
   * System RAM kept free: *Aggressive* 8 GiB, *Balanced* 24 GiB (default), *Light* 32 GiB. Each is capped at 1/8, 1/4 or 1/2 of total RAM, and never below 4 GiB.
   * A GPU that drives monitors keeps free the larger of an allowance (*Aggressive* 1 GiB, *Balanced* 4 GiB, *Light* 50% of the GPU) and its current use plus 1–2 GiB of room to grow. `--display-reserve <GiB>` replaces the allowance.
   * Other GPUs keep their current use plus 1 GiB.
   * Apple Silicon's unified memory is one pool, counted once and capped by Metal's working-set limit.
3. **Quality vs. Speed Priority (`--priority`)**, by bits per weight in the repeating blocks, never by file name. Formats that store more bits than they turn into quality count at what they are worth: Q4_1 and Q5_1 at most at the 4.5 and 5.5 bits of Q4_K and Q5_K, which beat them while no larger in llama.cpp's own table (AGENTS.md, *Quant tiers*). So no plan chooses a file that a no larger file in the same repository beats. Speed and memory use the bytes stored.
   * *Auto* (default): the heaviest quant from 4.0 bits up to the Q6 class (≤ 7.0) that fits in GPU memory and is predicted to reach the workload's speed floor; then the heaviest quant less than 20% slower than that choice (AGENTS.md, *Auto*).
   * *Max Quality*: 5.25 bits and up (Q5–Q8), the best that fits.
   * *Balanced*: 4.0 to 5.25 bits (Q4, IQ4).
   * *Max Speed / Low Footprint*: under 4 bits, preferring a file that fits entirely in GPU memory.
   * `--quant <label>` uses one file instead.
4. **Target Context Window (`--context`):**
   * *Auto* (default): from the workload's floor (64K for coding, 32K for chat and vision) up to 256K or the model's trained maximum. A longer context is taken only if the plan keeps the same quant and cache type, and reads no more per token from system RAM (AGENTS.md, *Context*).
   * `32K` (32768) | `64K` (65536) | `128K` (131072) | `256K` (262144) | `512K` (524288), or a number. An explicit context is never changed.
5. **Workload Mode (`--workload`):**
   * *Coding & Agents* (`coding`, default): `--jinja`, and MTP speculative decoding (`--spec-type draft-mtp --spec-draft-n-max N`, starting at N = 2) when the chosen file carries the draft block. Speed floor 30 tok/s.
   * *Chat* (`chat`): `--jinja`. Speed floor 15 tok/s.
   * *Multimodal / Vision* (`vision`): `--jinja`. Downloads and attaches the model's `mmproj` with `--image-min-tokens 1024`. Adds `--no-mmproj-offload` unless the projector fits on the first GPU without changing the model's placement. Speed floor 15 tok/s.
   * No workload sets thinking flags (`--reasoning`, `--reasoning-budget`, `--reasoning-effort`). Whether thinking helps changes per request, and each request can set it.
   * No workload sets sampling flags (`--temp`, `--top-k`, `--top-p`, ...). llama.cpp applies the publisher's values from the GGUF (`general.sampling.*`), which differ by model, or its own defaults when the file has none. The plan says which.

## 5. Multi-Step Calibration & Solver Workflow
**Before step 1:** probe the hardware: OS, native architecture, CPU cores (performance cores where the CPU has two kinds), total and available RAM, and each GPU's memory, current use and display status. Then read the header of every quant in the repository over HTTP, a few MB each, without downloading the model. Refuse files llama.cpp cannot load (MoE files converted before April 2024) and looped models, each with the reason.

1. **Step 1 — llama.cpp:**
   * Install the build (§3) once per build. Verify each archive's SHA-256, and refuse archive entries that would land outside the target folder.
   * Run `llama-bench --list-devices` to align the OS's GPU order with llama.cpp's device indices.
2. **Step 2 — Benchmark** (once per build and machine; saved results are reused unless they were measured under emulation):
   * Probe model: IBM Granite 3.3 2B Instruct `Q4_K_M` (`ibm-granite/granite-3.3-2b-instruct-GGUF`, 1.5 GB), downloaded once.
   * Sweep with `llama-bench -o json --delay 10`:
     * Threads: `[P, max(1, P − 2)]`, where P is the performance-core count.
     * Flash attention on and off, with an f16 cache.
     * A q8_0 cache, with flash attention on.
   * Score `0.7 × tg + 0.3 × pp`, on speeds divided by the best of the sweep. Within 2% of the best, prefer flash attention on, then an f16 cache, then fewer threads.
   * Then, with the chosen flags, measure sustained memory bandwidth: about 20 s of generation on each GPU alone and on the CPU, taking the median of the second half (AGENTS.md, *Bandwidth tests*).
3. **Step 3 — Plan:**
   * Choose the quant (§4.3) and place it:
     * fill GPUs fastest first;
     * write `--tensor-split` as layer counts;
     * move the routed MoE experts of more and more blocks to RAM with `-ot "blk\.(<range>)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU"` before moving any whole block;
     * add `--load-mode mmap --lazy-mode on` when the weights in system RAM exceed 70% of physical RAM.
   * Size the cache from the block layout in the file: full attention, sliding window, recurrent state, and the MTP draft context. Choose f16 or q8_0 per quant (AGENTS.md, *Cache type is a knob*).
   * Predict generation speed as bytes read per token divided by the measured bandwidth.
   * **Too slow to tune:** take the best case, the prediction times the most tokens one MTP step can yield. If that is under half the workload's speed floor, say so before downloading. Name the fastest quant that fits, and what size of model would reach the floor here. Interactively, offer to choose another model. `--yes` continues; a run that cannot ask stops.
   * Download the chosen quant into the shared Hugging Face cache and verify its SHA-256.
4. **Step 4 — Check:**
   * Compare the plan with llama.cpp's own per-device estimate (`llama-fit-params --fit-print on`), with the MTP draft context added, because the estimate leaves it out.
   * If a device is over budget, first shorten a context the tuner chose itself. If that is not enough, adopt llama.cpp's fitter placement, with the solver's per-GPU margins.
5. **Step 5 — Measured Settings (with the real model)** (AGENTS.md, *Trials*):
   * Run `llama-server` on 127.0.0.1 with the plan. Then run it again with one setting changed at a time: cache type, micro-batch, threads (when the CPU does work), MTP draft length or off, and llama.cpp's fitter placement (when part of the model is in system RAM). Check each candidate against llama.cpp's estimate first.
   * Size each request by time: about 2.5 s of prefill and 5 s of generation, never more than four times that. Run the plan before and after every candidate. Keep a setting only if two valid comparisons find it faster.
   * If the plan's first run generates under half the speed floor, try no candidates, and say what would reach the floor.
   * Degrade before failing. If a server fails, while loading or answering, because a GPU ran out of memory, grow that GPU's margin and refit (at most twice). If the MTP draft context still does not fit, turn drafting off. If the model loads but its requests still fail, write the launcher with the planned settings and say why they were not measured. Only a model that does not load at all ends the tune.
   * On mains power, keep the machine awake for the whole tune. Discard runs the computer slept through.
   * Never vary the quant or the context here.
   * `--skip-trials` runs the plan once, to check it loads. `--skip-live-check` starts no server.
6. **Output:**
   * The measured prefill and generation speeds of the chosen settings (their fastest run).
   * The exact `llama-server` command.
   * `start-llama-server.sh` (macOS) or `start-llama-server.ps1` (Windows), written to the current folder or `--out`.
   * Connection settings for Cline, Roo Code, Continue and Claude Code at `http://127.0.0.1:9931/v1`.

## 6. Security
* The launcher and every trial server use `--host 127.0.0.1` and `--cors-origins localhost` (llama.cpp's own default is `*`). The launcher uses `--port 9931`.
* `--tools` is never emitted: it lets the model run shell commands and edit files.
* No API key or token is written to any file. `llama-server` reads `LLAMA_API_KEY` from the environment.
* Every download (llama.cpp, the probe, the model) is verified against the SHA-256 GitHub or Hugging Face publishes.
