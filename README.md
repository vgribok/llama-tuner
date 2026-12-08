# llama-tuner

llama-tuner sets up [llama.cpp](https://github.com/ggml-org/llama.cpp) for the machine it runs on and the model you choose. It finds your CPU, RAM and GPUs, and installs the official llama.cpp build for them. It measures how fast this machine really is, then picks the quantization of the model that gives the best quality while still fitting and running at a usable speed. It places the model in GPU memory and RAM, checks the plan with llama.cpp itself, and writes a launcher script for a local, OpenAI-compatible `llama-server`.

You don't need to know what Q4_K_M, `-ngl` or `--tensor-split` mean. Every decision is printed with the reason for it, and every choice can be overridden.

> **Status: Beta.** The full pipeline runs end to end on macOS with Apple Silicon. The Windows x64 build runs end to end on a desktop with two NVIDIA GPUs; AMD and Intel GPUs are untested. The Windows ARM64 build runs end to end on a Snapdragon X Elite laptop, on the CPU only. Prebuilt binaries come with each GitHub release; until the first one, build from source. Commands, options and output may still change.

## What you need

- **To build from source:** a current stable Rust toolchain from [rustup.rs](https://rustup.rs) (developed with Rust 1.100).
- **To run:**
  - macOS on Apple Silicon, Windows 10/11 on x64, or Windows 11 on ARM64.
  - Nothing else needs installing: no Python, PowerShell modules, Node.js or C compiler. llama-tuner downloads llama.cpp's official release itself.
  - An internet connection for GitHub and Hugging Face.
  - Disk space for the model: from a few GB for small models to tens of GB for large ones.

## Download

Each release on the GitHub Releases page has one archive per platform. Each archive holds one folder of the same name, with the program, this README and the license.

| File | For |
|---|---|
| `llama-tuner-<version>-macos-arm64.tar.gz` | macOS on Apple Silicon |
| `llama-tuner-<version>-windows-x64.zip` | Windows 10 or 11 on x64 |
| `llama-tuner-<version>-windows-arm64.zip` | Windows 11 on ARM64 |

`SHA256SUMS` in the same release lists each archive's SHA-256. On macOS, check a download with `shasum -a 256 -c SHA256SUMS --ignore-missing`. On Windows, compare the output of `Get-FileHash <file>` with the list.

The binaries are not signed yet, so the operating system treats them as coming from an unknown developer:

- **macOS** refuses to open a program downloaded with a browser until you clear its quarantine mark: `xattr -d com.apple.quarantine llama-tuner`.
- **Windows** may warn about an unrecognized app; choose "More info", then "Run anyway". `Unblock-File .\llama-tuner.exe` clears the downloaded-file mark. With Smart App Control turned on, Windows may block an unsigned program outright.

## Build

```sh
git clone <this repository> llama-tuner
cd llama-tuner
cargo build --release
```

The program is `target/release/llama-tuner` (`llama-tuner.exe` on Windows). Copy it anywhere on your `PATH` if you like; it is a single file.

## Quick start

Go to the folder where you want the launcher script, then run:

```sh
llama-tuner
```

`llama-tuner` on its own is the same as `llama-tuner tune`. With no arguments it asks:

- which model: a list of popular models, each marked with whether it fits this machine and about how fast it would run; models you downloaded earlier; any Hugging Face repository (`org/name`); or a local `.gguf` file;
- quality versus speed (only when there is more than one quantization to choose from);
- what the server is for (Vision is offered only when the repository has an image projector);
- how much context (by default, as much as fits without slowing the model);
- how much memory to leave for other apps.

Press Enter to accept a default. It also asks before each download. To skip the questions entirely, name the model and pass `--yes`:

```sh
llama-tuner unsloth/Llama-3.1-8B-Instruct-GGUF --yes
```

The repository contains no launcher script. Each run of llama-tuner generates one for your machine, with the paths to your llama.cpp build and model. At the end of the run it writes `start-llama-server.sh` (macOS) or `start-llama-server.ps1` (Windows) into the folder you ran it from, or into the folder given with `--out`, and prints the path on a line starting `Wrote`. From that folder, start the server with:

```sh
./start-llama-server.sh          # macOS
.\start-llama-server.ps1         # Windows
```

If PowerShell refuses to run scripts, start it with `powershell -ExecutionPolicy Bypass -File .\start-llama-server.ps1`; the end of the run prints this line with the full path.

The comments at the top of the script record the plan: the quantization, the context, and every note the run printed about its choices, including what step 5 measured. Run `llama-tuner` again whenever you change model, context or hardware; it rewrites the script.

## What happens, and how long it takes

| Step | What it does | Time |
|---|---|---|
| Hardware | Reads CPU cores, RAM and each GPU's memory, including what your desktop already uses. | instant |
| Model headers | Reads the header of every quantization in the repository over HTTP, a few MB each, so it can compare them all without downloading any. 16- and 32-bit files are left out when the repository has a Q8_0, which is as good at half the size or less. | seconds |
| 1. llama.cpp | Downloads the official release for your hardware into `~/.llama-tuner/bin/<build>/` and checks its SHA-256. If GitHub can't be reached, it uses the newest build already installed. | once per llama.cpp build |
| 2. Benchmark | Downloads a 1.5 GB probe model (IBM Granite 3.3 2B) and tries thread counts, flash attention and cache types. It then measures how fast each GPU and the CPU read memory over sustained generation, which decides generation speed. | about 4 minutes, once per llama.cpp build and machine |
| 3. Plan | Chooses the quantization and where each layer goes, and predicts the generation speed. If even the best case is under half the speed the workload aims for (15 tok/s for chat, 30 for coding), it says so before anything is downloaded, says what size of model would reach it, and offers to choose another model. With `--yes` it carries on; a run that can't ask stops there. | instant |
| Download | Asks first, then downloads the chosen quantization (and, for Vision, the image projector) into the shared Hugging Face cache and checks its SHA-256. It stops if the disk doesn't have the file's size plus 2 GiB free. | depends on size and connection |
| 4. Check | Asks llama.cpp for its own memory estimate of the plan, without loading the model. | seconds |
| 5. Measure | Starts `llama-server` on 127.0.0.1 with the real model several times, each with one setting changed: cache format, prompt batch size, CPU threads (when part of the model runs on the CPU), how many tokens MTP drafts, and llama.cpp's own placement (when part of the model is in system RAM). Each run reads a code prompt sized for about 2.5 seconds and generates for about 5 (a few thousand and a few hundred tokens on a fast machine). The planned settings run again between every two candidates. Settings that measure faster than the plan are kept. If the planned settings run under half the workload's speed, no other settings are tried, because none of them changes speed that much. | 5 to 15 minutes; about 2 on a machine too slow to tune |
| Launcher | Writes `start-llama-server.sh` or `.ps1` and prints settings for coding assistants. | instant |

When you choose the model from the menu, steps 1 and 2 come first. The menu can then show which models fit this machine and about how fast each would run, and it starts on one that runs well here.

The plan picks the quantization, because measuring that would mean downloading every file. Everything that can be tried on the downloaded file is measured instead.

- **Noise and drift:** a machine's speed drifts as it runs, often downward as power or heat limits set in, and other work (a build, indexing, another model) slows it for a while. So each run answers three requests and keeps the best prefill and the best generation of the three, because other work only ever slows a request down. The planned settings run before and after every candidate, and a comparison counts only if those two runs agree.
- **Keeping a setting:** a setting is kept only if it beats the planned runs either side of it in two comparisons that count, each time by 6% plus however far those two runs differ. It is dropped as soon as one comparison finds it no faster. Each setting gets at most three comparisons, in rounds through all of them, so a retry comes minutes after the first try. Settings that each won are then tried together, and kept together only if that beats the best of them alone. If a setting still can't be judged, or beat the plan only once, the output says so, and running `tune` again on an idle machine will measure it.
- **Sleep:** on mains power, `tune` keeps the computer from going to sleep while it works (the display may still turn off). On battery it sleeps as usual. Left idle, the development Mac dropped into a low-power state at a tenth of its speed and once slept through a run. A run the computer slept through anyway, for example because a laptop lid was closed, is discarded.
- **Memory:** every setting is checked against llama.cpp's memory estimate before it runs.
- **Fallbacks:** if llama.cpp's estimate shows the plan won't fit, llama-tuner first shortens a context it chose itself, then switches to the placement llama.cpp's own fitter finds. The estimate includes the separate context that MTP drafting needs, which llama.cpp's estimating tool leaves out.
- **Recovery:** if the server still runs out of GPU memory, while loading or while answering, llama-tuner reads from its log how much the GPU was short, asks the fitter to leave that much more free there, and tries again (at most twice). If the drafting context still doesn't fit, it turns drafting off rather than stop. If the model loads but its test requests still fail, for example because other apps took the memory the plan counted on, the launcher is written with the planned settings anyway, and the output says why they couldn't be measured. Only a model that doesn't load at all ends the run.
- **Windows on ARM:** use the `windows-arm64` download. On a Snapdragon X Elite laptop, the native build generated about 9 tokens a second with Gemma 4 12B, about twice as fast as the x64 build on the same laptop. The x64 one also runs there, under Windows' emulation; it notices and still installs the native ARM64 llama.cpp. Under emulation, the x64 llama.cpp read a 12B model's prompts barely faster than it generated (6 against 4.4 tokens a second), where prefill normally runs several times faster than generation. On Windows ARM64 the model always runs on the CPU, never the GPU, with two cores left free for Windows and disk paging.
- **Skipping:** `--skip-trials` keeps the planned settings and runs the server once, to check that it loads. `--skip-live-check` doesn't start the server at all.

## Example

This is a real run on a MacBook Pro with an M2 Max (96 GB), on mains power, with the benchmark already done and the model already downloaded. Paths are shortened. The planned settings stayed: no setting tried was faster by more than the noise. It was made with a build from before the program began printing its version first, so a current build starts with one more line, such as `llama-tuner 0.1.0 (local build)`.

```text
$ llama-tuner unsloth/Qwen4-35B-A3B-GGUF --yes --out /tmp/lt-run8
Platform : macos / aarch64
CPU      : Apple M2 Max (12 physical cores, 8 performance, 12 logical)
RAM      : 96.0 GiB total, 71.0 GiB available
Backend  : Metal
GPU 0    : Apple M2 Max [Apple], 72.0 GiB GPU-addressable (unified), 38 cores, ~400 GB/s, drives a display
Reading the headers of 22 quant(s) of unsloth/Qwen4-35B-A3B-GGUF (no model download yet)…

Step 1: llama.cpp
llama.cpp b12977 (Metal build)

Step 2: benchmark
Using saved benchmark results: -t 6 -fa on -ctk f16 -ctv f16: prefill 1695 tok/s, generation 131.2 tok/s, score 1.000
Memory speed during sustained generation: MTL0 111 GB/s, CPU 85 GB/s

Step 3: plan

Plan: UD-Q6_K_XL (6.69 bits per weight, Max Quality tier, 48.6 GiB file)
  Speed        about 32 tok/s predicted for sustained generation early in a conversation (before MTP drafting)
  Context      262144 tokens; cache 6.4 GiB (6.4 GiB on GPUs)
  Apple M2 Max 42 layers, 35.7 GiB of 72.0 GiB usable
  System RAM   0.5 GiB of 72.0 GiB usable; per-layer embeddings read from disk
  Note: Auto chose UD-Q6_K_XL (6.69 bits per weight, about 32 tok/s predicted): the heaviest quant up to the Q6 class that fits in GPU memory and reaches 30 tok/s. Q8_0 (8.52 bits per weight, about 30 tok/s predicted) also fits, but it is above the Q6 class, where quality gains are small; use `--quant Q8_0` to choose it.
  Note: The 20.3 GiB per-layer embedding table stays on disk and is read on demand, so it uses almost no RAM.
  Note: The context is 262144 tokens, the most worth reserving for coding agents. `--context` sets another size.
  Note: Sampling: the publisher's recommended settings from the file (temp 1, top-k 20, top-p 0.95), which llama.cpp applies unless your client sends its own.

Step 4: check
  llama.cpp estimate MTL0   35.9 GiB (weights 27641 MiB, cache 6652 MiB, compute 937 MiB, MTP draft context about 1513 MiB)
  llama.cpp estimate Host   20.9 GiB (weights 21267 MiB, cache 0 MiB, compute 175 MiB)
  The plan fits llama.cpp's estimate.

Step 5: measure settings with the real model
  Each run starts llama-server on 127.0.0.1, reads a code prompt and generates text; this takes a few minutes.
  planned settings                   prefill    606 tok/s   generation   58.2 tok/s   drafts accepted 75%
  q8_0 cache                         prefill    605 tok/s   generation   56.5 tok/s   drafts accepted 75%   -1% (needs over +7%)
  planned settings, again            prefill    588 tok/s   generation   56.5 tok/s   drafts accepted 75%
  micro-batch 1024                   prefill    655 tok/s   generation   55.1 tok/s   drafts accepted 75%   +2% (needs over +8%)
  planned settings, again            prefill    610 tok/s   generation   54.5 tok/s   drafts accepted 75%
  micro-batch 2048                   prefill    639 tok/s   generation   55.7 tok/s   drafts accepted 75%   -2% (needs over +11%)
  planned settings, again            prefill    660 tok/s   generation   60.9 tok/s   drafts accepted 75%
  MTP drafts 1 token                 prefill    629 tok/s   generation   57.9 tok/s   drafts accepted 97%   -3% (needs over +8%)
  planned settings, again            prefill    640 tok/s   generation   58.9 tok/s   drafts accepted 75%
  MTP drafts 3 tokens                prefill    672 tok/s   generation   51.3 tok/s   drafts accepted 55%   -8% (needs over +6%)
  planned settings, again            prefill    634 tok/s   generation   59.2 tok/s   drafts accepted 75%
  no MTP drafting                    prefill    734 tok/s   generation   45.2 tok/s   -11% (needs over +6%)
  planned settings, again            prefill    620 tok/s   generation   59.1 tok/s   drafts accepted 75%
  Measured with this model here: prefill 660 tok/s and generation 60.9 tok/s with MTP drafting, with a 2139-token prompt, in the fastest of its runs (the one least slowed by other work). The plan's 31.6 tok/s is for sustained generation before drafting; each run here lasts seconds, and many machines are faster at first, before power or heat limits apply.
  No setting tried was clearly faster than the planned settings, so they stay. A setting is kept only if it beats the planned runs either side of it twice, each time by more than 6% plus their own difference.
  The planned settings generated 54.5 to 60.9 tok/s over 7 runs in 9 minutes (first 58.2, last 59.1).
Live run: loaded in 3 s; prefill 660 tok/s (2139 tokens), generation 60.9 tok/s (314 tokens)
  MTP drafts accepted: 187 of 251

Wrote /tmp/lt-run8/start-llama-server.sh

Command:
  ~/.llama-tuner/bin/b12977/llama-server -m ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/85a5…/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf -c 262144 -ngl 42 -t 6 -fa on -ctk f16 -ctv f16 --fit off -np 4 --kv-unified -a Qwen4-35B-A3B-UD-Q6_K_XL --host 127.0.0.1 --port 9931 --cors-origins localhost --jinja --spec-type draft-mtp --spec-draft-n-max 2

OpenAI-compatible endpoint: http://127.0.0.1:9931/v1   model: Qwen4-35B-A3B-UD-Q6_K_XL
API key: any text, unless you set LLAMA_API_KEY for the server (then use that value).

  Cline / Roo Code   API Provider "OpenAI Compatible", Base URL http://127.0.0.1:9931/v1, Model ID Qwen4-35B-A3B-UD-Q6_K_XL
  Continue           in config.yaml:
                       models:
                         - name: Qwen4-35B-A3B-UD-Q6_K_XL
                           provider: openai
                           model: Qwen4-35B-A3B-UD-Q6_K_XL
                           apiBase: http://127.0.0.1:9931/v1
  Claude Code        ANTHROPIC_BASE_URL=http://127.0.0.1:9931 ANTHROPIC_MODEL=Qwen4-35B-A3B-UD-Q6_K_XL claude
                     (llama-server serves the Anthropic Messages API at /v1/messages)

Thinking follows the model's chat template. A request can turn it off with
"reasoning_effort": "none" (or "chat_template_kwargs": {"enable_thinking": false})
and cap it with "reasoning_budget_tokens": N.
```

## The choices

**Quality versus speed (`--priority`).** Quality here means bits per weight: how much of the original model's precision a quantization keeps. llama-tuner reads the bits from each file rather than trusting its name, because names mislead. Some "Q4" files are really 5.5 bits, and every gpt-oss file from "Q2_K" to "Q8_0" is about 4.3. Two older formats, Q4_1 and Q5_1, store more bits than they turn into quality: llama.cpp's own measurements show Q4_K_M both smaller and better than Q4_1. So llama-tuner ranks them below the newer K-quants they lose to, though the plan still shows the bits they store.

- `auto` (the default) picks the heaviest quantization from 4 bits up to the Q6 class that fits entirely in GPU memory and is predicted to reach a target speed. The target is 30 tokens per second for coding agents and 15 for chat.
  - **Why the range:** above Q6 the quality gain is very small; below 4 bits quality falls quickly.
  - **When the target is out of reach:** Auto relaxes one condition at a time.
  - **Speed against quality:** it then takes the best quantization that is less than 20% slower than that choice. People rarely notice a smaller difference, so quality is never given up for a gain nobody would feel.
  - **The note:** the plan names the next better quantization and why it wasn't chosen, so you can pick it with `--quant`.
- `max-quality` takes the best quantization that fits (Q5 to Q8), even if it partly runs from system RAM.
- `balanced` takes 4 to 5.25 bits per weight (Q4, IQ4).
- `max-speed` takes under 4 bits, preferring a file that fits entirely in GPU memory.

**What the server is for (`--workload`).**

- `coding` (the default) is for coding assistants and agents. It turns on speculative decoding when the model has a built-in draft layer (MTP), which lets the model guess a few tokens ahead and check them in one step. It aims for 30 tokens per second and at least 64K tokens of context.
- `chat` aims for 15 tokens per second, about reading speed, so Auto can often take a better quantization, and for at least 32K tokens of context.
- `vision` is `chat` plus the model's image projector, which it downloads alongside the model. It needs a Hugging Face repository that has one; a local file gets no projector.

Every workload uses the model's own chat template (`--jinja`), which llama-server needs for tool calls.

No workload turns thinking on or off for the whole server. Whether a question needs thinking changes from one request to the next, even within a chat, so each request decides (see [Using the server](#using-the-server)). Left alone, the model thinks as its chat template says.

Sampling settings such as temperature are not set by the tuner. llama.cpp applies the ones the model's publisher put in the file. When the file has none, llama.cpp's defaults apply, and the plan says which happened.

**Context (`--context`).** This is the context one conversation can use; the server's four slots share it. By default llama-tuner chooses it:

- It takes as much as fits, up to 256K tokens or the model's trained maximum, as long as the rest of the plan stays the same. The longer context must not need a lighter quantization, a smaller cache format, or more of the model in system RAM.
- It never goes below 64K for coding (Ollama's documented minimum for coding tools) or 32K for chat, unless nothing fits there. If that happens, the plan says so.
- The context is room, not work. llama.cpp reserves the cache for it when the server starts, but a conversation only reads the part it has used.
- If llama.cpp's own memory estimate later shows the plan doesn't fit, llama-tuner shortens the context before it moves any of the model out of GPU memory.

`--context 32K` (or 64K, 128K, 256K, 512K, or a number) fixes the size instead.

Longer context needs a larger cache. The cache lives next to the layers it belongs to, so it competes with the model for GPU memory. llama-tuner works out the cache for each block from the model's own layout. Some blocks cache every token; sliding-window blocks keep only their window; recurrent blocks keep a fixed state. When the cache crowds out the model, llama-tuner stores it as q8_0 instead of f16. That halves the cache, and its quality cost (about 0.1% perplexity) is far below one quantization step. It does cost speed: once a conversation is tens of thousands of tokens long, a q8_0 cache generated 11% more slowly at 64K tokens on the development Mac, and slower still in published tests on an NVIDIA A100. So f16 stays whenever it fits. If that is still not enough, it takes a lighter quantization or moves part of the model to system RAM, and the plan says which.

For example, Qwen3.8-27B at 256K tokens needs a 16 GiB f16 cache. That's more than an RTX 3090 Ti can hold beside any 4-bit file of the model; at q8_0 the cache is 8.5 GiB.

**Memory to leave free (`--headroom`).** `aggressive`, `balanced` (the default) or `light`. These set how much RAM and display-GPU memory stay free for your other apps.

- **System RAM:** 8, 24 or 32 GiB, but at most an eighth, a quarter or half of the machine's RAM, and never less than 4 GiB. So a 32 GiB laptop on `balanced` keeps 8 GiB free, not 24.
- **A GPU that drives a display:** at least 1 GiB, 4 GiB or half its memory, and more if the desktop already uses more (what it uses now plus 1–2 GiB to grow). `--display-reserve <GiB>` replaces the first figure.
- **Other GPUs** keep what they use now plus 1 GiB.
- **Apple Silicon** shares one pool of memory between the CPU and GPU, so only the RAM figure applies, and the GPU's part stays 1 GiB below the share macOS lets the GPU use.

**A specific file (`--quant`).** For example `--quant Q6_K` skips the choice and uses that quantization. This is also how to choose a 16-bit file in a repository that has a Q8_0.

## Other commands

| Command | What it does |
|---|---|
| `llama-tuner detect` | Prints the hardware it found (`--json` for machine-readable output). |
| `llama-tuner inspect --hf org/name` | Lists a repository's quantizations and reads one header (Q4_K_M by default; `--quant` picks another): layout, experts, bits per weight, bytes read per token, cache size, and the sampling settings the file recommends. Also works on a local `.gguf` file. `--raw` adds every metadata key and a tensor summary; `--json` prints what the planner reads. |
| `llama-tuner plan org/name` | Prints the plan without downloading anything. It asks the same questions as `tune`, or takes the same options (`--priority`, `--context` and so on), and uses the installed llama.cpp and saved benchmark results; without them it checks only what fits, and predicts no speed. |
| `llama-tuner bench` | Runs the benchmark on its own (`--rerun` to measure again). |
| `llama-tuner bootstrap` | Installs llama.cpp and prints the hardware, with the GPUs in llama.cpp's order. |

`--build <tag>` on `tune`, `bench` and `bootstrap` pins a llama.cpp build (for example `--build b12977`), or `--build newest` takes the latest build. Without it, llama-tuner uses the build behind the latest stable release.

## Using the server

The launcher serves an OpenAI-compatible API at `http://127.0.0.1:9931/v1`, and an Anthropic-compatible one at `/v1/messages`. The model name is printed at the end of `tune`, for example `Llama-3.1-8B-Instruct-Q6_K`. Settings for Cline, Roo Code, Continue and Claude Code are printed too.

Arguments after the script name go to `llama-server`, so you can change something without re-running the tuner. For example `./start-llama-server.sh --temp 0.6`.

**Thinking.** Models that think before answering do so as their chat template says. A request can change that:

- `"reasoning_effort": "none"` turns thinking off for that request. So does `"chat_template_kwargs": {"enable_thinking": false}`.
- `"reasoning_budget_tokens": 2048` caps it at 2,048 tokens.

An agent can therefore skip thinking for a quick lookup and allow it for a hard question. To change the default for every request, pass `--reasoning off` or `--reasoning-budget N` to the script.

## Security defaults

- The server listens on `127.0.0.1` only. Other machines on your network cannot reach it.
- `--cors-origins localhost` stops other websites in your browser from calling it. llama.cpp's own default allows any site.
- `--tools`, which would let the model run commands and edit files, is never turned on.
- No API key is written to any file. To require one, set `LLAMA_API_KEY` in the environment before starting the script; llama-server reads it from there.
- Every download (llama.cpp, the probe, the model) is checked against the SHA-256 that GitHub or Hugging Face publishes. Archive entries that would land outside the install folder are refused.

## Where files go

- `~/.llama-tuner/` (or `$LLAMA_TUNER_HOME`): llama.cpp builds in `bin/<build>/`, benchmark results in `bench/`, partial downloads, and logs.
- Models go in the shared Hugging Face cache (`~/.cache/huggingface/hub`, or `$HF_HUB_CACHE` / `$HF_HOME`). The `hf` command-line tool and llama.cpp's `-hf` option use the same cache, so nothing is downloaded twice.
- Gated models need a Hugging Face token: set `HF_TOKEN`, or run `hf auth login`.
- The launcher script goes in the current folder, or the folder given with `--out`.

## How accurate it is

- **Memory:** plans come from the files' headers and llama.cpp's placement rules, then llama.cpp's own estimate checks them before anything starts.
- **Speed:** the predicted generation speed is memory read per token divided by the memory speed the benchmark measured. On the development Mac, twelve files of six models ran from 38% slower to 50% faster than predicted. Most ordinary models were within 0–16%; Q8_0 files ran faster than predicted, and small mixture-of-experts hybrids slower.
- **Long conversations:** predictions hold early in a conversation. Generation slows as the context fills, because the cache is read too.
- **Short tests:** many machines run faster for their first few seconds, before power or heat limits apply. So step 5's runs, a few seconds each, can show a higher speed than you'll see over a long session.

## Known limitations

- AMD and Intel GPUs on Windows (the Vulkan build) have not been tested on real hardware yet.
- On Windows ARM64, models run on the CPU only, so they are slow: about 9 tokens a second with Gemma 4 12B on a Snapdragon X Elite laptop, under the 15 that chat aims for.
- Prompt-processing speed is measured but not predicted.
- Models newer than the latest llama.cpp release are reported as such; try `--build newest`.
- MoE files converted before April 2024 (one tensor per expert) are refused, because current llama.cpp cannot load them.
- Looped models, which run some blocks several times per token (for example Inkling-2-Mini), are refused for now. llama.cpp gives each pass its own cache and layer slot, and the planner does not model that yet.
- The predicted speed gain of a lighter quantization over a heavier one is always somewhat too high. Measured for Q4_K_M against Q6_K on the development Mac, it was 3% too high for ordinary dense models, 11% for a dense recurrent hybrid (Qwen3.8-27B) and 18% for a small mixture-of-experts hybrid (granite-4.0-h-tiny), where costs that don't grow with the bytes read take much of the time. In the worst case, Auto can give up quality for a gain you wouldn't notice.
- The quantization is chosen by arithmetic from the benchmark of a small stand-in model, because measuring it would mean downloading every (potentially huge) model file. The other settings are measured on the real model, one change at a time; settings that only pay off together are not tried.

## Development

```sh
cargo fmt
cargo clippy --all-targets
rustup target add x86_64-pc-windows-msvc aarch64-pc-windows-msvc   # once, for the two checks below
cargo clippy --all-targets --target x86_64-pc-windows-msvc
cargo clippy --all-targets --target aarch64-pc-windows-msvc
cargo test
cargo test -- --ignored   # with LLAMA_TUNER_TEST_GGUF / LLAMA_TUNER_TEST_QWEN4 pointing at local files
```

The tests check the planner against the headers of 14 real models in `testdata/models/`. They cover dense models, mixture-of-experts models, sliding-window attention, recurrent hybrids and DeepSeek-style compressed attention. Each file names the repository and commit it came from; regenerate one with the command below. Add `--revision <commit>` with the commit the file records to read the same files again, so that only what the code reads changes. `testdata/measured/` holds speeds measured on real hardware, which the tests compare predictions with.

```sh
llama-tuner inspect --hf unsloth/Llama-3.1-8B-Instruct-GGUF --json > testdata/models/llama-3.1-8b.json
```

GitHub Actions runs clippy (with warnings as errors) and the tests natively on macOS arm64, Windows x64 and Windows ARM64, and the formatting check on macOS, for every push to `main` and every pull request (`.github/workflows/ci.yml`). Changes to documentation alone are skipped.

To release, set the version in `Cargo.toml` and push a matching tag, such as `v0.2.0`. The release workflow (`.github/workflows/release.yml`) then runs the same checks and builds the three archives. It also confirms that each Windows binary needs no Visual C++ runtime DLL, then creates a draft release with the archives and `SHA256SUMS`. Versions 0.x, and versions with a suffix such as `1.0.0-rc.1`, are marked as pre-releases. Nothing is public until you publish the draft. Running the release workflow by hand ("Run workflow" on its Actions page) builds the archives as downloads of that run, and creates no release.

Every build of a version unpacks to the same folder name, so `--version`, and the first line `tune` and `detect` print, name the commit the build came from, such as `llama-tuner 0.1.0 (commit 39edbcc)`. A build made outside GitHub Actions says `local build`.

`Requirements.md` says what the tool must do. `AGENTS.md` holds the design rules and the reasoning and measurements behind them.

## License

Apache License 2.0; see [LICENSE](LICENSE). llama.cpp, which llama-tuner downloads but does not include, is under the MIT license. Each model has its own license, shown on its Hugging Face page.
