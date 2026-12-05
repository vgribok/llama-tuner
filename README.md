# llama-tuner

llama-tuner sets up [llama.cpp](https://github.com/ggml-org/llama.cpp) for the machine it runs on and the model you choose. It finds your CPU, RAM and GPUs, and installs the official llama.cpp build for them. It measures how fast this machine really is, then picks the quantization of the model that gives the best quality while still fitting and running at a usable speed. It places the model in GPU memory and RAM, checks the plan with llama.cpp itself, and writes a launcher script for a local, OpenAI-compatible `llama-server`.

You don't need to know what Q4_K_M, `-ngl` or `--tensor-split` mean. Every decision is printed with the reason for it, and every choice can be overridden.

> **Status: alpha.** The full pipeline runs end to end on macOS with Apple Silicon. The Windows x64 (NVIDIA, AMD and Intel GPUs) and Windows ARM64 builds compile and pass their checks, but have not yet been run on real Windows hardware. There are no prebuilt llama-tuner binaries yet, so you build it from source. Commands, options and output may still change.

## What you need

- **To build:** a current stable Rust toolchain from [rustup.rs](https://rustup.rs) (developed with Rust 1.100).
- **To run:**
  - macOS on Apple Silicon, Windows 10/11 on x64, or Windows 11 on ARM64.
  - Nothing else needs installing: no Python, PowerShell modules, Node.js or C compiler. llama-tuner downloads llama.cpp's official release itself.
  - An internet connection for GitHub and Hugging Face.
  - Disk space for the model: from a few GB for small models to tens of GB for large ones.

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

- which model: a list of popular models, any Hugging Face repository (`org/name`), or a local `.gguf` file;
- quality versus speed;
- what the server is for;
- how much context (by default, as much as fits without slowing the model);
- how much memory to leave for other apps.

Press Enter to accept a default. To skip the questions entirely, name the model and pass `--yes`:

```sh
llama-tuner unsloth/Llama-3.1-8B-Instruct-GGUF --yes
```

At the end it writes a launcher script into the current folder (or the folder given with `--out`). The script is not part of this repository: llama-tuner generates it for your machine, with paths to your llama.cpp build and model. Start the server with it:

```sh
./start-llama-server.sh          # macOS
.\start-llama-server.ps1         # Windows
```

Run `llama-tuner` again whenever you change model, context or hardware; it rewrites the script.

## What happens, and how long it takes

| Step | What it does | Time |
|---|---|---|
| Hardware | Reads CPU cores, RAM and each GPU's memory, including what your desktop already uses. | instant |
| Model headers | Reads the header of every quantization in the repository over HTTP, a few MB each, so it can compare them all without downloading any. | seconds |
| 1. llama.cpp | Downloads the official release for your hardware into `~/.llama-tuner/bin/<build>/` and checks its SHA-256. | once per llama.cpp build |
| 2. Benchmark | Downloads a 1.5 GB probe model (IBM Granite 3.3 2B) and tries thread counts, flash attention and cache types. It then measures how fast each GPU and the CPU read memory over sustained generation, which decides generation speed. | about 4 minutes, once per llama.cpp build and machine |
| 3. Plan | Chooses the quantization and where each layer goes, and predicts the generation speed. | instant |
| Download | Downloads the chosen quantization into the shared Hugging Face cache and checks its SHA-256. | depends on size and connection |
| 4. Check | Asks llama.cpp for its own memory estimate of the plan. It then starts the server on 127.0.0.1 for a 128-token test. | under a minute for most models |
| Launcher | Writes `start-llama-server.sh` or `.ps1` and prints settings for coding assistants. | instant |

If llama.cpp's estimate shows the plan won't fit, or the test fails to load, llama-tuner switches to the placement llama.cpp's own fitter finds and tests that instead.

## Example

This is a real run on a MacBook Pro with an M2 Max (96 GB), with the benchmark already done. Paths are shortened.

```text
EXAMPLE_OUTPUT_PLACEHOLDER
```

## The choices

**Quality versus speed (`--priority`).** Quality here means bits per weight: how much of the original model's precision a quantization keeps. llama-tuner reads the bits from each file rather than trusting its name, because names mislead. Some "Q4" files are really 5.5 bits, and every gpt-oss file from "Q2_K" to "Q8_0" is about 4.3.

- `auto` (the default) picks the heaviest quantization from 4 bits up to the Q6 class that fits entirely in GPU memory and is predicted to reach a target speed. The target is 30 tokens per second for coding agents and 15 for chat.
  - **Why the range:** above Q6 the quality gain is very small; below 4 bits quality falls quickly.
  - **When the target is out of reach:** Auto relaxes one condition at a time.
  - **Speed against quality:** it then takes the best quantization that is less than 20% slower than that choice. People rarely notice a smaller difference, so quality is never given up for a gain nobody would feel.
  - **The note:** the plan names the next better quantization and why it wasn't chosen, so you can pick it with `--quant`.
- `max-quality` takes the best quantization that fits (Q5 to Q8), even if it partly runs from system RAM.
- `balanced` takes 4 to 5.25 bits per weight (Q4, IQ4).
- `max-speed` takes under 4 bits, preferring a file that fits entirely in GPU memory.

**What the server is for (`--workload`).**

- `coding` (the default) is for coding assistants and agents. It enables tool-calling templates, and speculative decoding when the model has a built-in draft layer (MTP). Auto aims for 30 tokens per second.
- `chat` aims for 15 tokens per second, about reading speed, so Auto can often take a better quantization.
- `vision` attaches the model's image projector.

No workload turns thinking on or off for the whole server. Whether a question needs thinking changes from one request to the next, even within a chat, so each request decides (see [Using the server](#using-the-server)). Left alone, the model thinks as its chat template says.

Sampling settings such as temperature are not set by the tuner. llama.cpp applies the ones the model's publisher put in the file. When the file has none, llama.cpp's defaults apply, and the plan says which happened.

**Context (`--context`).** This is the context one conversation can use; the server's four slots share it. By default llama-tuner chooses it:

- It takes as much as fits, up to 256K tokens or the model's trained maximum, as long as the rest of the plan stays the same. The longer context must not need a lighter quantization, a smaller cache format, or more of the model in system RAM.
- It never goes below 64K for coding (Ollama's documented minimum for coding tools) or 32K for chat, unless nothing fits there. If that happens, the plan says so.
- The context is room, not work. llama.cpp reserves the cache for it when the server starts, but a conversation only reads the part it has used.
- If llama.cpp's own memory estimate later shows the plan doesn't fit, llama-tuner shortens the context before it moves any of the model out of GPU memory.

`--context 32K` (or 64K, 128K, 256K, 512K, or a number) fixes the size instead.

Longer context needs a larger cache. The cache lives next to the layers it belongs to, so it competes with the model for GPU memory. llama-tuner works out the cache for each block from the model's own layout. Some blocks cache every token; sliding-window blocks keep only their window; recurrent blocks keep a fixed state. When the cache crowds out the model, llama-tuner stores it as q8_0 instead of f16. That halves the cache, and its quality cost (about 0.1% perplexity) is far below one quantization step. If that is still not enough, it takes a lighter quantization or moves part of the model to system RAM, and the plan says which.

For example, Qwen3.8-27B at 256K tokens needs a 16 GiB f16 cache. That's more than an RTX 3090 Ti can hold beside any 4-bit file of the model; at q8_0 the cache is 8.5 GiB.

**Memory to leave free (`--headroom`).** `aggressive`, `balanced` (the default) or `light`. These set how much RAM and display-GPU memory stay free for your other apps. `--display-reserve <GiB>` sets the display GPU's share directly.

**A specific file (`--quant`).** For example `--quant Q6_K` skips the choice and uses that quantization.

## Other commands

| Command | What it does |
|---|---|
| `llama-tuner detect` | Prints the hardware it found (`--json` for machine-readable output). |
| `llama-tuner inspect --hf org/name` | Lists a repository's quantizations and reads one header: layout, experts, bits per weight, bytes read per token, cache size. Also works on a local `.gguf` file. `--json` prints what the planner reads. |
| `llama-tuner plan org/name` | Prints the plan without downloading the model. |
| `llama-tuner bench` | Runs the benchmark on its own (`--rerun` to measure again). |
| `llama-tuner bootstrap` | Installs llama.cpp and lists its devices. |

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
- **Short tests:** many machines run faster for their first few seconds, before power or heat limits apply. So the 128-token test can show a higher speed than you'll see over a long session.

## Known limitations

- Windows has not been tested on real hardware yet.
- Multi-GPU speed measurement has not been tested on real hardware yet.
- Prompt-processing speed is measured but not predicted.
- Models newer than the latest llama.cpp release are reported as such; try `--build newest`.
- MoE files converted before April 2024 (one tensor per expert) are refused, because current llama.cpp cannot load them.
- Looped models, which run some blocks several times per token (for example Inkling-2-Mini), are refused for now. llama.cpp gives each pass its own cache and layer slot, and the planner does not model that yet.
- Predicted speed gains between two quantizations are accurate for dense models, but too optimistic for small mixture-of-experts hybrids, where costs that don't grow with model size dominate.
- Settings are chosen by arithmetic and a benchmark of a small stand-in model; the real model is run once, as a check. Measuring the settings on the real model is planned.

## Development

```sh
cargo fmt
cargo clippy --all-targets
cargo clippy --all-targets --target x86_64-pc-windows-msvc
cargo clippy --all-targets --target aarch64-pc-windows-msvc
cargo test
cargo test -- --ignored   # with LLAMA_TUNER_TEST_GGUF / LLAMA_TUNER_TEST_QWEN4 pointing at local files
```

The tests check the planner against the headers of ten real models in `testdata/models/`. They cover dense models, mixture-of-experts models, sliding-window attention, recurrent hybrids and DeepSeek-style compressed attention. Each file names the repository and commit it came from; regenerate one with:

```sh
llama-tuner inspect --hf unsloth/Llama-3.1-8B-Instruct-GGUF --json > testdata/models/llama-3.1-8b.json
```

`AGENTS.md` holds the design rules and the reasoning behind them; `Requirements.md` holds the original requirements.

## License

Apache License 2.0; see [LICENSE](LICENSE). llama.cpp, which llama-tuner downloads but does not include, is under the MIT license. Each model has its own license, shown on its Hugging Face page.
