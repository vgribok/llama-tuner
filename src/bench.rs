//! Micro-benchmark sweep with `llama-bench`. **Not implemented yet.**
//!
//! Planned responsibilities (Requirements §5, step 2):
//! * Download and cache a small probe model (IBM Granite 3.3 2B `Q4_K_M`).
//! * Run `llama-bench -m probe.gguf -o json` over thread counts
//!   `[P_cores, max(1, P_cores - 2)]`, flash attention on/off, KV cache
//!   `f16`/`q8_0`, and (with two or more GPUs) bandwidth-weighted tensor splits.
//! * Score each run as `0.7 * tg_tps + 0.3 * pp_tps` and return the winner as
//!   [`crate::solver::BaseFlags`] for the memory solver.
