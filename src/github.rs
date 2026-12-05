//! llama.cpp release bootstrap. **Not implemented yet.**
//!
//! Planned responsibilities (Requirements §3 and §5, step 1):
//! * Query the GitHub Releases API for the latest `ggml-org/llama.cpp` release.
//! * Pick the asset for the detected [`crate::hardware::Backend`]:
//!   `bin-macos-arm64` (Metal), `bin-win-cuda-12.*-x64` plus the matching
//!   `cudart-*` bundle (CUDA), `bin-win-vulkan-x64`, `bin-win-cpu-x64`, or
//!   `bin-win-arm64`.
//! * Download with a progress bar (`reqwest` blocking client with `rustls`,
//!   plus `indicatif`) and extract it (`zip`) into `~/.llama-tuner/bin/<tag>/`.
//!
//! Hard rule: official prebuilt binaries only. Never clone, never run cmake,
//! never invoke a compiler.
