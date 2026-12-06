//! `llama-tuner`: detects local hardware, bootstraps an official prebuilt
//! llama.cpp release, benchmarks it, and emits a tuned `llama-server` launcher.
//!
//! All logic lives in this library crate so it can be unit-tested directly;
//! `main.rs` is a thin command-line wrapper around it. (Items marked `pub`
//! here are part of the library's API, so the compiler does not flag them as
//! dead code while `main.rs` only uses a few of them.)

pub mod awake;
pub mod bench;
pub mod download;
pub mod emitter;
pub mod gguf;
pub mod github;
pub mod hardware;
pub mod hf;
pub mod paths;
pub mod presets;
pub mod solver;
pub mod trial;
pub mod validate;
