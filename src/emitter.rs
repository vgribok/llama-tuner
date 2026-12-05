//! Launcher output. **Not implemented yet.**
//!
//! Planned responsibilities (Requirements §5, step 4):
//! * Render a [`crate::solver::LaunchPlan`] as `llama-server` arguments,
//!   defaulting to `--port 9931` and `--cors-origins localhost`.
//! * Add workload-mode flags: `--jinja` and sampling settings, MTP draft
//!   decoding when the model supports it, and `mmproj` placement for vision.
//! * Write `start-llama-server.ps1` (Windows) or `start-llama-server.sh`
//!   (macOS), and print connection snippets for VS Code extensions.
