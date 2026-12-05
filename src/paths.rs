//! Where llama-tuner keeps things on disk.
//!
//! * `~/.llama-tuner/` (or `$LLAMA_TUNER_HOME`): llama.cpp builds under
//!   `bin/<build-tag>/`, partial downloads, and cached benchmark results.
//! * Models live in the shared Hugging Face cache, so llama.cpp (`-hf`), the
//!   `hf` CLI and llama-tuner all reuse the same files.

use std::path::PathBuf;

use anyhow::{Result, bail};

/// The user's home directory, from the environment variable each OS sets.
pub fn home() -> Result<PathBuf> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    match std::env::var_os(var) {
        Some(dir) if !dir.is_empty() => Ok(PathBuf::from(dir)),
        _ => bail!("{var} is not set, so the home directory is unknown"),
    }
}

/// llama-tuner's own directory.
pub fn tuner_home() -> Result<PathBuf> {
    match std::env::var_os("LLAMA_TUNER_HOME") {
        Some(dir) if !dir.is_empty() => Ok(PathBuf::from(dir)),
        _ => Ok(home()?.join(".llama-tuner")),
    }
}

/// Hugging Face's home folder, resolved the way `huggingface_hub` does:
/// `$HF_HOME`, else `$XDG_CACHE_HOME/huggingface`, else
/// `~/.cache/huggingface` (on Windows too).
pub fn hf_home() -> Result<PathBuf> {
    if let Some(dir) = env_path("HF_HOME") {
        return Ok(dir);
    }
    if let Some(dir) = env_path("XDG_CACHE_HOME") {
        return Ok(dir.join("huggingface"));
    }
    Ok(home()?.join(".cache").join("huggingface"))
}

/// The shared model cache: `$HF_HUB_CACHE`, else `<hf_home>/hub`.
pub fn hf_hub_cache() -> Result<PathBuf> {
    match env_path("HF_HUB_CACHE") {
        Some(dir) => Ok(dir),
        None => Ok(hf_home()?.join("hub")),
    }
}

/// Where `hf auth login` saves the access token: `$HF_TOKEN_PATH`, else
/// `<hf_home>/token`. llama-tuner only ever reads it.
pub fn hf_token_file() -> Result<PathBuf> {
    match env_path("HF_TOKEN_PATH") {
        Some(path) => Ok(path),
        None => Ok(hf_home()?.join("token")),
    }
}

fn env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Free space on the volume holding `path` (or its nearest existing
/// parent), if the OS reports it: the disk whose mount point is the longest
/// prefix of the path.
pub fn free_disk_bytes(path: &std::path::Path) -> Option<u64> {
    let mut probe = path;
    while !probe.exists() {
        probe = probe.parent()?;
    }
    let probe = probe.canonicalize().ok()?;
    let disks = sysinfo::Disks::new_with_refreshed_list().ok()?;
    disks
        .iter()
        .filter(|d| probe.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space())
}
