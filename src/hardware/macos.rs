//! macOS (Apple Silicon) probe.
//!
//! * `sysctl`: CPU brand, performance-core count, RAM, and the Metal
//!   wired-memory limit (`iogpu.wired_limit_mb`).
//! * `system_profiler SPDisplaysDataType -json`: GPU name, core count and
//!   whether it drives a display.
//!
//! Both tools ship with macOS, so this adds no runtime dependency.

use std::process::Command;

use anyhow::{Context, Result, bail};
use serde_json::Value;

use super::{Arch, GIB, GpuInfo, GpuVendor, HardwareProfile, MIB};

// Absolute paths, so a look-alike binary earlier in PATH cannot answer for them.
const SYSCTL: &str = "/usr/sbin/sysctl";
const SYSTEM_PROFILER: &str = "/usr/sbin/system_profiler";

pub fn probe(profile: &mut HardwareProfile) {
    // Every lookup is optional: report less rather than fail outright.
    if let Ok(brand) = sysctl("machdep.cpu.brand_string") {
        profile.cpu.brand = brand;
    }
    if let Ok(bytes) = sysctl_u64("hw.memsize") {
        profile.memory.total_bytes = bytes;
    }
    // `perflevel0` is the P-core cluster. Intel Macs lack the key; there all
    // cores count as performance cores, which is already the default.
    if let Ok(p_cores) = sysctl_u64("hw.perflevel0.physicalcpu") {
        profile.cpu.performance_cores = p_cores as u32;
    }

    let metal_budget = metal_working_set(
        profile.memory.total_bytes,
        sysctl_u64("iogpu.wired_limit_mb").ok(),
    );

    match system_profiler_gpus() {
        Ok(gpus) => {
            for found in gpus {
                let vendor = GpuVendor::from_name(&found.name);
                let unified = vendor == GpuVendor::Apple;
                // Discrete GPUs in old Intel Macs are out of scope; their
                // VRAM is left at 0 so the solver never plans around them.
                let mut gpu =
                    GpuInfo::new(found.name, vendor, if unified { metal_budget } else { 0 });
                gpu.unified_memory = unified;
                gpu.gpu_cores = found.cores;
                gpu.drives_display = found.drives_display;
                profile.gpus.push(gpu);
            }
        }
        Err(err) => profile.notes.push(format!("GPU probe failed: {err:#}")),
    }

    // Every Apple Silicon chip has an integrated GPU, even if the probe failed.
    if profile.gpus.is_empty() && profile.arch == Arch::Aarch64 {
        let mut gpu = GpuInfo::new(profile.cpu.brand.clone(), GpuVendor::Apple, metal_budget);
        gpu.unified_memory = true;
        profile.gpus.push(gpu);
    }
}

/// How much memory Metal lets one process keep resident on the GPU.
///
/// Without a user override (`sudo sysctl iogpu.wired_limit_mb=...`), macOS
/// caps this at about 75% of RAM above 32 GiB and two thirds below. That
/// mirrors Metal's `recommendedMaxWorkingSetSize`. The exact figure replaces
/// this estimate once `llama-bench --list-devices` runs (see `reconcile`).
fn metal_working_set(total_ram: u64, wired_limit_mb: Option<u64>) -> u64 {
    match wired_limit_mb {
        Some(mb) if mb > 0 => (mb * MIB).min(total_ram),
        _ if total_ram > 32 * GIB => total_ram / 4 * 3,
        _ => total_ram / 3 * 2,
    }
}

fn sysctl(key: &str) -> Result<String> {
    let out = Command::new(SYSCTL)
        .args(["-n", key])
        .output()
        .with_context(|| format!("running sysctl {key}"))?;
    if !out.status.success() {
        bail!("sysctl {key} exited with {}", out.status);
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn sysctl_u64(key: &str) -> Result<u64> {
    let text = sysctl(key)?;
    text.parse()
        .with_context(|| format!("sysctl {key} returned {text:?}, not a number"))
}

#[derive(Debug, PartialEq, Eq)]
struct DisplayGpu {
    name: String,
    cores: Option<u32>,
    drives_display: bool,
}

fn system_profiler_gpus() -> Result<Vec<DisplayGpu>> {
    let out = Command::new(SYSTEM_PROFILER)
        .args(["SPDisplaysDataType", "-json"])
        .output()
        .context("running system_profiler")?;
    if !out.status.success() {
        bail!("system_profiler exited with {}", out.status);
    }
    parse_displays_json(&String::from_utf8_lossy(&out.stdout))
}

/// Reads GPU entries from `system_profiler SPDisplaysDataType -json`.
/// Uses untyped `serde_json::Value` so unknown or missing keys never fail the parse.
fn parse_displays_json(json: &str) -> Result<Vec<DisplayGpu>> {
    let root: Value = serde_json::from_str(json).context("system_profiler output is not JSON")?;
    let entries = root
        .get("SPDisplaysDataType")
        .and_then(Value::as_array)
        .context("system_profiler output has no SPDisplaysDataType list")?;

    Ok(entries
        .iter()
        .map(|entry| DisplayGpu {
            name: entry
                .get("sppci_model")
                .or_else(|| entry.get("_name"))
                .and_then(Value::as_str)
                .unwrap_or("Unknown GPU")
                .to_owned(),
            cores: entry
                .get("sppci_cores")
                .and_then(Value::as_str)
                .and_then(|s| s.parse().ok()),
            drives_display: entry
                .get("spdisplays_ndrvs")
                .and_then(Value::as_array)
                .is_some_and(|displays| !displays.is_empty()),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Real output from an M2 Max MacBook Pro, trimmed to one display.
    const M2_MAX_JSON: &str = r#"{
      "SPDisplaysDataType" : [
        {
          "_name" : "Apple M2 Max",
          "spdisplays_mtlgpufamilysupport" : "spdisplays_metal4",
          "spdisplays_ndrvs" : [
            { "_name" : "Color LCD", "spdisplays_main" : "spdisplays_yes" }
          ],
          "spdisplays_vendor" : "sppci_vendor_Apple",
          "sppci_bus" : "spdisplays_builtin",
          "sppci_cores" : "38",
          "sppci_device_type" : "spdisplays_gpu",
          "sppci_model" : "Apple M2 Max"
        }
      ]
    }"#;

    #[test]
    fn parses_system_profiler_gpu() {
        let gpus = parse_displays_json(M2_MAX_JSON).unwrap();
        assert_eq!(
            gpus,
            vec![DisplayGpu {
                name: "Apple M2 Max".into(),
                cores: Some(38),
                drives_display: true
            }]
        );
    }

    #[test]
    fn rejects_unexpected_system_profiler_output() {
        assert!(parse_displays_json("not json").is_err());
        assert!(parse_displays_json(r#"{"SPSomethingElse": []}"#).is_err());
    }

    #[test]
    fn metal_working_set_defaults_and_override() {
        assert_eq!(metal_working_set(96 * GIB, None), 72 * GIB);
        assert_eq!(metal_working_set(96 * GIB, Some(0)), 72 * GIB);
        assert_eq!(metal_working_set(32 * GIB, None), 32 * GIB / 3 * 2);
        assert_eq!(metal_working_set(96 * GIB, Some(88 * 1024)), 88 * GIB);
        // An override above physical RAM is clamped.
        assert_eq!(metal_working_set(96 * GIB, Some(200 * 1024)), 96 * GIB);
    }
}
