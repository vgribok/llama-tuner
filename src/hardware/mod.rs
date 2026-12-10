//! Hardware discovery: builds a [`HardwareProfile`] describing CPU, RAM and GPUs.
//!
//! Detection runs in three layers:
//! 1. A portable baseline from the `sysinfo` crate (core counts, RAM).
//! 2. A platform probe that adds GPUs and OS-specific detail. `macos.rs` and
//!    `windows.rs` are each compiled only on their own OS, so platform APIs
//!    never leak into another target's build.
//! 3. [`select_backend`] chooses which official llama.cpp build to download.
//!
//! Once llama.cpp is downloaded, [`reconcile`] re-orders the GPU list to match
//! llama.cpp's own device numbering, which `--tensor-split` follows.

use std::fmt;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sysinfo::System;

pub mod reconcile;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "windows")]
mod windows;

// Each target gets exactly one module named `platform`, so `detect()` can call
// `platform::probe` with no `#[cfg]` branches of its own. The `self::` prefix
// matters: a bare `windows` would be ambiguous with the `windows` crate.
#[cfg(target_os = "macos")]
use self::macos as platform;
#[cfg(target_os = "windows")]
use self::windows as platform;
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
mod platform {
    /// Other OSes (e.g. Linux) are not targets yet: report the portable baseline only.
    pub fn probe(_profile: &mut super::HardwareProfile) {}
}

pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

/// Formats a byte count as GiB with one decimal, e.g. `23.5 GiB`.
pub fn fmt_gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Os {
    Macos,
    Windows,
    Linux,
    Other,
}

impl Os {
    /// The OS this binary was compiled for. `cfg!` evaluates at compile time
    /// to a plain `true`/`false`, so this costs nothing at runtime.
    pub fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::Macos
        } else if cfg!(target_os = "windows") {
            Self::Windows
        } else if cfg!(target_os = "linux") {
            Self::Linux
        } else {
            Self::Other
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Macos => "macos",
            Self::Windows => "windows",
            Self::Linux => "linux",
            Self::Other => "other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Arch {
    Aarch64,
    X86_64,
    Other,
}

impl Arch {
    pub fn current() -> Self {
        if cfg!(target_arch = "aarch64") {
            Self::Aarch64
        } else if cfg!(target_arch = "x86_64") {
            Self::X86_64
        } else {
            Self::Other
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Aarch64 => "aarch64",
            Self::X86_64 => "x86_64",
            Self::Other => "other",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuVendor {
    Apple,
    Nvidia,
    Amd,
    Intel,
    Qualcomm,
    Other,
}

impl GpuVendor {
    /// Maps a PCI vendor ID (as reported by DXGI) to a vendor.
    pub fn from_pci_vendor_id(id: u32) -> Option<Self> {
        match id {
            0x10DE => Some(Self::Nvidia),
            0x1002 | 0x1022 => Some(Self::Amd),
            0x8086 => Some(Self::Intel),
            0x106B => Some(Self::Apple),
            // Snapdragon PCs report the ASCII tag "QCOM" instead of the PCI ID.
            0x5143 | 0x4D4F_4351 => Some(Self::Qualcomm),
            _ => None,
        }
    }

    /// Best-effort vendor guess from a marketing name like "NVIDIA GeForce RTX 3090 Ti".
    pub fn from_name(name: &str) -> Self {
        let name = name.to_uppercase();
        if name.contains("NVIDIA") || name.contains("GEFORCE") || name.contains("QUADRO") {
            Self::Nvidia
        } else if name.contains("RADEON") || name.starts_with("AMD") {
            Self::Amd
        } else if name.contains("INTEL") {
            Self::Intel
        } else if name.starts_with("APPLE") {
            Self::Apple
        } else if name.contains("ADRENO") || name.contains("QUALCOMM") {
            Self::Qualcomm
        } else {
            Self::Other
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Apple => "Apple",
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Intel => "Intel",
            Self::Qualcomm => "Qualcomm",
            Self::Other => "other",
        }
    }
}

/// Which official llama.cpp build to run (Requirements §3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Metal,
    Cuda,
    Vulkan,
    Cpu,
}

impl Backend {
    /// Whether this backend can offload work to `gpu`.
    pub fn can_use(self, gpu: &GpuInfo) -> bool {
        match self {
            Self::Metal => gpu.vendor == GpuVendor::Apple,
            Self::Cuda => gpu.vendor == GpuVendor::Nvidia,
            Self::Vulkan => matches!(
                gpu.vendor,
                GpuVendor::Amd | GpuVendor::Intel | GpuVendor::Nvidia
            ),
            Self::Cpu => false,
        }
    }
}

impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Metal => "Metal",
            Self::Cuda => "CUDA",
            Self::Vulkan => "Vulkan",
            Self::Cpu => "CPU",
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuInfo {
    pub brand: String,
    pub physical_cores: u32,
    /// Performance cores (P-cores) on hybrid Apple Silicon. Elsewhere this
    /// equals `physical_cores`: Windows hybrid-core detection is not done yet.
    pub performance_cores: u32,
    pub logical_cores: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryInfo {
    pub total_bytes: u64,
    pub available_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vendor: GpuVendor,
    /// Dedicated VRAM. For unified-memory GPUs (Apple Silicon), the share of
    /// system RAM that Metal lets the GPU keep resident.
    pub vram_total_bytes: u64,
    pub vram_free_bytes: Option<u64>,
    /// Approximate memory bandwidth from a built-in table of known models.
    pub bandwidth_gbps: Option<u32>,
    /// True if a monitor is attached. On Windows, the desktop compositor (DWM)
    /// claims VRAM on such GPUs, so the solver reserves some.
    pub drives_display: bool,
    /// True if VRAM is the same physical memory as system RAM.
    pub unified_memory: bool,
    pub gpu_cores: Option<u32>,
    /// llama.cpp's device name (e.g. `CUDA0`), filled in by [`reconcile`].
    pub backend_device: Option<String>,
    /// NVIDIA only: CUDA compute capability as `(major, minor)`, e.g. `(8, 6)`.
    pub compute_capability: Option<(u32, u32)>,
    /// NVIDIA only: driver version, e.g. `581.57`.
    pub driver_version: Option<String>,
}

impl GpuInfo {
    /// A GPU with only the basics known; the remaining fields start empty.
    /// `impl Into<String>` lets callers pass either `&str` or `String`.
    pub fn new(name: impl Into<String>, vendor: GpuVendor, vram_total_bytes: u64) -> Self {
        let name = name.into();
        Self {
            bandwidth_gbps: known_bandwidth_gbps(&name),
            name,
            vendor,
            vram_total_bytes,
            vram_free_bytes: None,
            drives_display: false,
            unified_memory: false,
            gpu_cores: None,
            backend_device: None,
            compute_capability: None,
            driver_version: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: Os,
    pub arch: Arch,
    pub cpu: CpuInfo,
    pub memory: MemoryInfo,
    /// GPUs in OS enumeration order until [`reconcile`] puts them in
    /// llama.cpp device order.
    pub gpus: Vec<GpuInfo>,
    pub backend: Backend,
    /// Non-fatal problems hit during detection, shown to the user.
    pub notes: Vec<String>,
}

impl HardwareProfile {
    /// Whether this is a Windows ARM64 PC, where llama.cpp never offloads to
    /// the GPU and always leaves two cores free for the OS and paging
    /// (AGENTS.md). `arch` is the machine's, not this program's: the x64
    /// build under emulation reports ARM64 too (`windows::probe`).
    pub fn is_windows_arm64(&self) -> bool {
        self.os == Os::Windows && self.arch == Arch::Aarch64
    }
}

/// RAM available now, as the OS reports it; `None` if it cannot be read.
/// Other apps take and give back memory while the tuner runs, so a failure
/// late in a run is better explained with a fresh reading than the probe's.
pub fn available_memory_bytes() -> Option<u64> {
    let mut sys = System::new().ok()?;
    sys.refresh_memory();
    Some(sys.available_memory())
}

/// Probes the current machine.
///
/// Only failing to read the portable baseline is an error. Platform probes
/// that fail (say, `nvidia-smi` is missing) leave a note and detection
/// carries on with less information.
pub fn detect() -> Result<HardwareProfile> {
    // `System::new()` starts empty; refresh only what we read, which is much
    // cheaper than `new_all()`.
    let mut sys = System::new().context("initialising sysinfo")?;
    sys.refresh_memory();
    sys.refresh_cpu_all();

    let logical_cores = sys.cpus().len() as u32;
    // Fall back to the logical count if the OS won't report physical cores.
    let physical_cores = System::physical_core_count()
        .map(|n| n as u32)
        .unwrap_or(logical_cores);
    let brand = sys
        .cpus()
        .first()
        .map(|cpu| cpu.brand().trim().to_owned())
        .unwrap_or_default();

    let mut profile = HardwareProfile {
        os: Os::current(),
        arch: Arch::current(),
        cpu: CpuInfo {
            brand,
            physical_cores,
            performance_cores: physical_cores,
            logical_cores,
        },
        memory: MemoryInfo {
            total_bytes: sys.total_memory(),
            available_bytes: sys.available_memory(),
        },
        gpus: Vec::new(),
        backend: Backend::Cpu,
        notes: Vec::new(),
    };

    platform::probe(&mut profile);
    profile.backend = select_backend(profile.os, profile.arch, &profile.gpus);
    Ok(profile)
}

/// Picks the llama.cpp build per Requirements §3.
pub fn select_backend(os: Os, arch: Arch, gpus: &[GpuInfo]) -> Backend {
    match (os, arch) {
        (Os::Macos, Arch::Aarch64) => Backend::Metal,
        // Native ARM64 CPU build only: GPU (Adreno/OpenCL) offload is unstable.
        (Os::Windows, Arch::Aarch64) => Backend::Cpu,
        (Os::Windows, Arch::X86_64) => {
            if gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia) {
                Backend::Cuda
            } else if gpus.iter().any(|g| {
                g.vendor == GpuVendor::Amd
                    || (g.vendor == GpuVendor::Intel && g.name.to_uppercase().contains("ARC"))
            }) {
                Backend::Vulkan
            } else {
                Backend::Cpu
            }
        }
        _ => Backend::Cpu,
    }
}

/// Approximate memory bandwidth (GB/s) for well-known GPUs and Apple chips.
/// Matching is case-insensitive and picks the *longest* matching key, so
/// "RTX 3090 Ti" wins over "RTX 3090" and "M2 Max" over "M2".
const KNOWN_BANDWIDTH_GBPS: &[(&str, u32)] = &[
    // NVIDIA GeForce 50 / 40 / 30 series
    ("RTX 5090", 1792),
    ("RTX 5080", 960),
    ("RTX 5070 TI", 896),
    ("RTX 5070", 672),
    ("RTX 5060 TI", 448),
    ("RTX 5060", 448),
    ("RTX 4090", 1008),
    ("RTX 4080 SUPER", 736),
    ("RTX 4080", 717),
    ("RTX 4070 TI SUPER", 672),
    ("RTX 4070 TI", 504),
    ("RTX 4070 SUPER", 504),
    ("RTX 4070", 504),
    ("RTX 4060 TI", 288),
    ("RTX 4060", 272),
    ("RTX 3090 TI", 1008),
    ("RTX 3090", 936),
    ("RTX 3080 TI", 912),
    ("RTX 3080", 760),
    ("RTX 3070 TI", 608),
    ("RTX 3070", 448),
    ("RTX 3060 TI", 448),
    ("RTX 3060", 360),
    // AMD Radeon
    ("RX 9070 XT", 640),
    ("RX 9070", 640),
    ("RX 7900 XTX", 960),
    ("RX 7900 XT", 800),
    ("RX 7800 XT", 624),
    // Apple Silicon (unified memory). Binned chips can be lower, e.g. the
    // 30-core M3 Max runs at 300 GB/s.
    ("APPLE M1", 68),
    ("APPLE M1 PRO", 200),
    ("APPLE M1 MAX", 400),
    ("APPLE M1 ULTRA", 800),
    ("APPLE M2", 100),
    ("APPLE M2 PRO", 200),
    ("APPLE M2 MAX", 400),
    ("APPLE M2 ULTRA", 800),
    ("APPLE M3", 100),
    ("APPLE M3 PRO", 150),
    ("APPLE M3 MAX", 400),
    ("APPLE M3 ULTRA", 819),
    ("APPLE M4", 120),
    ("APPLE M4 PRO", 273),
    ("APPLE M4 MAX", 546),
];

pub fn known_bandwidth_gbps(name: &str) -> Option<u32> {
    let name = name.to_uppercase();
    KNOWN_BANDWIDTH_GBPS
        .iter()
        .filter(|(key, _)| name.contains(key))
        .max_by_key(|(key, _)| key.len())
        .map(|&(_, gbps)| gbps)
}

/// Parses the output of
/// `nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits`,
/// one GPU per line, sizes in MiB: `0, NVIDIA GeForce RTX 3090 Ti, 24564, 23012`.
///
/// Lives here rather than in `windows.rs` because `nvidia-smi` is not
/// Windows-specific, and this keeps the parser testable on every OS.
pub fn parse_nvidia_smi_csv(text: &str) -> Vec<GpuInfo> {
    text.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            // Slice patterns: four fields from older queries, six with the
            // driver version and compute capability. GPU names never contain commas.
            let (name, total_mib, free_mib, extra) = match fields.as_slice() {
                [_index, name, total, free] => (*name, *total, *free, None),
                [_index, name, total, free, driver, cc] => {
                    (*name, *total, *free, Some((*driver, *cc)))
                }
                _ => return None,
            };
            let total_mib: u64 = total_mib.parse().ok()?;
            let mut gpu = GpuInfo::new(name, GpuVendor::Nvidia, total_mib * MIB);
            // Some datacenter cards report "[N/A]" here; leave it unknown.
            gpu.vram_free_bytes = free_mib.parse::<u64>().ok().map(|mib| mib * MIB);
            if let Some((driver, cc)) = extra {
                gpu.driver_version = Some(driver.to_owned()).filter(|d| !d.starts_with('['));
                gpu.compute_capability = cc
                    .split_once('.')
                    .and_then(|(major, minor)| Some((major.parse().ok()?, minor.parse().ok()?)));
            }
            Some(gpu)
        })
        .collect()
}

/// Folds `nvidia-smi` readings into the adapter list the OS gave us.
///
/// Readings are matched to NVIDIA adapters by name, in order. Two identical
/// cards can therefore be paired the wrong way round. That only matters for
/// the free-VRAM figure, which [`reconcile`] later replaces with llama.cpp's
/// own numbers. Readings with no matching adapter are appended.
pub fn merge_nvidia_smi(gpus: &mut Vec<GpuInfo>, readings: Vec<GpuInfo>) {
    let mut merged = vec![false; gpus.len()];
    for reading in readings {
        let slot = gpus.iter().enumerate().position(|(i, g)| {
            !merged[i]
                && g.vendor == GpuVendor::Nvidia
                && g.name.eq_ignore_ascii_case(&reading.name)
        });
        match slot {
            Some(i) => {
                merged[i] = true;
                gpus[i].vram_total_bytes = reading.vram_total_bytes;
                gpus[i].vram_free_bytes = reading.vram_free_bytes;
                gpus[i].compute_capability = reading.compute_capability;
                gpus[i].driver_version = reading.driver_version;
            }
            None => {
                gpus.push(reading);
                merged.push(true);
            }
        }
    }
}

impl fmt::Display for HardwareProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Platform : {} / {}",
            self.os.as_str(),
            self.arch.as_str()
        )?;
        writeln!(
            f,
            "CPU      : {} ({} physical cores, {} performance, {} logical)",
            self.cpu.brand,
            self.cpu.physical_cores,
            self.cpu.performance_cores,
            self.cpu.logical_cores
        )?;
        writeln!(
            f,
            "RAM      : {} total, {} available",
            fmt_gib(self.memory.total_bytes),
            fmt_gib(self.memory.available_bytes)
        )?;
        writeln!(f, "Backend  : {}", self.backend)?;
        if self.gpus.is_empty() {
            writeln!(f, "GPUs     : none detected")?;
        }
        for (i, gpu) in self.gpus.iter().enumerate() {
            let kind = if gpu.unified_memory {
                "GPU-addressable (unified)"
            } else {
                "VRAM"
            };
            write!(
                f,
                "GPU {i}    : {} [{}], {} {kind}",
                gpu.name,
                gpu.vendor.as_str(),
                fmt_gib(gpu.vram_total_bytes)
            )?;
            if let Some(free) = gpu.vram_free_bytes {
                write!(f, ", {} free", fmt_gib(free))?;
            }
            if let Some(cores) = gpu.gpu_cores {
                write!(f, ", {cores} cores")?;
            }
            if let Some(gbps) = gpu.bandwidth_gbps {
                write!(f, ", ~{gbps} GB/s")?;
            }
            if gpu.drives_display {
                write!(f, ", drives a display")?;
            }
            writeln!(f)?;
        }
        for note in &self.notes {
            writeln!(f, "Note     : {note}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(name: &str, vendor: GpuVendor) -> GpuInfo {
        GpuInfo::new(name, vendor, 8 * GIB)
    }

    #[test]
    fn backend_selection_follows_platform_priorities() {
        let nvidia = gpu("NVIDIA GeForce RTX 3090 Ti", GpuVendor::Nvidia);
        let amd = gpu("AMD Radeon RX 7900 XTX", GpuVendor::Amd);
        let arc = gpu("Intel(R) Arc(TM) A770 Graphics", GpuVendor::Intel);
        let uhd = gpu("Intel(R) UHD Graphics 770", GpuVendor::Intel);
        let adreno = gpu("Qualcomm(R) Adreno(TM) X1-85 GPU", GpuVendor::Qualcomm);
        let (win, x64, arm) = (Os::Windows, Arch::X86_64, Arch::Aarch64);

        assert_eq!(select_backend(Os::Macos, arm, &[]), Backend::Metal);
        assert_eq!(
            select_backend(win, x64, &[amd.clone(), nvidia]),
            Backend::Cuda
        );
        assert_eq!(
            select_backend(win, x64, &[uhd.clone(), amd]),
            Backend::Vulkan
        );
        assert_eq!(select_backend(win, x64, &[arc]), Backend::Vulkan);
        // Plain Intel UHD is not an "Arc" GPU, so it gets the AVX2 CPU build.
        assert_eq!(select_backend(win, x64, &[uhd]), Backend::Cpu);
        // Windows ARM64 never offloads, even with a GPU present.
        assert_eq!(select_backend(win, arm, &[adreno]), Backend::Cpu);
    }

    #[test]
    fn vendor_detection_from_pci_id_and_name() {
        assert_eq!(
            GpuVendor::from_pci_vendor_id(0x10DE),
            Some(GpuVendor::Nvidia)
        );
        assert_eq!(
            GpuVendor::from_pci_vendor_id(0x4D4F_4351),
            Some(GpuVendor::Qualcomm)
        );
        assert_eq!(GpuVendor::from_pci_vendor_id(0x1414), None); // Microsoft Basic Render
        assert_eq!(
            GpuVendor::from_name("NVIDIA GeForce RTX 5060 Ti"),
            GpuVendor::Nvidia
        );
        assert_eq!(
            GpuVendor::from_name("AMD Radeon RX 7900 XTX"),
            GpuVendor::Amd
        );
        assert_eq!(GpuVendor::from_name("Apple M2 Max"), GpuVendor::Apple);
    }

    #[test]
    fn bandwidth_lookup_prefers_the_most_specific_name() {
        assert_eq!(
            known_bandwidth_gbps("NVIDIA GeForce RTX 3090 Ti"),
            Some(1008)
        );
        assert_eq!(known_bandwidth_gbps("NVIDIA GeForce RTX 3090"), Some(936));
        assert_eq!(
            known_bandwidth_gbps("NVIDIA GeForce RTX 5060 Ti"),
            Some(448)
        );
        assert_eq!(known_bandwidth_gbps("Apple M2 Max"), Some(400));
        assert_eq!(known_bandwidth_gbps("Apple M2"), Some(100));
        assert_eq!(known_bandwidth_gbps("AMD Radeon RX 7900 XTX"), Some(960));
        assert_eq!(known_bandwidth_gbps("Mystery GPU 9000"), None);
    }

    #[test]
    fn parses_nvidia_smi_csv() {
        let out = "0, NVIDIA GeForce RTX 3090 Ti, 24564, 23012\n\
                   1, NVIDIA GeForce RTX 5060 Ti, 16311, [N/A]\n\
                   garbage line\n";
        let gpus = parse_nvidia_smi_csv(out);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 3090 Ti");
        assert_eq!(gpus[0].vram_total_bytes, 24564 * MIB);
        assert_eq!(gpus[0].vram_free_bytes, Some(23012 * MIB));
        assert_eq!(gpus[0].bandwidth_gbps, Some(1008));
        assert_eq!(gpus[1].vram_free_bytes, None);
        assert_eq!(
            gpus[0].compute_capability, None,
            "older query has no capability"
        );

        let full = "0, NVIDIA GeForce RTX 3090 Ti, 24564, 23012, 581.57, 8.6\n\
                    1, NVIDIA GeForce RTX 5060 Ti, 16311, 15200, 581.57, 12.0\n";
        let gpus = parse_nvidia_smi_csv(full);
        assert_eq!(gpus[0].compute_capability, Some((8, 6)));
        assert_eq!(gpus[1].compute_capability, Some((12, 0)));
        assert_eq!(gpus[1].driver_version.as_deref(), Some("581.57"));
    }

    #[test]
    fn merging_nvidia_smi_keeps_os_flags_and_appends_unknown_cards() {
        let mut display = gpu("NVIDIA GeForce RTX 5060 Ti", GpuVendor::Nvidia);
        display.drives_display = true;
        let mut gpus = vec![display, gpu("AMD Radeon RX 7900 XTX", GpuVendor::Amd)];
        let readings = parse_nvidia_smi_csv(
            "0, NVIDIA GeForce RTX 3090 Ti, 24564, 23012\n1, NVIDIA GeForce RTX 5060 Ti, 16311, 9000\n",
        );

        merge_nvidia_smi(&mut gpus, readings);

        assert_eq!(gpus.len(), 3);
        assert!(
            gpus[0].drives_display,
            "flag from the OS survives the merge"
        );
        assert_eq!(gpus[0].vram_free_bytes, Some(9000 * MIB));
        assert_eq!(gpus[2].name, "NVIDIA GeForce RTX 3090 Ti");
    }
}
