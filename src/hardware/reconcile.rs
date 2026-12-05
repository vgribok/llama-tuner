//! Aligns our GPU list with llama.cpp's device numbering.
//!
//! The OS and llama.cpp can disagree on GPU order. `nvidia-smi` and DXGI list
//! cards by PCI bus, while CUDA defaults to fastest-first. `--tensor-split`
//! is positional in llama.cpp's order, so the list must be re-ordered before
//! the solver runs. The source of truth is `llama-bench --list-devices`:
//!
//! ```text
//! Available devices:
//!   CUDA0: NVIDIA GeForce RTX 3090 Ti (24563 MiB, 23012 MiB free)
//!   CUDA1: NVIDIA GeForce RTX 5060 Ti (16310 MiB, 14900 MiB free)
//! ```

use serde::{Deserialize, Serialize};

use super::{GpuInfo, GpuVendor, MIB};

/// One line of `--list-devices` output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendDevice {
    /// llama.cpp's device name, e.g. `CUDA0`, `Vulkan1`, `Metal`.
    pub id: String,
    pub description: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

pub fn parse_list_devices(output: &str) -> Vec<BackendDevice> {
    output.lines().filter_map(parse_device_line).collect()
}

/// Parses `  CUDA0: NVIDIA GeForce RTX 3090 Ti (24563 MiB, 23012 MiB free)`.
/// Any line that does not fit the pattern (headers, warnings) yields `None`.
fn parse_device_line(line: &str) -> Option<BackendDevice> {
    let (id, rest) = line.trim().split_once(": ")?;
    if id.is_empty() || id.contains(char::is_whitespace) {
        return None;
    }
    // Split at the *last* " (" so names that contain parentheses survive.
    let (description, sizes) = rest.rsplit_once(" (")?;
    let (total, free) = sizes.strip_suffix(" MiB free)")?.split_once(" MiB, ")?;
    Some(BackendDevice {
        id: id.to_owned(),
        description: description.trim().to_owned(),
        total_bytes: total.trim().parse::<u64>().ok()? * MIB,
        free_bytes: free.trim().parse::<u64>().ok()? * MIB,
    })
}

/// Returns the GPUs llama.cpp can use, in llama.cpp's device order.
///
/// Each device is matched to an OS-detected GPU by name, preferring an exact
/// match over a substring match. Among identical names, the GPU whose free
/// VRAM is closest wins, because a display-attached twin has less free. The
/// matched GPU keeps its OS-side facts (display flag, cores, bandwidth) and
/// takes llama.cpp's memory figures. On Apple Silicon those are the exact
/// Metal working-set limit.
///
/// Devices with no OS match are added as new entries. OS GPUs that llama.cpp
/// does not list are dropped, since llama.cpp cannot use them. Devices with
/// no memory of their own, such as `BLAS: Accelerate (0 MiB, 0 MiB free)`
/// on macOS, are accelerators that hold no layers and are not counted in
/// `--tensor-split`, so they are skipped.
pub fn reconcile(os_gpus: &[GpuInfo], devices: &[BackendDevice]) -> Vec<GpuInfo> {
    let mut taken = vec![false; os_gpus.len()];
    devices
        .iter()
        .filter(|dev| dev.total_bytes > 0)
        .map(|dev| {
            let best = os_gpus
                .iter()
                .enumerate()
                .filter(|&(i, _)| !taken[i])
                .filter_map(|(i, gpu)| {
                    name_match_rank(&gpu.name, &dev.description).map(|rank| (i, gpu, rank))
                })
                .min_by_key(|&(_, gpu, rank)| {
                    let free_gap = gpu
                        .vram_free_bytes
                        .map_or(u64::MAX, |f| f.abs_diff(dev.free_bytes));
                    (rank, free_gap)
                });

            let mut gpu = match best {
                Some((i, gpu, _)) => {
                    taken[i] = true;
                    gpu.clone()
                }
                None => GpuInfo::new(dev.description.clone(), device_vendor(dev), dev.total_bytes),
            };
            gpu.backend_device = Some(dev.id.clone());
            gpu.vram_total_bytes = dev.total_bytes;
            gpu.vram_free_bytes = Some(dev.free_bytes);
            gpu
        })
        .collect()
}

/// 0 = same name ignoring case, 1 = one contains the other, `None` = unrelated.
fn name_match_rank(os_name: &str, device_description: &str) -> Option<u8> {
    let (a, b) = (
        os_name.trim().to_uppercase(),
        device_description.trim().to_uppercase(),
    );
    if a == b {
        Some(0)
    } else if a.contains(&b) || b.contains(&a) {
        Some(1)
    } else {
        None
    }
}

fn device_vendor(dev: &BackendDevice) -> GpuVendor {
    if dev.id.starts_with("CUDA") {
        GpuVendor::Nvidia
    } else if dev.id.starts_with("Metal") || dev.id.starts_with("MTL") {
        GpuVendor::Apple
    } else {
        GpuVendor::from_name(&dev.description)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GIB;

    /// `llama-bench --list-devices` on an M2 Max, build b12977.
    const APPLE: &str = "\
ggml_metal_device_init: recommendedMaxWorkingSetSize  = 83494.17 MB
Available devices:
  MTL0: Apple M2 Max (79626 MiB, 79625 MiB free)
  BLAS: Accelerate (0 MiB, 0 MiB free)
";

    #[test]
    fn skips_accelerators_without_memory() {
        let mut gpu = GpuInfo::new("Apple M2 Max", GpuVendor::Apple, 72 * GIB);
        gpu.unified_memory = true;
        let devices = parse_list_devices(APPLE);
        assert_eq!(devices.len(), 2, "the parser keeps every line");
        let gpus = reconcile(&[gpu], &devices);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].backend_device.as_deref(), Some("MTL0"));
        assert_eq!(gpus[0].vram_total_bytes, 79626 * MIB);
        assert!(gpus[0].unified_memory, "OS-side facts survive");
    }

    const DUAL_CUDA: &str = "\
ggml_cuda_init: found 2 CUDA devices:
Available devices:
  CUDA0: NVIDIA GeForce RTX 3090 Ti (24563 MiB, 23012 MiB free)
  CUDA1: NVIDIA GeForce RTX 5060 Ti (16310 MiB, 14900 MiB free)
";

    #[test]
    fn parses_list_devices_output() {
        let devices = parse_list_devices(DUAL_CUDA);
        assert_eq!(devices.len(), 2);
        assert_eq!(devices[0].id, "CUDA0");
        assert_eq!(devices[0].description, "NVIDIA GeForce RTX 3090 Ti");
        assert_eq!(devices[0].total_bytes, 24563 * MIB);
        assert_eq!(devices[1].free_bytes, 14900 * MIB);
    }

    #[test]
    fn reorders_os_gpus_into_llama_cpp_order() {
        // The OS lists the display card first; CUDA puts the faster card first.
        let mut display = GpuInfo::new("NVIDIA GeForce RTX 5060 Ti", GpuVendor::Nvidia, 16 * GIB);
        display.drives_display = true;
        let compute = GpuInfo::new("NVIDIA GeForce RTX 3090 Ti", GpuVendor::Nvidia, 24 * GIB);

        let gpus = reconcile(&[display, compute], &parse_list_devices(DUAL_CUDA));

        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 3090 Ti");
        assert_eq!(gpus[0].backend_device.as_deref(), Some("CUDA0"));
        assert!(!gpus[0].drives_display);
        assert_eq!(gpus[1].backend_device.as_deref(), Some("CUDA1"));
        assert!(
            gpus[1].drives_display,
            "display flag follows the matched card"
        );
    }

    #[test]
    fn identical_twins_are_told_apart_by_free_vram() {
        let mut display = GpuInfo::new("NVIDIA GeForce RTX 3090", GpuVendor::Nvidia, 24 * GIB);
        display.drives_display = true;
        display.vram_free_bytes = Some(20 * GIB);
        let mut idle = GpuInfo::new("NVIDIA GeForce RTX 3090", GpuVendor::Nvidia, 24 * GIB);
        idle.vram_free_bytes = Some(23 * GIB);
        let devices = parse_list_devices(
            "  CUDA0: NVIDIA GeForce RTX 3090 (24576 MiB, 23500 MiB free)\n\
               CUDA1: NVIDIA GeForce RTX 3090 (24576 MiB, 20400 MiB free)\n",
        );

        let gpus = reconcile(&[display, idle], &devices);

        assert!(!gpus[0].drives_display);
        assert!(gpus[1].drives_display);
    }

    #[test]
    fn metal_device_supplies_the_exact_working_set() {
        let mut m2 = GpuInfo::new("Apple M2 Max", GpuVendor::Apple, 72 * GIB);
        m2.unified_memory = true;
        let devices = parse_list_devices("  Metal: Apple M2 Max (73728 MiB, 73727 MiB free)\n");

        let gpus = reconcile(&[m2], &devices);

        assert_eq!(gpus.len(), 1);
        assert!(gpus[0].unified_memory);
        assert_eq!(gpus[0].vram_total_bytes, 73728 * MIB);
    }

    #[test]
    fn a_3090_is_not_mistaken_for_a_3090_ti() {
        let plain = GpuInfo::new("NVIDIA GeForce RTX 3090", GpuVendor::Nvidia, 24 * GIB);
        let ti = GpuInfo::new("NVIDIA GeForce RTX 3090 Ti", GpuVendor::Nvidia, 24 * GIB);
        let devices =
            parse_list_devices("  CUDA0: NVIDIA GeForce RTX 3090 Ti (24563 MiB, 23000 MiB free)\n");

        let gpus = reconcile(&[plain, ti], &devices);

        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 3090 Ti");
    }
}
