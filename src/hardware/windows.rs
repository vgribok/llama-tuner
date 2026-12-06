//! Windows probe (x64 and ARM64).
//!
//! * DXGI lists every hardware display adapter, with its PCI vendor ID,
//!   dedicated VRAM, and whether a monitor is attached. That beats WMI's
//!   `Win32_VideoController.AdapterRAM`, a 32-bit field that tops out at 4 GiB.
//!   DXGI also reports the OS's current VRAM budget for each adapter, which
//!   drops as the desktop and other apps take VRAM, for every GPU vendor.
//! * `nvidia-smi` replaces those figures with the driver's own for NVIDIA cards.
//!
//! * `IsWow64Process2` reports the architecture Windows itself runs on, which
//!   differs from this program's when the x64 build runs under emulation on
//!   an ARM64 PC.
//!
//! DXGI is a system DLL and `nvidia-smi` ships with the NVIDIA driver, so this
//! needs no PowerShell or other runtime.

use std::path::PathBuf;
use std::process::Command;

use ::windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND,
    DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter1, IDXGIAdapter3,
    IDXGIFactory1,
};
use ::windows::Win32::System::SystemInformation::{
    IMAGE_FILE_MACHINE, IMAGE_FILE_MACHINE_AMD64, IMAGE_FILE_MACHINE_ARM64,
};
use ::windows::Win32::System::Threading::{GetCurrentProcess, IsWow64Process2};
use ::windows::core::Interface;
use anyhow::{Context, Result, bail};

use super::{Arch, GpuInfo, GpuVendor, HardwareProfile, merge_nvidia_smi, parse_nvidia_smi_csv};

pub fn probe(profile: &mut HardwareProfile) {
    // llama.cpp must be the native build: the x64 build under emulation ran
    // a 12B model at 4.4 tok/s generation and 6 tok/s prefill on a
    // Snapdragon X Elite: prefill barely faster than generation, where it
    // normally runs several times faster.
    if let Some(native) = native_arch()
        && native != profile.arch
    {
        profile.notes.push(format!(
            "This is the {} build of llama-tuner, running under emulation on an {} PC. It uses the native {} build of llama.cpp anyway; the llama-tuner download for this PC runs natively too.",
            profile.arch.as_str(),
            native.as_str(),
            native.as_str()
        ));
        profile.arch = native;
    }

    let mut gpus = match dxgi_adapters() {
        Ok(gpus) => gpus,
        Err(err) => {
            profile
                .notes
                .push(format!("DXGI adapter enumeration failed: {err}"));
            Vec::new()
        }
    };

    match nvidia_smi() {
        Ok(readings) => merge_nvidia_smi(&mut gpus, readings),
        // Only worth reporting when DXGI actually saw an NVIDIA card.
        Err(err) if gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia) => profile.notes.push(
            format!("nvidia-smi failed ({err:#}); using DXGI memory figures"),
        ),
        Err(_) => {}
    }

    profile.gpus = gpus;
}

/// The architecture Windows runs on. An x64 program on an ARM64 PC runs
/// under emulation, where CPUID and the program's own build target both say
/// x64; `IsWow64Process2` still reports the native machine. For an emulated
/// x64 process it returns process machine `UNKNOWN` (x64 emulation is not
/// WOW64) and native machine `ARM64` (Microsoft Q&A 518344, "Tell if process
/// architecture is ARM64 (x64 compatible) or x64", test output on Windows 11).
fn native_arch() -> Option<Arch> {
    let mut process = IMAGE_FILE_MACHINE::default();
    let mut native = IMAGE_FILE_MACHINE::default();
    // SAFETY: both pointers are to live locals of the type the call writes.
    // `GetCurrentProcess` returns a pseudo-handle, which needs no closing.
    unsafe { IsWow64Process2(GetCurrentProcess(), &mut process, Some(&mut native)) }.ok()?;
    if native == IMAGE_FILE_MACHINE_ARM64 {
        Some(Arch::Aarch64)
    } else if native == IMAGE_FILE_MACHINE_AMD64 {
        Some(Arch::X86_64)
    } else {
        None
    }
}

fn dxgi_adapters() -> ::windows::core::Result<Vec<GpuInfo>> {
    // SAFETY: DXGI calls are COM calls across FFI, so the `windows` crate
    // marks them `unsafe`. We pass no raw pointers of our own, and the crate's
    // interface wrappers handle COM reference counting.
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1()? };
    let mut gpus = Vec::new();

    for index in 0u32.. {
        let adapter = match unsafe { factory.EnumAdapters1(index) } {
            Ok(adapter) => adapter,
            Err(err) if err.code() == DXGI_ERROR_NOT_FOUND => break, // end of list
            Err(err) => return Err(err),
        };
        let desc = unsafe { adapter.GetDesc1()? };

        // Skip the "Microsoft Basic Render Driver" software rasterizer.
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0 {
            continue;
        }

        // `Description` is a fixed, NUL-padded UTF-16 array.
        let len = desc
            .Description
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(desc.Description.len());
        let name = String::from_utf16_lossy(&desc.Description[..len])
            .trim()
            .to_owned();
        let vendor = GpuVendor::from_pci_vendor_id(desc.VendorId)
            .unwrap_or_else(|| GpuVendor::from_name(&name));

        let mut gpu = GpuInfo::new(name, vendor, desc.DedicatedVideoMemory as u64);
        // An adapter with at least one output has a monitor attached.
        gpu.drives_display = unsafe { adapter.EnumOutputs(0) }.is_ok();
        gpu.vram_free_bytes = local_memory_budget(&adapter);
        gpus.push(gpu);
    }
    Ok(gpus)
}

/// VRAM this process could still use on `adapter`: the OS budget (total minus
/// what other processes hold, less a little OS headroom) minus our own use.
/// Needs `IDXGIAdapter3` (Windows 10 and later); `None` if unavailable.
fn local_memory_budget(adapter: &IDXGIAdapter1) -> Option<u64> {
    // `cast` is COM's QueryInterface: it asks the object for a newer interface.
    let adapter3: IDXGIAdapter3 = adapter.cast().ok()?;
    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
    // SAFETY: `info` is a live, writable struct of exactly the type DXGI fills in.
    unsafe { adapter3.QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info) }.ok()?;
    Some(info.Budget.saturating_sub(info.CurrentUsage))
}

fn nvidia_smi() -> Result<Vec<GpuInfo>> {
    // `compute_cap` needs driver 510 or newer; older drivers reject the
    // whole query, so retry without the extra fields.
    const FULL: &str = "--query-gpu=index,name,memory.total,memory.free,driver_version,compute_cap";
    const BASIC: &str = "--query-gpu=index,name,memory.total,memory.free";
    let run = |query: &str| {
        Command::new(nvidia_smi_path())
            .args([query, "--format=csv,noheader,nounits"])
            .output()
            .context("running nvidia-smi")
    };
    let mut out = run(FULL)?;
    if !out.status.success() {
        out = run(BASIC)?;
    }
    if !out.status.success() {
        bail!("nvidia-smi exited with {}", out.status);
    }
    Ok(parse_nvidia_smi_csv(&String::from_utf8_lossy(&out.stdout)))
}

/// Current (DCH) NVIDIA drivers install `nvidia-smi.exe` into System32. Use
/// that absolute path when present instead of trusting a PATH search.
fn nvidia_smi_path() -> PathBuf {
    let system32 = std::env::var_os("SystemRoot")
        .map(|root| PathBuf::from(root).join("System32").join("nvidia-smi.exe"));
    match system32 {
        Some(path) if path.is_file() => path,
        _ => PathBuf::from("nvidia-smi"),
    }
}
