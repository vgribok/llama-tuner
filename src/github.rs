//! Fetches an official prebuilt llama.cpp release from GitHub.
//!
//! llama.cpp's release scheme (v1.x and later): the stable release is tagged
//! `vX.Y.Z` and carries only `nightly-tag.txt`, which names the build tag
//! (`bNNNNN`) whose assets hold the binaries. Build tags are marked
//! pre-release and appear several times a day. llama-tuner installs the stable
//! release's build by default.
//!
//! Every asset is checked against the SHA-256 digest GitHub publishes for it
//! before it is unpacked, and archive entries that would land outside the
//! install directory are refused. Builds install to
//! `~/.llama-tuner/bin/<build-tag>/`.

use std::fs::{self, File};
use std::io::{self, BufReader};
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};

use crate::download::{self, Expected};
use crate::hardware::{Arch, Backend, GpuVendor, HardwareProfile, Os};

const API: &str = "https://api.github.com/repos/ggml-org/llama.cpp";

/// Marker written into a finished install, recording what it came from.
const MARKER: &str = ".llama-tuner-install.json";

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Release {
    pub tag_name: String,
    #[serde(default)]
    pub prerelease: bool,
    pub assets: Vec<Asset>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct Asset {
    pub name: String,
    pub size: u64,
    /// `sha256:<hex>`, computed by GitHub when the asset was uploaded.
    pub digest: Option<String>,
    pub browser_download_url: String,
}

impl Asset {
    fn sha256(&self) -> Option<&str> {
        self.digest.as_deref()?.strip_prefix("sha256:")
    }
}

/// Which llama.cpp build to install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Channel {
    /// The build behind the latest stable `vX.Y.Z` release.
    Stable,
    /// The newest build tag, which may be hours old.
    Newest,
    /// A specific build tag, e.g. `b12977`.
    Build(String),
}

fn request(client: &Client, url: &str) -> reqwest::blocking::RequestBuilder {
    client
        .get(url)
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
}

/// Resolves `channel` to a release that has binaries attached.
pub fn resolve(client: &Client, channel: &Channel) -> Result<Release> {
    match channel {
        Channel::Build(tag) => release_by_tag(client, tag),
        Channel::Newest => {
            let releases: Vec<Release> = download::get_json(
                request(client, &format!("{API}/releases?per_page=20")),
                "llama.cpp releases",
            )?;
            releases
                .into_iter()
                .find(has_binaries)
                .context("no recent llama.cpp release has binaries attached")
        }
        Channel::Stable => {
            let latest: Release = download::get_json(
                request(client, &format!("{API}/releases/latest")),
                "latest llama.cpp release",
            )?;
            if has_binaries(&latest) {
                return Ok(latest);
            }
            let pointer = latest
                .assets
                .iter()
                .find(|a| a.name == "nightly-tag.txt")
                .with_context(|| {
                    format!(
                        "release {} has neither binaries nor nightly-tag.txt",
                        latest.tag_name
                    )
                })?;
            let text = request(client, &pointer.browser_download_url)
                .send()
                .and_then(|r| r.error_for_status())
                .and_then(|r| r.text())
                .context("reading nightly-tag.txt")?;
            let tag = text.trim();
            if !is_build_tag(tag) {
                bail!(
                    "nightly-tag.txt of {} names {tag:?}, not a build tag",
                    latest.tag_name
                );
            }
            release_by_tag(client, tag)
        }
    }
}

fn release_by_tag(client: &Client, tag: &str) -> Result<Release> {
    if !is_build_tag(tag) && !tag.starts_with('v') {
        bail!("{tag:?} is not a llama.cpp release tag (expected bNNNNN or vX.Y.Z)");
    }
    download::get_json(
        request(client, &format!("{API}/releases/tags/{tag}")),
        &format!("llama.cpp release {tag}"),
    )
}

fn is_build_tag(tag: &str) -> bool {
    tag.strip_prefix('b')
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

fn has_binaries(release: &Release) -> bool {
    release
        .assets
        .iter()
        .any(|a| a.name.starts_with("llama-") && a.name.contains("-bin-"))
}

// ---------------------------------------------------------------------------
// Asset selection
// ---------------------------------------------------------------------------

/// The archives to install for this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Selection<'a> {
    pub build: &'a Asset,
    /// The CUDA runtime DLLs that Windows CUDA builds need alongside.
    pub runtime: Option<&'a Asset>,
    /// The backend the build provides, which may differ from the profile's
    /// if the preferred build is unavailable.
    pub backend: Backend,
    pub notes: Vec<String>,
}

/// CUDA 13 needs an R580+ driver and a Turing-or-newer GPU (compute
/// capability 7.5). Older drivers or cards need the CUDA 12 build.
fn cuda13_supported(hw: &HardwareProfile) -> Option<bool> {
    let nvidia: Vec<_> = hw
        .gpus
        .iter()
        .filter(|g| g.vendor == GpuVendor::Nvidia)
        .collect();
    let mut known = true;
    let mut ok = true;
    for gpu in &nvidia {
        match (gpu.driver_version.as_deref(), gpu.compute_capability) {
            (Some(driver), Some(cc)) => {
                let major: u32 = driver
                    .split('.')
                    .next()
                    .and_then(|m| m.parse().ok())
                    .unwrap_or(0);
                ok &= major >= 580 && cc >= (7, 5);
            }
            _ => known = false,
        }
    }
    (known && !nvidia.is_empty()).then_some(ok)
}

/// Picks the archive(s) matching the OS, architecture and backend.
pub fn select_assets<'a>(release: &'a Release, hw: &HardwareProfile) -> Result<Selection<'a>> {
    let tag = &release.tag_name;
    let find = |name: &str| release.assets.iter().find(|a| a.name == name);
    let build = |suffix: &str| find(&format!("llama-{tag}-bin-{suffix}"));
    let mut notes = Vec::new();

    let single = |suffix: &str, backend: Backend| -> Result<Selection<'a>> {
        let asset = build(suffix)
            .with_context(|| format!("release {tag} has no llama-{tag}-bin-{suffix}"))?;
        Ok(Selection {
            build: asset,
            runtime: None,
            backend,
            notes: Vec::new(),
        })
    };

    match (hw.os, hw.arch) {
        (Os::Macos, Arch::Aarch64) => single("macos-arm64.tar.gz", Backend::Metal),
        (Os::Macos, Arch::X86_64) => single("macos-x64.tar.gz", Backend::Cpu),
        // AGENTS.md: CPU only on Windows ARM64, whatever GPU is present.
        (Os::Windows, Arch::Aarch64) => single("win-cpu-arm64.zip", Backend::Cpu),
        (Os::Windows, Arch::X86_64) => {
            if hw.backend == Backend::Cuda {
                // CUDA builds on offer, e.g. "12.4" and "13.5", newest first.
                let prefix = format!("llama-{tag}-bin-win-cuda-");
                let mut versions: Vec<(u32, u32)> = release
                    .assets
                    .iter()
                    .filter_map(|a| a.name.strip_prefix(&prefix)?.strip_suffix("-x64.zip"))
                    .filter_map(|v| {
                        let (major, minor) = v.split_once('.')?;
                        Some((major.parse().ok()?, minor.parse().ok()?))
                    })
                    .collect();
                versions.sort_unstable_by(|a, b| b.cmp(a));
                let allow_13 = match cuda13_supported(hw) {
                    Some(ok) => ok,
                    None => {
                        notes.push("Could not read the NVIDIA driver version or GPU compute capability; using the CUDA 12 build.".into());
                        false
                    }
                };
                let chosen = versions.iter().find(|(major, _)| *major < 13 || allow_13);
                if let Some(&(major, minor)) = chosen {
                    let ver = format!("{major}.{minor}");
                    let asset = build(&format!("win-cuda-{ver}-x64.zip")).expect("listed above");
                    let runtime = find(&format!("cudart-llama-bin-win-cuda-{ver}-x64.zip"))
                        .with_context(|| {
                            format!("release {tag} has no CUDA {ver} runtime archive")
                        })?;
                    if major < 13
                        && hw
                            .gpus
                            .iter()
                            .any(|g| g.compute_capability.is_some_and(|cc| cc >= (12, 0)))
                    {
                        notes.push(format!(
                            "An RTX 50-series GPU needs CUDA 12.8 or newer, but only the CUDA {ver} build fits this driver; update the NVIDIA driver to R580+ for CUDA 13."
                        ));
                    }
                    return Ok(Selection {
                        build: asset,
                        runtime: Some(runtime),
                        backend: Backend::Cuda,
                        notes,
                    });
                }
                notes.push(
                    "No CUDA build in this release suits the driver; falling back to Vulkan."
                        .into(),
                );
            }
            if matches!(hw.backend, Backend::Cuda | Backend::Vulkan) {
                let mut sel = single("win-vulkan-x64.zip", Backend::Vulkan)?;
                sel.notes = notes;
                return Ok(sel);
            }
            single("win-cpu-x64.zip", Backend::Cpu)
        }
        (os, arch) => bail!(
            "llama-tuner supports macOS and Windows; {}/{} is not supported",
            os.as_str(),
            arch.as_str()
        ),
    }
}

// ---------------------------------------------------------------------------
// Installation
// ---------------------------------------------------------------------------

/// A llama.cpp build on disk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Install {
    pub tag: String,
    pub dir: PathBuf,
    pub backend: Backend,
    /// Asset names and digests the install was built from.
    pub assets: Vec<(String, Option<String>)>,
}

impl Install {
    /// Path of a llama.cpp program, e.g. `llama-server` (`.exe` added on Windows).
    pub fn binary(&self, name: &str) -> PathBuf {
        self.dir
            .join(format!("{name}{}", std::env::consts::EXE_SUFFIX))
    }
}

/// Downloads, verifies and unpacks `selection` into `root/bin/<tag>/`,
/// unless an identical install is already there.
pub fn install(
    client: &Client,
    release: &Release,
    selection: &Selection,
    root: &Path,
) -> Result<Install> {
    let tag = &release.tag_name;
    let bin = root.join("bin");
    let dir = bin.join(tag);
    let assets: Vec<&Asset> = std::iter::once(selection.build)
        .chain(selection.runtime)
        .collect();
    let wanted = Install {
        tag: tag.clone(),
        dir: dir.clone(),
        backend: selection.backend,
        assets: assets
            .iter()
            .map(|a| (a.name.clone(), a.digest.clone()))
            .collect(),
    };

    if let Some(existing) = installed(&dir)
        && existing.assets == wanted.assets
    {
        return Ok(existing);
    }

    let downloads = root.join("downloads");
    let staging = bin.join(format!(".{tag}.staging"));
    if staging.exists() {
        fs::remove_dir_all(&staging).with_context(|| format!("clearing {}", staging.display()))?;
    }
    let target = staging.join("install");
    fs::create_dir_all(&target)?;

    for (i, asset) in assets.iter().enumerate() {
        let Some(sha) = asset.sha256() else {
            bail!(
                "{} has no published SHA-256 digest; refusing to install it unverified",
                asset.name
            );
        };
        let archive = downloads.join(&asset.name);
        if !archive.exists() || download::sha256_file(&archive)? != sha {
            download::download(
                client,
                &asset.browser_download_url,
                None,
                &archive,
                Expected {
                    sha256: Some(sha),
                    size: Some(asset.size),
                },
                &asset.name,
            )?;
        }
        let unpacked = staging.join(format!("archive-{i}"));
        if asset.name.ends_with(".zip") {
            extract_zip(&archive, &unpacked)?;
        } else if asset.name.ends_with(".tar.gz") {
            extract_tar_gz(&archive, &unpacked)?;
        } else {
            bail!("{}: unknown archive format", asset.name);
        }
        merge_into(&content_root(&unpacked)?, &target)?;
        fs::remove_file(&archive).ok(); // verified and unpacked; no need to keep it
    }

    fs::write(target.join(MARKER), serde_json::to_vec_pretty(&wanted)?)?;
    if dir.exists() {
        fs::remove_dir_all(&dir).with_context(|| format!("replacing {}", dir.display()))?;
    }
    fs::rename(&target, &dir)
        .with_context(|| format!("moving the build into {}", dir.display()))?;
    fs::remove_dir_all(&staging).ok();
    Ok(wanted)
}

/// The install recorded in `dir`, if it is complete.
pub fn installed(dir: &Path) -> Option<Install> {
    let bytes = fs::read(dir.join(MARKER)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// The newest complete install under `root/bin`, by build number.
pub fn newest_installed(root: &Path) -> Option<Install> {
    let entries = fs::read_dir(root.join("bin")).ok()?;
    entries
        .filter_map(|e| installed(&e.ok()?.path()))
        .max_by_key(|i| i.tag.trim_start_matches('b').parse::<u64>().unwrap_or(0))
}

/// Archives from GitHub wrap their files in one top-level folder (macOS) or
/// none (Windows). Returns the folder that holds the actual files.
fn content_root(dir: &Path) -> Result<PathBuf> {
    let entries: Vec<_> = fs::read_dir(dir)?.collect::<io::Result<_>>()?;
    match entries.as_slice() {
        [only] if only.file_type()?.is_dir() => Ok(only.path()),
        _ => Ok(dir.to_path_buf()),
    }
}

fn merge_into(from: &Path, to: &Path) -> Result<()> {
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let dest = to.join(entry.file_name());
        if dest.exists() {
            bail!("{} appears in two archives", dest.display());
        }
        fs::rename(entry.path(), &dest)?;
    }
    Ok(())
}

/// A relative path with only normal components: no `..`, no root, no drive.
fn is_safe_relative(path: &Path) -> bool {
    path.components()
        .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
}

fn extract_zip(archive: &Path, dest: &Path) -> Result<()> {
    let file = File::open(archive)?;
    let mut zip = zip::ZipArchive::new(BufReader::new(file))
        .with_context(|| format!("opening {}", archive.display()))?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        // `enclosed_name` returns `None` for absolute paths and `..` tricks ("zip slip").
        let Some(name) = entry.enclosed_name() else {
            bail!(
                "{}: unsafe entry name {:?}",
                archive.display(),
                entry.name()
            );
        };
        if entry.is_symlink() {
            bail!(
                "{}: unexpected symlink {}",
                archive.display(),
                name.display()
            );
        }
        let out = dest.join(&name);
        if entry.is_dir() {
            fs::create_dir_all(&out)?;
            continue;
        }
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut file = File::create(&out).with_context(|| format!("creating {}", out.display()))?;
        io::copy(&mut entry, &mut file)?;
    }
    Ok(())
}

fn extract_tar_gz(archive: &Path, dest: &Path) -> Result<()> {
    fs::create_dir_all(dest)?;
    let gz = flate2::read::GzDecoder::new(BufReader::new(File::open(archive)?));
    let mut tar = tar::Archive::new(gz);
    tar.set_preserve_permissions(true);
    for entry in tar.entries()? {
        let mut entry = entry?;
        let path = entry.path()?.into_owned();
        if !is_safe_relative(&path) {
            bail!(
                "{}: unsafe entry name {}",
                archive.display(),
                path.display()
            );
        }
        let kind = entry.header().entry_type();
        if kind.is_symlink() {
            // The macOS build links `libggml.dylib` → `libggml.1.dylib` and so
            // on. Only allow targets that stay beside the link.
            let target = entry.link_name()?.context("symlink without a target")?;
            if !is_safe_relative(&target) || target.components().count() != 1 {
                bail!(
                    "{}: symlink {} points outside the archive",
                    archive.display(),
                    path.display()
                );
            }
        } else if !(kind.is_file() || kind.is_dir()) {
            bail!(
                "{}: unsupported entry type for {}",
                archive.display(),
                path.display()
            );
        }
        // `unpack_in` also refuses to write outside `dest`, following symlinks.
        if !entry.unpack_in(dest)? {
            bail!(
                "{}: entry {} would escape the install folder",
                archive.display(),
                path.display()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{CpuInfo, GIB, GpuInfo, MemoryInfo, select_backend};

    /// Asset names from llama.cpp build b12977 (the build behind v1.1.1).
    fn release() -> Release {
        let names = [
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "cudart-llama-bin-win-cuda-13.5-arm64.zip",
            "cudart-llama-bin-win-cuda-13.5-x64.zip",
            "llama-b12977-bin-macos-arm64.tar.gz",
            "llama-b12977-bin-macos-x64.tar.gz",
            "llama-b12977-bin-ubuntu-x64.tar.gz",
            "llama-b12977-bin-win-cpu-arm64.zip",
            "llama-b12977-bin-win-cpu-x64.zip",
            "llama-b12977-bin-win-cuda-12.4-x64.zip",
            "llama-b12977-bin-win-cuda-13.5-arm64.zip",
            "llama-b12977-bin-win-cuda-13.5-x64.zip",
            "llama-b12977-bin-win-opencl-adreno-arm64.zip",
            "llama-b12977-bin-win-vulkan-arm64.zip",
            "llama-b12977-bin-win-vulkan-x64.zip",
        ];
        Release {
            tag_name: "b12977".into(),
            prerelease: true,
            assets: names
                .iter()
                .map(|n| Asset {
                    name: (*n).into(),
                    size: 1,
                    digest: Some(format!("sha256:{}", "0".repeat(64))),
                    browser_download_url: format!("https://example.invalid/{n}"),
                })
                .collect(),
        }
    }

    fn machine(os: Os, arch: Arch, gpus: Vec<GpuInfo>) -> HardwareProfile {
        HardwareProfile {
            backend: select_backend(os, arch, &gpus),
            os,
            arch,
            cpu: CpuInfo {
                brand: "cpu".into(),
                physical_cores: 8,
                performance_cores: 8,
                logical_cores: 16,
            },
            memory: MemoryInfo {
                total_bytes: 64 * GIB,
                available_bytes: 32 * GIB,
            },
            gpus,
            notes: Vec::new(),
        }
    }

    fn nvidia(name: &str, driver: &str, cc: (u32, u32)) -> GpuInfo {
        let mut gpu = GpuInfo::new(name, GpuVendor::Nvidia, 16 * GIB);
        gpu.driver_version = Some(driver.into());
        gpu.compute_capability = Some(cc);
        gpu
    }

    #[test]
    fn picks_the_build_for_each_platform() {
        let r = release();
        let pick = |hw: &HardwareProfile| select_assets(&r, hw).unwrap();

        let mac = pick(&machine(Os::Macos, Arch::Aarch64, vec![]));
        assert_eq!(mac.build.name, "llama-b12977-bin-macos-arm64.tar.gz");
        assert_eq!(mac.backend, Backend::Metal);

        // Windows ARM64 stays on the CPU build even with a GPU present.
        let arm = pick(&machine(
            Os::Windows,
            Arch::Aarch64,
            vec![nvidia("RTX", "581.57", (8, 6))],
        ));
        assert_eq!(arm.build.name, "llama-b12977-bin-win-cpu-arm64.zip");
        assert_eq!(arm.runtime, None);

        let amd = GpuInfo::new("AMD Radeon RX 7900 XTX", GpuVendor::Amd, 24 * GIB);
        assert_eq!(
            pick(&machine(Os::Windows, Arch::X86_64, vec![amd]))
                .build
                .name,
            "llama-b12977-bin-win-vulkan-x64.zip"
        );
        assert_eq!(
            pick(&machine(Os::Windows, Arch::X86_64, vec![])).build.name,
            "llama-b12977-bin-win-cpu-x64.zip"
        );
    }

    #[test]
    fn cuda_13_needs_a_new_driver_and_a_turing_or_newer_gpu() {
        let r = release();
        let pick = |gpus| select_assets(&r, &machine(Os::Windows, Arch::X86_64, gpus)).unwrap();

        let profile_b = pick(vec![
            nvidia("NVIDIA GeForce RTX 3090 Ti", "581.57", (8, 6)),
            nvidia("NVIDIA GeForce RTX 5060 Ti", "581.57", (12, 0)),
        ]);
        assert_eq!(
            profile_b.build.name,
            "llama-b12977-bin-win-cuda-13.5-x64.zip"
        );
        assert_eq!(
            profile_b.runtime.unwrap().name,
            "cudart-llama-bin-win-cuda-13.5-x64.zip"
        );

        let old_driver = pick(vec![nvidia("NVIDIA GeForce RTX 3090", "566.36", (8, 6))]);
        assert_eq!(
            old_driver.build.name,
            "llama-b12977-bin-win-cuda-12.4-x64.zip"
        );

        let pascal = pick(vec![nvidia("NVIDIA GeForce GTX 1080 Ti", "581.57", (6, 1))]);
        assert_eq!(pascal.build.name, "llama-b12977-bin-win-cuda-12.4-x64.zip");

        let unknown = pick(vec![GpuInfo::new(
            "NVIDIA GeForce RTX 4090",
            GpuVendor::Nvidia,
            24 * GIB,
        )]);
        assert_eq!(unknown.build.name, "llama-b12977-bin-win-cuda-12.4-x64.zip");
        assert!(!unknown.notes.is_empty());
    }

    #[test]
    fn build_tags_are_validated() {
        assert!(is_build_tag("b12977"));
        assert!(!is_build_tag("b"));
        assert!(!is_build_tag("b12977/../x"));
        assert!(!is_build_tag("v1.1.1"));
    }

    #[test]
    fn unsafe_paths_are_rejected() {
        assert!(is_safe_relative(Path::new("llama-b1/libggml.dylib")));
        assert!(!is_safe_relative(Path::new("../evil")));
        assert!(!is_safe_relative(Path::new("/etc/passwd")));
        assert!(!is_safe_relative(Path::new("a/../../b")));
    }

    /// Unpacks real release archives: `LLAMA_TUNER_TEST_ARCHIVES` names a
    /// folder holding `llama-*-bin-macos-arm64.tar.gz` and/or
    /// `llama-*-bin-win-cpu-x64.zip` downloaded from GitHub.
    #[test]
    #[ignore = "needs LLAMA_TUNER_TEST_ARCHIVES"]
    fn unpacks_real_release_archives() {
        let src = PathBuf::from(
            std::env::var_os("LLAMA_TUNER_TEST_ARCHIVES").expect("set LLAMA_TUNER_TEST_ARCHIVES"),
        );
        let out = std::env::temp_dir().join(format!("llama-tuner-real-{}", std::process::id()));
        let _ = fs::remove_dir_all(&out);
        let mut checked = 0;
        for entry in fs::read_dir(&src).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let dest = out.join(&name);
            let exe = if name.ends_with(".zip") {
                extract_zip(&path, &dest).unwrap();
                "llama-server.exe"
            } else if name.ends_with(".tar.gz") {
                extract_tar_gz(&path, &dest).unwrap();
                "llama-server"
            } else {
                continue;
            };
            let root = content_root(&dest).unwrap();
            for program in [
                exe,
                &exe.replace("server", "bench"),
                &exe.replace("server", "fit-params"),
            ] {
                assert!(
                    root.join(program).is_file(),
                    "{name}: {program} missing from {}",
                    root.display()
                );
            }
            checked += 1;
        }
        assert!(checked > 0, "no archives in {}", src.display());
        fs::remove_dir_all(&out).unwrap();
    }

    #[test]
    fn extracts_a_tarball_with_relative_symlinks_and_rejects_escapes() {
        let dir = std::env::temp_dir().join(format!("llama-tuner-tar-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let build = |entries: &[(&str, Option<&str>)]| -> PathBuf {
            let path = dir.join(format!("t{}.tar.gz", entries.len()));
            let gz = flate2::write::GzEncoder::new(
                File::create(&path).unwrap(),
                flate2::Compression::fast(),
            );
            let mut tar = tar::Builder::new(gz);
            for (name, link) in entries {
                let mut header = tar::Header::new_gnu();
                match link {
                    Some(target) => {
                        header.set_entry_type(tar::EntryType::Symlink);
                        header.set_size(0);
                        tar.append_link(&mut header, name, target).unwrap();
                    }
                    None => {
                        header.set_size(2);
                        header.set_mode(0o755);
                        tar.append_data(&mut header, name, &b"hi"[..]).unwrap();
                    }
                }
            }
            tar.into_inner().unwrap().finish().unwrap();
            path
        };

        let good = build(&[
            ("llama-b1/libggml.1.dylib", None),
            ("llama-b1/libggml.dylib", Some("libggml.1.dylib")),
        ]);
        let out = dir.join("good");
        extract_tar_gz(&good, &out).unwrap();
        let root = content_root(&out).unwrap();
        assert!(root.ends_with("llama-b1"));
        assert_eq!(fs::read(root.join("libggml.dylib")).unwrap(), b"hi");

        let bad = build(&[
            ("llama-b1/a", None),
            ("llama-b1/b", None),
            ("llama-b1/link", Some("../../outside")),
        ]);
        assert!(extract_tar_gz(&bad, &dir.join("bad")).is_err());
        fs::remove_dir_all(&dir).unwrap();
    }
}
