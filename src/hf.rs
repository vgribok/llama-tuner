//! Hugging Face Hub: lists a model repository, reads GGUF headers remotely,
//! and downloads files into the shared Hugging Face cache.
//!
//! The cache layout is the one `huggingface_hub` and llama.cpp's `-hf` use,
//! so a model fetched by any of them is reused by the others:
//!
//! ```text
//! <hub cache>/models--<org>--<name>/
//!     blobs/<sha256>                      file contents, named by hash
//!     snapshots/<commit>/<path in repo>   relative symlink to the blob
//!     refs/main                           commit that "main" pointed to
//! ```
//!
//! A token (`HF_TOKEN`, or the file `hf auth login` writes) is only needed for
//! gated or private repositories. It is read, never written, and only sent to
//! `huggingface.co`: reqwest drops it when a download redirects to the CDN.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, bail};
use reqwest::StatusCode;
use reqwest::blocking::Client;
use serde::Deserialize;

use crate::download::{self, Expected, RangeReader};
use crate::gguf::quant_label_from_path;
use crate::gguf::reader::{self, GgufModel, split_shard_name};
use crate::paths;

const HUB: &str = "https://huggingface.co";

/// The access token, if the user has one: `$HF_TOKEN`, else the token file.
pub fn token() -> Option<String> {
    let from_env = std::env::var("HF_TOKEN").ok();
    let from_file = || fs::read_to_string(paths::hf_token_file().ok()?).ok();
    from_env
        .or_else(from_file)
        .map(|t| t.trim().to_owned())
        .filter(|t| !t.is_empty())
}

/// Checks a repository id such as `unsloth/Qwen4-35B-A3B-GGUF` against the
/// Hub's naming rules. The id becomes part of URLs and cache folder names,
/// so anything else is refused.
pub fn validate_repo_id(id: &str) -> Result<()> {
    let ok_part = |p: &str| {
        (1..=96).contains(&p.len())
            && p.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
            && !p.starts_with(['-', '.'])
            && !p.ends_with(['-', '.'])
            // "--" separates the parts of cache folder names.
            && !p.contains("--")
            && !p.contains("..")
    };
    match id.split_once('/') {
        Some((org, name)) if ok_part(org) && ok_part(name) => Ok(()),
        _ => bail!("{id:?} is not a Hugging Face model id (expected ORG/NAME)"),
    }
}

/// A branch, tag or commit: letters, digits, `.`, `_` and `-` only.
fn validate_revision(rev: &str) -> Result<()> {
    if rev.is_empty()
        || rev.contains("..")
        || !rev
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        bail!("{rev:?} is not a supported revision (use a branch name or commit hash)");
    }
    Ok(())
}

fn is_commit_hash(rev: &str) -> bool {
    rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit())
}

/// A repository path is only ever used relative to a snapshot folder.
fn is_safe_repo_path(path: &str) -> bool {
    !path.is_empty()
        && !path.contains('\\')
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)))
}

/// Percent-encodes a repository path for a URL, keeping `/` separators.
fn encode_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for b in path.bytes() {
        if b.is_ascii_alphanumeric() || b"-_.~/".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// One file in a repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoFile {
    pub path: String,
    pub size: u64,
    /// SHA-256 of the contents, published for files stored in LFS (all GGUFs).
    pub sha256: Option<String>,
}

/// A repository listing, pinned to one commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Repo {
    pub id: String,
    /// What the user asked for, e.g. `main`.
    pub revision: String,
    /// The commit `revision` resolved to; downloads use it so a push to the
    /// repository mid-download cannot mix files from two versions.
    pub commit: String,
    pub gated: bool,
    pub files: Vec<RepoFile>,
}

impl Repo {
    pub fn url(&self, file: &RepoFile) -> String {
        format!(
            "{HUB}/{}/resolve/{}/{}",
            self.id,
            self.commit,
            encode_path(&file.path)
        )
    }
}

#[derive(Deserialize)]
struct ApiModel {
    sha: String,
    /// `false`, or `"auto"` / `"manual"` for gated repositories.
    #[serde(default)]
    gated: serde_json::Value,
    #[serde(default)]
    siblings: Vec<ApiSibling>,
}

#[derive(Deserialize)]
struct ApiSibling {
    rfilename: String,
    size: Option<u64>,
    lfs: Option<ApiLfs>,
}

#[derive(Deserialize)]
struct ApiLfs {
    sha256: String,
    size: u64,
}

/// Lists `id` at `revision` with sizes and hashes, in one API call.
pub fn fetch_repo(client: &Client, id: &str, revision: &str, token: Option<&str>) -> Result<Repo> {
    validate_repo_id(id)?;
    validate_revision(revision)?;
    let url = format!("{HUB}/api/models/{id}/revision/{revision}?blobs=true");
    let response = download::get(client, &url, token)
        .send()
        .with_context(|| format!("listing {id}"))?;
    match response.status() {
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => bail!(
            "{id} is gated or private: accept its terms on huggingface.co, then set HF_TOKEN (or run `hf auth login`)"
        ),
        StatusCode::NOT_FOUND => bail!("{id} (revision {revision}) was not found on Hugging Face"),
        status if !status.is_success() => bail!("listing {id}: HTTP {status}"),
        _ => {}
    }
    let api: ApiModel = response
        .json()
        .with_context(|| format!("parsing the listing of {id}"))?;
    if !is_commit_hash(&api.sha) {
        bail!("{id}: the Hub returned {:?} as the commit", api.sha);
    }
    let files = api
        .siblings
        .into_iter()
        .filter(|s| is_safe_repo_path(&s.rfilename))
        .map(|s| RepoFile {
            size: s.lfs.as_ref().map(|l| l.size).or(s.size).unwrap_or(0),
            sha256: s.lfs.map(|l| l.sha256.to_ascii_lowercase()),
            path: s.rfilename,
        })
        .collect();
    Ok(Repo {
        id: id.to_owned(),
        revision: revision.to_owned(),
        commit: api.sha,
        gated: !matches!(
            api.gated,
            serde_json::Value::Bool(false) | serde_json::Value::Null
        ),
        files,
    })
}

// ---------------------------------------------------------------------------
// What the GGUF files in a repository are
// ---------------------------------------------------------------------------

/// One quantization of the model: one file, or every shard of a split model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Quant {
    /// E.g. `UD-Q4_K_XL`.
    pub label: String,
    /// In shard order.
    pub shards: Vec<RepoFile>,
}

impl Quant {
    pub fn bytes(&self) -> u64 {
        self.shards.iter().map(|f| f.size).sum()
    }
}

/// The quants of a repository worth planning. `only` (from `--quant`)
/// picks one by label, ignoring case, whatever it is. Otherwise all of
/// them, except 16- and 32-bit files when the repository has a Q8_0: those
/// are no better than Q8_0 and twice its size or more.
pub fn plannable_quants(quants: &[Quant], only: Option<&str>) -> Vec<Quant> {
    let has_q8 = quants.iter().any(|q| q.label.eq_ignore_ascii_case("Q8_0"));
    let full_precision = |q: &Quant| {
        matches!(
            q.label.to_ascii_uppercase().as_str(),
            "F16" | "BF16" | "F32"
        )
    };
    quants
        .iter()
        .filter(|q| match only {
            Some(label) => q.label.eq_ignore_ascii_case(label),
            None => !(has_q8 && full_precision(q)),
        })
        .cloned()
        .collect()
}

/// The GGUF files of a repository, sorted into their roles.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RepoGgufs {
    /// Smallest first.
    pub quants: Vec<Quant>,
    /// Vision projectors, loaded with `--mmproj`.
    pub mmproj: Vec<RepoFile>,
    /// Stand-alone multi-token-prediction draft heads, loaded with `-md`.
    pub mtp: Vec<RepoFile>,
    /// GGUF files that are not quants of the repository's model: draft
    /// models, importance matrices and the like. Listed, never planned.
    pub other: Vec<RepoFile>,
}

/// A file name without its quant label and shard suffix, lowercased:
/// `Inkling-2-Mini-UD-Q4_K_M` → `inkling-2-mini`. Quants of one model share
/// it; a draft model (`dspark-Inkling-2-Mini-Q8_0`) or an importance matrix
/// (`imatrix_unsloth`, no label at all) does not.
fn model_part(stem: &str, label: &str) -> String {
    let lower = stem.to_ascii_lowercase();
    match lower.rfind(&label.to_ascii_lowercase()) {
        Some(at) => lower[..at].trim_end_matches(['-', '.', '_']).to_owned(),
        None => lower,
    }
}

fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// `(shard index, shard count, file)`.
type Shard = (u64, u64, RepoFile);

pub fn classify(repo: &Repo) -> RepoGgufs {
    let mut out = RepoGgufs::default();
    // Key: (folder, name without shard suffix) → shards by index.
    let mut groups: BTreeMap<(String, String), Vec<Shard>> = BTreeMap::new();
    for file in repo.files.iter().filter(|f| f.path.ends_with(".gguf")) {
        let name = file_name(&file.path);
        let lower = name.to_ascii_lowercase();
        let in_mtp_folder = file
            .path
            .split('/')
            .rev()
            .skip(1)
            .any(|d| d.eq_ignore_ascii_case("mtp"));
        if lower.starts_with("mmproj") {
            out.mmproj.push(file.clone());
            continue;
        }
        if lower.starts_with("mtp-") || in_mtp_folder {
            out.mtp.push(file.clone());
            continue;
        }
        let dir = file.path[..file.path.len() - name.len()].to_owned();
        let (stem, index, count) = match split_shard_name(name) {
            Some((prefix, index, count)) => (prefix.to_owned(), index, count),
            None => (name.trim_end_matches(".gguf").to_owned(), 1, 1),
        };
        groups
            .entry((dir, stem))
            .or_default()
            .push((index, count, file.clone()));
    }
    // (model part of the name, quant)
    let mut found: Vec<(String, Quant)> = Vec::new();
    for ((_, stem), mut shards) in groups {
        shards.sort_by_key(|(index, _, _)| *index);
        let count = shards[0].1;
        // Keep only complete sets: shards 1..=count, each claiming the same count.
        let complete = shards.len() as u64 == count
            && shards
                .iter()
                .enumerate()
                .all(|(i, (index, c, _))| *index == i as u64 + 1 && *c == count);
        if !complete {
            continue;
        }
        let first = &shards[0].2.path;
        let label = quant_label_from_path(Path::new(file_name(first))).unwrap_or(stem.clone());
        let part = model_part(&stem, &label);
        found.push((
            part,
            Quant {
                label,
                shards: shards.into_iter().map(|(_, _, f)| f).collect(),
            },
        ));
    }
    // The model's own quants are the files that share the most common name
    // apart from the label; ties go to the larger files, since a draft
    // model is much smaller than the model it drafts for.
    let mut parts: BTreeMap<&str, (usize, u64)> = BTreeMap::new();
    for (part, quant) in &found {
        let entry = parts.entry(part.as_str()).or_default();
        entry.0 += 1;
        entry.1 += quant.bytes();
    }
    let main_part = parts
        .iter()
        // The closure gets `&(&str, &(usize, u64))`; copying the tuple out
        // gives a key `max_by_key` can compare.
        .max_by_key(|entry| *entry.1)
        .map(|(part, _)| (*part).to_owned());
    for (part, quant) in found {
        if Some(&part) == main_part.as_ref() {
            out.quants.push(quant);
        } else {
            out.other.extend(quant.shards);
        }
    }
    // Some repos hold the same quant twice (e.g. a re-upload into a folder
    // named after it), which would make `--quant` ambiguous. Keep one per
    // label: the copy in a folder named after the quant, as Unsloth lays
    // repos out, then the one in fewer shards.
    let in_own_folder = |q: &Quant| {
        let path = &q.shards[0].path;
        let dir = &path[..path.len() - file_name(path).len()];
        dir.trim_end_matches('/')
            .rsplit('/')
            .next()
            .is_some_and(|d| d.eq_ignore_ascii_case(&q.label))
    };
    out.quants.sort_by_cached_key(|q| {
        (
            q.label.to_ascii_uppercase(),
            !in_own_folder(q),
            q.shards.len(),
        )
    });
    out.quants
        .dedup_by(|later, kept| later.label.eq_ignore_ascii_case(&kept.label));
    out.quants.sort_by_key(Quant::bytes);
    out
}

/// The projector to use: F16 runs on every backend; BF16 and F32 are as
/// accurate but slower or larger on some; Q8_0 trades a little accuracy.
pub fn pick_mmproj(files: &[RepoFile]) -> Option<&RepoFile> {
    let rank = |f: &RepoFile| {
        let name = file_name(&f.path).to_ascii_uppercase();
        ["F16", "BF16", "F32", "Q8_0"]
            .iter()
            .position(|q| name.contains(&format!("-{q}.")) || name.contains(&format!("-{q}-")))
            .unwrap_or(usize::MAX)
    };
    files.iter().min_by_key(|f| (rank(f), f.size))
}

/// The draft head to use: Q8_0 if offered (draft quality matters more than
/// its small size), else the largest.
pub fn pick_mtp(files: &[RepoFile]) -> Option<&RepoFile> {
    files
        .iter()
        .find(|f| f.path.to_ascii_uppercase().contains("Q8_0"))
        .or_else(|| files.iter().max_by_key(|f| f.size))
}

// ---------------------------------------------------------------------------
// Remote headers
// ---------------------------------------------------------------------------

/// Reads the headers of every shard of `quant` over HTTP range requests,
/// fetching a few megabytes rather than the whole model.
pub fn read_remote_model(
    client: &Client,
    repo: &Repo,
    quant: &Quant,
    token: Option<&str>,
) -> Result<GgufModel> {
    let mut headers = Vec::with_capacity(quant.shards.len());
    for shard in &quant.shards {
        let header = reader::parse(RangeReader::new(client, repo.url(shard), token))
            .with_context(|| format!("reading the GGUF header of {}/{}", repo.id, shard.path))?;
        headers.push(header);
    }
    GgufModel::assemble(
        quant
            .shards
            .iter()
            .map(|f| PathBuf::from(&f.path))
            .collect(),
        headers,
        quant.bytes(),
    )
}

/// Reads the headers of several quants at once, a few requests in flight at
/// a time. Results come back in the order of `quants`.
pub fn read_remote_models(
    client: &Client,
    repo: &Repo,
    quants: &[Quant],
    token: Option<&str>,
) -> Vec<Result<GgufModel>> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const WORKERS: usize = 6;
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<Result<GgufModel>>>> =
        Mutex::new((0..quants.len()).map(|_| None).collect());
    // `thread::scope` lets the workers borrow `client`, `repo` and `quants`:
    // every thread is joined before the scope returns, so the borrows
    // cannot outlive the data.
    std::thread::scope(|scope| {
        for _ in 0..WORKERS.min(quants.len()) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(quant) = quants.get(i) else { break };
                    let result = read_remote_model(client, repo, quant, token);
                    results
                        .lock()
                        .expect("no worker panics while holding the lock")[i] = Some(result);
                }
            });
        }
    });
    results
        .into_inner()
        .expect("workers are done")
        .into_iter()
        .map(|r| r.expect("every index was processed"))
        .collect()
}

// ---------------------------------------------------------------------------
// The local cache
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Cache {
    pub root: PathBuf,
}

impl Cache {
    pub fn open() -> Result<Self> {
        Ok(Self {
            root: paths::hf_hub_cache()?,
        })
    }

    fn repo_dir(&self, id: &str) -> PathBuf {
        self.root.join(format!("models--{}", id.replace('/', "--")))
    }

    fn snapshot_path(&self, id: &str, commit: &str, path: &str) -> PathBuf {
        let mut out = self.repo_dir(id).join("snapshots").join(commit);
        out.extend(path.split('/'));
        out
    }

    /// The commit a branch pointed to when it was last downloaded.
    pub fn cached_commit(&self, id: &str, revision: &str) -> Option<String> {
        if is_commit_hash(revision) {
            return Some(revision.to_owned());
        }
        let text = fs::read_to_string(self.repo_dir(id).join("refs").join(revision)).ok()?;
        Some(text.trim().to_owned()).filter(|c| is_commit_hash(c))
    }

    /// The local copy of `file`, if it is complete. `fs::metadata` follows
    /// the snapshot symlink to the blob.
    pub fn cached(&self, repo: &Repo, file: &RepoFile) -> Option<PathBuf> {
        let path = self.snapshot_path(&repo.id, &repo.commit, &file.path);
        let meta = fs::metadata(&path).ok()?;
        (meta.is_file() && meta.len() == file.size).then_some(path)
    }

    /// Downloads `file` unless it is cached, verifying its SHA-256, and
    /// returns its snapshot path.
    pub fn download(
        &self,
        client: &Client,
        repo: &Repo,
        file: &RepoFile,
        token: Option<&str>,
    ) -> Result<PathBuf> {
        if let Some(path) = self.cached(repo, file) {
            return Ok(path);
        }
        let Some(sha) = file.sha256.as_deref() else {
            bail!(
                "{}/{} has no published SHA-256; refusing to download it unverified",
                repo.id,
                file.path
            );
        };
        if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("{}/{}: malformed SHA-256 {sha:?}", repo.id, file.path);
        }
        let dir = self.repo_dir(&repo.id);
        let blob = dir.join("blobs").join(sha);
        if fs::metadata(&blob).map(|m| m.len()).ok() != Some(file.size) {
            download::download(
                client,
                &repo.url(file),
                token,
                &blob,
                Expected {
                    sha256: Some(sha),
                    size: Some(file.size),
                },
                file_name(&file.path),
            )?;
        }

        let link = self.snapshot_path(&repo.id, &repo.commit, &file.path);
        fs::create_dir_all(link.parent().expect("snapshot paths have a parent"))?;
        if fs::symlink_metadata(&link).is_ok() {
            fs::remove_file(&link)?; // a broken or stale link
        }
        // From snapshots/<commit>/<dirs…>/ back up to the repository folder.
        let depth = file.path.split('/').count() + 1;
        let target: PathBuf = std::iter::repeat_n("..", depth)
            .collect::<PathBuf>()
            .join("blobs")
            .join(sha);
        if symlink_file(&target, &link).is_err() {
            // Windows without Developer Mode cannot make symlinks; like
            // huggingface_hub, keep the file in the snapshot instead.
            fs::rename(&blob, &link)
                .with_context(|| format!("moving {} into the snapshot", blob.display()))?;
        }

        if repo.revision != repo.commit {
            let refs = dir.join("refs");
            fs::create_dir_all(&refs)?;
            fs::write(refs.join(&repo.revision), &repo.commit)?;
        }
        Ok(link)
    }

    /// Every GGUF file in the cache, as `(repo id, snapshot path)`.
    pub fn local_ggufs(&self) -> Vec<(String, PathBuf)> {
        let mut out = Vec::new();
        let Ok(repos) = fs::read_dir(&self.root) else {
            return out;
        };
        for repo in repos.flatten() {
            let name = repo.file_name().to_string_lossy().into_owned();
            let Some(id) = name
                .strip_prefix("models--")
                .map(|n| n.replacen("--", "/", 1))
            else {
                continue;
            };
            let mut stack = vec![repo.path().join("snapshots")];
            while let Some(dir) = stack.pop() {
                for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        stack.push(path);
                    } else if path.extension().is_some_and(|e| e == "gguf") && path.is_file() {
                        out.push((id.clone(), path));
                    }
                }
            }
        }
        out.sort();
        out
    }
}

#[cfg(unix)]
fn symlink_file(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

#[cfg(windows)]
fn symlink_file(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::windows::fs::symlink_file(target, link)
}

#[cfg(not(any(unix, windows)))]
fn symlink_file(_target: &Path, _link: &Path) -> std::io::Result<()> {
    Err(std::io::Error::other("symlinks are not supported"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(path: &str, size: u64) -> RepoFile {
        RepoFile {
            path: path.into(),
            size,
            sha256: Some("ab".repeat(32)),
        }
    }

    /// The layout of unsloth/Qwen4-35B-A3B-GGUF (sizes shortened).
    fn qwen4_repo() -> Repo {
        Repo {
            id: "unsloth/Qwen4-35B-A3B-GGUF".into(),
            revision: "main".into(),
            commit: "85a51187d937d87d799be9a10fa30732ee31432c".into(),
            gated: false,
            files: vec![
                file("README.md", 10),
                file("mmproj-BF16.gguf", 900),
                file("mmproj-F16.gguf", 900),
                file("mmproj-F32.gguf", 1800),
                file("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", 50),
                file(
                    "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
                    300,
                ),
                file(
                    "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
                    60,
                ),
                file("Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf", 40),
                file("Q4_K_M/Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf", 200),
                // An incomplete upload: one of three shards.
                file("Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf", 400),
                file("Qwen4-35B-A3B-IQ3_M.gguf", 150),
            ],
        }
    }

    #[test]
    fn sorts_repository_files_into_roles() {
        let ggufs = classify(&qwen4_repo());
        let labels: Vec<_> = ggufs.quants.iter().map(|q| q.label.as_str()).collect();
        assert_eq!(labels, ["IQ3_M", "Q4_K_M", "UD-Q6_K_XL"]);
        let q4 = &ggufs.quants[1];
        assert_eq!(q4.bytes(), 240);
        assert!(q4.shards[0].path.ends_with("00001-of-00002.gguf"));
        assert_eq!(pick_mmproj(&ggufs.mmproj).unwrap().path, "mmproj-F16.gguf");
        assert_eq!(
            pick_mtp(&ggufs.mtp).unwrap().path,
            "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
        );
    }

    #[test]
    fn full_precision_files_are_left_out_when_there_is_a_q8_0() {
        let quant = |label: &str| Quant {
            label: label.to_owned(),
            shards: vec![file(&format!("m-{label}.gguf"), 1)],
        };
        let labels =
            |quants: Vec<Quant>| -> Vec<String> { quants.into_iter().map(|q| q.label).collect() };
        let with_q8 = [
            quant("Q4_K_M"),
            quant("Q8_0"),
            quant("BF16"),
            quant("F16"),
            quant("F32"),
        ];
        assert_eq!(labels(plannable_quants(&with_q8, None)), ["Q4_K_M", "Q8_0"]);
        // Without a Q8_0, a 16-bit file is the best there is.
        let without = [quant("Q4_K_M"), quant("BF16")];
        assert_eq!(labels(plannable_quants(&without, None)), ["Q4_K_M", "BF16"]);
        // `--quant` picks any one, a 16-bit file too, ignoring case.
        assert_eq!(labels(plannable_quants(&with_q8, Some("f16"))), ["F16"]);
        assert!(plannable_quants(&with_q8, Some("Q5_K_M")).is_empty());
    }

    #[test]
    fn only_the_models_own_quants_are_planned() {
        // unsloth/Inkling-2-Mini-GGUF (commit 8078d149286e) ships draft
        // models beside the quants, and other repos an importance matrix.
        // Named like quants, they are not quants of this model.
        let repo = Repo {
            id: "unsloth/Inkling-2-Mini-GGUF".into(),
            revision: "main".into(),
            commit: "8078d149286e".into(),
            gated: false,
            files: vec![
                file("Inkling-2-Mini-UD-IQ1_S.gguf", 7_764),
                file("Inkling-2-Mini-UD-Q4_K_M.gguf", 16_610),
                file("Inkling-2-Mini-UD-Q8_K_XL.gguf", 22_867),
                file("dspark-Inkling-2-Mini-Q8_0.gguf", 504),
                file("dspark-Inkling-2-Mini-Q8_0_Old.gguf", 402),
                file("dspark/dspark-Inkling-2-Mini-BF16.gguf", 648),
                file("imatrix_unsloth.gguf", 45),
                file("mmproj-F16.gguf", 639),
            ],
        };
        let ggufs = classify(&repo);
        let labels: Vec<_> = ggufs.quants.iter().map(|q| q.label.as_str()).collect();
        assert_eq!(labels, ["UD-IQ1_S", "UD-Q4_K_M", "UD-Q8_K_XL"]);
        assert_eq!(ggufs.other.len(), 4, "{:?}", ggufs.other);
        assert_eq!(ggufs.mmproj.len(), 1);

        // One quant beside one draft: the larger file is the model.
        let pair = Repo {
            files: vec![
                file("Model-7B-Q4_K_M.gguf", 4_000),
                file("draft-Model-7B-Q8_0.gguf", 300),
            ],
            ..repo
        };
        let ggufs = classify(&pair);
        assert_eq!(ggufs.quants.len(), 1);
        assert_eq!(ggufs.quants[0].label, "Q4_K_M");
    }

    #[test]
    fn a_quant_uploaded_twice_is_listed_once() {
        // unsloth/Llama-3.3-70B-Instruct-GGUF holds Q6_K in two folders,
        // split at different points (commit 8f14c5c5d06f).
        let repo = Repo {
            id: "unsloth/Llama-3.3-70B-Instruct-GGUF".into(),
            revision: "main".into(),
            commit: "8f14c5c5d06f".into(),
            gated: false,
            files: vec![
                file(
                    "Llama-3.3-70B-Instruct-Q6_K/Llama-3.3-70B-Instruct-Q6_K-00001-of-00002.gguf",
                    299,
                ),
                file(
                    "Llama-3.3-70B-Instruct-Q6_K/Llama-3.3-70B-Instruct-Q6_K-00002-of-00002.gguf",
                    280,
                ),
                file("Q6_K/Llama-3.3-70B-Instruct-Q6_K-00001-of-00002.gguf", 500),
                file("Q6_K/Llama-3.3-70B-Instruct-Q6_K-00002-of-00002.gguf", 79),
                file("Llama-3.3-70B-Instruct-Q4_K_M.gguf", 400),
            ],
        };
        let ggufs = classify(&repo);
        let labels: Vec<_> = ggufs.quants.iter().map(|q| q.label.as_str()).collect();
        assert_eq!(labels, ["Q4_K_M", "Q6_K"]);
        assert!(ggufs.quants[1].shards[0].path.starts_with("Q6_K/"));
    }

    #[test]
    fn repo_ids_and_paths_are_validated() {
        validate_repo_id("unsloth/Qwen4-35B-A3B-GGUF").unwrap();
        validate_repo_id("ibm-granite/granite-3.3-2b-instruct-GGUF").unwrap();
        for bad in [
            "noslash", "a/b/c", "../x", "a/..", "a--b/c", "a/b.", "/abs", "a/b c",
        ] {
            assert!(validate_repo_id(bad).is_err(), "{bad} accepted");
        }
        assert!(validate_revision("main").is_ok());
        assert!(validate_revision("refs/pr/1").is_err());
        assert!(is_safe_repo_path("UD-Q6_K_XL/a.gguf"));
        for bad in ["../a.gguf", "/a.gguf", "a/../../b", "a\\b.gguf", ""] {
            assert!(!is_safe_repo_path(bad), "{bad} accepted");
        }
        assert_eq!(encode_path("Q4/a b+c.gguf"), "Q4/a%20b%2Bc.gguf");
    }

    #[test]
    fn caches_blobs_behind_relative_snapshot_links() {
        let root = std::env::temp_dir().join(format!("llama-tuner-hf-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let cache = Cache { root: root.clone() };
        let repo = qwen4_repo();
        let nested = &repo.files[5];

        // Plant the blob as if downloaded, then let `download` link it.
        let blob = cache
            .repo_dir(&repo.id)
            .join("blobs")
            .join(nested.sha256.as_deref().unwrap());
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        fs::write(&blob, vec![0u8; nested.size as usize]).unwrap();
        let client = download::client().unwrap();
        let path = cache.download(&client, &repo, nested, None).unwrap();

        assert_eq!(cache.cached(&repo, nested), Some(path.clone()));
        #[cfg(unix)]
        assert_eq!(
            fs::read_link(&path).unwrap(),
            Path::new("../../../blobs").join("ab".repeat(32))
        );
        assert_eq!(
            cache.cached_commit(&repo.id, "main").as_deref(),
            Some(repo.commit.as_str())
        );
        let found = cache.local_ggufs();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, repo.id);
        fs::remove_dir_all(&root).unwrap();
    }

    /// Reads a real header over the network: `LLAMA_TUNER_TEST_NETWORK=1`.
    #[test]
    #[ignore = "needs network access"]
    fn reads_a_remote_header() {
        let client = download::client().unwrap();
        let repo = fetch_repo(
            &client,
            "ibm-granite/granite-3.3-2b-instruct-GGUF",
            "main",
            None,
        )
        .unwrap();
        let ggufs = classify(&repo);
        let q4 = ggufs.quants.iter().find(|q| q.label == "Q4_K_M").unwrap();
        assert_eq!(q4.bytes(), 1_545_303_328);
        let model = read_remote_model(&client, &repo, q4, None).unwrap();
        assert_eq!(
            model.header.get_str("general.architecture"),
            Some("granite")
        );
    }
}
