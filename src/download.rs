//! HTTP plumbing shared by the GitHub and Hugging Face code:
//! * [`client`]: one blocking client with sane timeouts;
//! * [`download`]: streams a file to disk through SHA-256, resumes an
//!   interrupted download, and only renames it into place once verified;
//! * [`RangeReader`]: reads a remote file front to back with HTTP range
//!   requests, so a GGUF header can be parsed without downloading the model.

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::StatusCode;
use reqwest::blocking::{Client, RequestBuilder};
use reqwest::header::{AUTHORIZATION, RANGE};
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};

/// Most a [`RangeReader`] will fetch before giving up. Real GGUF headers are
/// under 20 MiB even with 250K-token vocabularies.
pub const MAX_HEADER_BYTES: u64 = 256 << 20;

pub fn client() -> Result<Client> {
    Client::builder()
        .user_agent(concat!("llama-tuner/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(30))
        // In the blocking client this bounds each read, not the whole
        // transfer, so it catches a stalled connection during a 40 GB download.
        .timeout(Duration::from_secs(120))
        .build()
        .context("creating the HTTP client")
}

/// A GET request, with a bearer token if one is given. reqwest drops the
/// `Authorization` header if a redirect leaves the original host, so a
/// token never reaches a CDN.
pub fn get(client: &Client, url: &str, token: Option<&str>) -> RequestBuilder {
    let request = client.get(url);
    match token {
        Some(token) => request.header(AUTHORIZATION, format!("Bearer {token}")),
        None => request,
    }
}

/// GETs `url` and parses the JSON body into `T`. `DeserializeOwned` means
/// `T` owns its data rather than borrowing from the response buffer.
pub fn get_json<T: DeserializeOwned>(request: RequestBuilder, what: &str) -> Result<T> {
    let response = request
        .send()
        .with_context(|| format!("requesting {what}"))?;
    let status = response.status();
    if !status.is_success() {
        bail!("{what}: HTTP {status}");
    }
    response.json().with_context(|| format!("parsing {what}"))
}

/// What a downloaded file must match.
#[derive(Debug, Clone, Copy, Default)]
pub struct Expected<'a> {
    /// Lower-case hex SHA-256.
    pub sha256: Option<&'a str>,
    pub size: Option<u64>,
}

/// Downloads `url` to `dest`, verifying it against `expected`.
///
/// Bytes go to `dest.part` first and are hashed as they arrive. If a
/// `.part` file exists from an interrupted run, it is hashed and the
/// download resumes from where it stopped. Only a verified file is renamed
/// to `dest`; a mismatch deletes the partial file and fails.
pub fn download(
    client: &Client,
    url: &str,
    token: Option<&str>,
    dest: &Path,
    expected: Expected,
    label: &str,
) -> Result<()> {
    let part = part_path(dest);
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }

    let mut hasher = Sha256::new();
    let mut have = match fs::metadata(&part) {
        Ok(meta) if expected.size.is_none_or(|size| meta.len() <= size) => meta.len(),
        _ => 0,
    };
    if have > 0 {
        // Re-hash what we already have so the final digest covers every byte.
        let mut reader = BufReader::with_capacity(1 << 20, File::open(&part)?);
        io::copy(&mut reader, &mut HashWriter(&mut hasher))?;
    }

    let mut request = get(client, url, token);
    if have > 0 {
        request = request.header(RANGE, format!("bytes={have}-"));
    }
    let mut response = request
        .send()
        .with_context(|| format!("downloading {label}"))?;
    let status = response.status();
    let mut file = if have > 0 && status == StatusCode::PARTIAL_CONTENT {
        OpenOptions::new().append(true).open(&part)?
    } else if have > 0 && status == StatusCode::RANGE_NOT_SATISFIABLE {
        // The partial file is already complete; fall through to verification.
        OpenOptions::new().append(true).open(&part)?
    } else if status.is_success() {
        // A full response: the server ignored the range, or this is a fresh start.
        have = 0;
        hasher = Sha256::new();
        File::create(&part).with_context(|| format!("creating {}", part.display()))?
    } else {
        bail!("downloading {label}: HTTP {status}");
    };

    let total = expected
        .size
        .or_else(|| response.content_length().map(|n| n + have));
    let bar = progress_bar(total, label);
    bar.set_position(have);
    if status != StatusCode::RANGE_NOT_SATISFIABLE {
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = response
                .read(&mut buf)
                .with_context(|| format!("downloading {label}"))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
            have += n as u64;
            bar.set_position(have);
        }
    }
    file.sync_all()?;
    drop(file);
    bar.finish_and_clear();

    if let Some(size) = expected.size
        && have != size
    {
        // A short file may just be an interrupted transfer: keep it for resume.
        bail!("downloading {label}: got {have} bytes, expected {size}; run again to resume");
    }
    let digest = hex(&hasher.finalize());
    if let Some(want) = expected.sha256
        && !digest.eq_ignore_ascii_case(want)
    {
        let _ = fs::remove_file(&part);
        bail!("{label} failed verification: SHA-256 is {digest}, expected {want}");
    }
    fs::rename(&part, dest).with_context(|| format!("moving {} into place", dest.display()))?;
    Ok(())
}

fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.file_name().unwrap_or_default().to_os_string();
    name.push(".part");
    dest.with_file_name(name)
}

/// SHA-256 of a local file, as lower-case hex.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut reader = BufReader::with_capacity(1 << 20, File::open(path)?);
    io::copy(&mut reader, &mut HashWriter(&mut hasher))?;
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Adapts a hasher to `io::Write`, so `io::copy` can feed it. The tuple
/// struct wraps a mutable borrow: it can be used while the hasher lives.
struct HashWriter<'a>(&'a mut Sha256);

impl Write for HashWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn progress_bar(total: Option<u64>, label: &str) -> ProgressBar {
    let bar = match total {
        Some(total) => ProgressBar::new(total).with_style(
            ProgressStyle::with_template(
                "{msg:30!} [{bar:30}] {bytes}/{total_bytes} {bytes_per_sec} eta {eta}",
            )
            .expect("valid template")
            .progress_chars("=> "),
        ),
        None => ProgressBar::new_spinner(),
    };
    bar.set_message(label.to_owned());
    bar
}

/// Reads a remote file sequentially through HTTP range requests.
///
/// Each request fetches the next chunk, and chunks double in size (64 KiB up
/// to 8 MiB), so a 10 MiB header takes about eight round trips. Implementing
/// `Read` lets the ordinary GGUF parser run on it unchanged.
pub struct RangeReader<'a> {
    client: &'a Client,
    url: String,
    token: Option<String>,
    /// File offset of `buf[0]`.
    buf_start: u64,
    buf: Vec<u8>,
    /// Read position within `buf`.
    buf_pos: usize,
    chunk: u64,
    eof: bool,
}

impl<'a> RangeReader<'a> {
    pub fn new(client: &'a Client, url: impl Into<String>, token: Option<&str>) -> Self {
        Self {
            client,
            url: url.into(),
            token: token.map(str::to_owned),
            buf_start: 0,
            buf: Vec::new(),
            buf_pos: 0,
            chunk: 64 << 10,
            eof: false,
        }
    }

    /// Bytes fetched so far.
    pub fn fetched(&self) -> u64 {
        self.buf_start + self.buf.len() as u64
    }

    fn fill(&mut self) -> io::Result<()> {
        let start = self.fetched();
        if start >= MAX_HEADER_BYTES {
            return Err(io::Error::other(format!(
                "{}: header is larger than {} MiB",
                self.url,
                MAX_HEADER_BYTES >> 20
            )));
        }
        let end = start + self.chunk - 1;
        let response = get(self.client, &self.url, self.token.as_deref())
            .header(RANGE, format!("bytes={start}-{end}"))
            .send()
            .map_err(io::Error::other)?;
        match response.status() {
            StatusCode::PARTIAL_CONTENT => {}
            // Asking past the end of the file.
            StatusCode::RANGE_NOT_SATISFIABLE => {
                self.eof = true;
                self.buf_start = start;
                self.buf.clear();
                self.buf_pos = 0;
                return Ok(());
            }
            // A 200 would stream the whole file: refuse rather than download gigabytes.
            status => {
                return Err(io::Error::other(format!(
                    "{}: expected a partial response (HTTP 206), got HTTP {status}",
                    self.url
                )));
            }
        }
        let body = response.bytes().map_err(io::Error::other)?;
        self.eof = (body.len() as u64) < self.chunk;
        self.buf_start = start;
        self.buf = body.to_vec();
        self.buf_pos = 0;
        self.chunk = (self.chunk * 2).min(8 << 20);
        Ok(())
    }
}

impl Read for RangeReader<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.buf_pos == self.buf.len() {
            if self.eof {
                return Ok(0);
            }
            self.fill()?;
        }
        let n = out.len().min(self.buf.len() - self.buf_pos);
        out[..n].copy_from_slice(&self.buf[self.buf_pos..self.buf_pos + n]);
        self.buf_pos += n;
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn part_files_sit_next_to_the_destination() {
        assert_eq!(
            part_path(Path::new("/a/b/model.gguf")),
            Path::new("/a/b/model.gguf.part")
        );
    }

    #[test]
    fn hashes_files_as_lowercase_hex() {
        let dir = std::env::temp_dir().join(format!("llama-tuner-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("abc.txt");
        fs::write(&path, b"abc").unwrap();
        assert_eq!(
            sha256_file(&path).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
