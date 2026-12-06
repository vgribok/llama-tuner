//! GGUF binary format reader: the header only (metadata and tensor table).
//!
//! Layout (versions 2 and 3, little-endian):
//!
//! ```text
//! "GGUF" | version: u32 | tensor_count: u64 | kv_count: u64
//! kv_count     × (key: string, value_type: u32, value)
//! tensor_count × (name: string, n_dims: u32, dims: [u64; n_dims], ggml_type: u32, offset: u64)
//! padding up to `general.alignment` (default 32), then the tensor data
//! ```
//!
//! A string is a `u64` byte length followed by UTF-8 bytes. Only the header
//! is read, so inspecting a 50 GB model costs a few megabytes of I/O (most of
//! it the tokenizer vocabulary, which is skipped rather than stored).
//!
//! Every length comes from the file, so each one is bounds-checked before
//! use. A corrupt or hostile file yields an error, never a huge allocation.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use thiserror::Error;

const MAGIC: [u8; 4] = *b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;
/// Chat templates are a few KiB; anything near this limit is corrupt.
const MAX_STRING_BYTES: u64 = 16 << 20;
const MAX_TENSORS: u64 = 1 << 20;
const MAX_KV_PAIRS: u64 = 1 << 20;
/// ggml supports 4 dimensions; allow a little slack for future versions.
const MAX_DIMS: u32 = 8;
/// Integer arrays up to this length are kept (per-layer settings). Longer
/// ones, such as per-token types in the vocabulary, are skipped.
const MAX_KEPT_ARRAY: u64 = 4096;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("not a GGUF file (missing \"GGUF\" magic)")]
    BadMagic,
    #[error("unsupported GGUF version {0} (supported: 2 and 3)")]
    UnsupportedVersion(u32),
    #[error("malformed GGUF header: {0}")]
    Malformed(String),
    /// A well-formed file that current llama.cpp cannot load.
    #[error("{0}")]
    Unsupported(String),
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// One metadata value. Long or non-integer arrays are summarised, not stored.
#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    /// An integer or boolean array short enough to keep (booleans become 0/1).
    Ints(Vec<i64>),
    /// A skipped array: only its element type and length are kept.
    Skipped {
        elem_type: u32,
        len: u64,
    },
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::UInt(v) => Some(v),
            Self::Int(v) => u64::try_from(v).ok(),
            Self::Bool(b) => Some(u64::from(b)),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float(v) => Some(v),
            Self::UInt(v) => Some(v as f64),
            Self::Int(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_ints(&self) -> Option<&[i64]> {
        match self {
            Self::Ints(v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions, innermost first (ggml's `ne[0]` is the row length).
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Offset of the tensor's data from the start of the data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> Option<u64> {
        self.dims
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))
    }

    /// Size of the tensor's data in bytes, or `None` for an unknown type.
    pub fn n_bytes(&self) -> Option<u64> {
        let (block, block_bytes) = ggml_type_layout(self.ggml_type)?;
        let row_len = *self.dims.first()?;
        if row_len % block != 0 {
            return None;
        }
        let rows = self.dims[1..]
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
        (row_len / block)
            .checked_mul(block_bytes)?
            .checked_mul(rows)
    }
}

/// Each ggml tensor type: `(id, name, elements per block, bytes per block)`,
/// from `ggml/include/ggml.h` and the block layouts in `ggml/src/ggml-common.h`.
const QK_K: u64 = 256;
const GGML_TYPES: &[(u32, &str, u64, u64)] = &[
    (0, "F32", 1, 4),
    (1, "F16", 1, 2),
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (10, "Q2_K", QK_K, 84),
    (11, "Q3_K", QK_K, 110),
    (12, "Q4_K", QK_K, 144),
    (13, "Q5_K", QK_K, 176),
    (14, "Q6_K", QK_K, 210),
    (15, "Q8_K", QK_K, 292),
    (16, "IQ2_XXS", QK_K, 66),
    (17, "IQ2_XS", QK_K, 74),
    (18, "IQ3_XXS", QK_K, 98),
    (19, "IQ1_S", QK_K, 50),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", QK_K, 110),
    (22, "IQ2_S", QK_K, 82),
    (23, "IQ4_XS", QK_K, 136),
    (24, "I8", 1, 1),
    (25, "I16", 1, 2),
    (26, "I32", 1, 4),
    (27, "I64", 1, 8),
    (28, "F64", 1, 8),
    (29, "IQ1_M", QK_K, 56),
    (30, "BF16", 1, 2),
    (34, "TQ1_0", QK_K, 54),
    (35, "TQ2_0", QK_K, 66),
    (39, "MXFP4", 32, 17),
    (40, "NVFP4", 64, 36),
    (41, "Q1_0", 128, 18),
    (42, "Q2_0", 64, 18),
    (43, "F8_E4M3", 1, 1),
];

/// `(elements per block, bytes per block)` of a ggml tensor type.
pub fn ggml_type_layout(ggml_type: u32) -> Option<(u64, u64)> {
    GGML_TYPES
        .iter()
        .find(|t| t.0 == ggml_type)
        .map(|&(_, _, block, bytes)| (block, bytes))
}

/// llama.cpp's name of a ggml tensor type, such as `Q4_K`.
pub fn ggml_type_name(ggml_type: u32) -> Option<&'static str> {
    GGML_TYPES.iter().find(|t| t.0 == ggml_type).map(|t| t.1)
}

/// The parsed header of one GGUF file.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    pub version: u32,
    pub metadata: BTreeMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    /// Absolute file offset where tensor data begins.
    pub data_offset: u64,
}

impl GgufFile {
    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(MetaValue::as_u64)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(MetaValue::as_str)
    }
}

/// Parses a GGUF header from any byte stream (a file now; an HTTP
/// range-request body later). Stops at the end of the tensor table.
pub fn parse<R: Read>(reader: R) -> Result<GgufFile, GgufError> {
    let mut r = Reader {
        inner: reader,
        pos: 0,
    };

    if r.array::<4>()? != MAGIC {
        return Err(GgufError::BadMagic);
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = r.count(MAX_TENSORS, "tensor count")?;
    let kv_count = r.count(MAX_KV_PAIRS, "metadata count")?;

    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = r.string()?;
        let value_type = r.u32()?;
        let value = r.value(value_type)?;
        // llama.cpp rejects a file that repeats a key, so we do too, rather
        // than silently keeping one of the values.
        if metadata.contains_key(&key) {
            return Err(GgufError::Malformed(format!(
                "duplicate metadata key {key}"
            )));
        }
        metadata.insert(key, value);
    }

    // The count comes from the file, so reserve only a modest amount up
    // front; the vector grows if the file really has more tensors.
    let mut tensors = Vec::with_capacity(tensor_count.min(4096) as usize);
    let mut names = std::collections::HashSet::new();
    for _ in 0..tensor_count {
        let name = r.string()?;
        if !names.insert(name.clone()) {
            return Err(GgufError::Malformed(format!(
                "duplicate tensor name {name}"
            )));
        }
        let n_dims = r.u32()?;
        if n_dims == 0 || n_dims > MAX_DIMS {
            return Err(GgufError::Malformed(format!(
                "tensor {name} has {n_dims} dimensions"
            )));
        }
        let dims = (0..n_dims)
            .map(|_| r.u64())
            .collect::<Result<Vec<_>, _>>()?;
        let ggml_type = r.u32()?;
        let offset = r.u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        });
    }

    let alignment = metadata
        .get("general.alignment")
        .and_then(MetaValue::as_u64)
        .filter(|&a| a > 0)
        .unwrap_or(DEFAULT_ALIGNMENT);
    let data_offset = r.pos.div_ceil(alignment) * alignment;

    Ok(GgufFile {
        version,
        metadata,
        tensors,
        data_offset,
    })
}

/// Reads the header of the GGUF file at `path`.
pub fn read_file(path: &Path) -> Result<GgufFile> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // A large buffer: the header is read front to back in many small pieces.
    parse(BufReader::with_capacity(1 << 20, file))
        .with_context(|| format!("reading GGUF header of {}", path.display()))
}

/// A model stored in one or more GGUF files ("shards").
#[derive(Debug, Clone, PartialEq)]
pub struct GgufModel {
    pub shards: Vec<PathBuf>,
    /// The first shard's header, which carries all model metadata.
    pub header: GgufFile,
    /// Tensors from every shard.
    pub tensors: Vec<TensorInfo>,
    /// Combined size of all shard files on disk.
    pub file_bytes: u64,
}

/// Reads a model, following `name-00001-of-00003.gguf` split naming so that
/// pointing at any shard loads all of them.
pub fn read_model(path: &Path) -> Result<GgufModel> {
    let first = read_file(path)?;
    let split_count = first.get_u64("split.count").unwrap_or(1);

    let shards = if split_count > 1 {
        shard_paths(path, split_count).with_context(|| {
            format!(
                "{} is shard of a {split_count}-part model but its name does not follow the NAME-00001-of-{split_count:05}.gguf pattern",
                path.display()
            )
        })?
    } else {
        vec![path.to_path_buf()]
    };

    let mut headers = Vec::with_capacity(shards.len());
    let mut file_bytes = 0;
    for shard in &shards {
        headers.push(if shard == path {
            first.clone()
        } else {
            read_file(shard)?
        });
        file_bytes += std::fs::metadata(shard)
            .with_context(|| format!("reading size of {}", shard.display()))?
            .len();
    }
    GgufModel::assemble(shards, headers, file_bytes)
}

impl GgufModel {
    /// Combines the headers of every shard of one model. `shards` names them
    /// (local paths, or repository paths for a remote model) in the same
    /// order as `headers`.
    pub fn assemble(shards: Vec<PathBuf>, headers: Vec<GgufFile>, file_bytes: u64) -> Result<Self> {
        let expected = headers
            .first()
            .and_then(|h| h.get_u64("split.count"))
            .unwrap_or(1);
        if headers.len() as u64 != expected {
            anyhow::bail!("model has {} of its {expected} shards", headers.len());
        }
        let tensors = headers
            .iter()
            .flat_map(|h| h.tensors.iter().cloned())
            .collect();
        // The first shard (split.no = 0) carries the model metadata.
        let header = headers
            .iter()
            .find(|h| h.get_u64("split.no").unwrap_or(0) == 0)
            .unwrap_or(&headers[0])
            .clone();
        Ok(Self {
            shards,
            header,
            tensors,
            file_bytes,
        })
    }
}

/// Splits a shard file name into its parts:
/// `Model-00002-of-00003.gguf` → `("Model", 2, 3)`. Returns `None` for a
/// name without the shard suffix.
pub fn split_shard_name(name: &str) -> Option<(&str, u64, u64)> {
    let stem = name.strip_suffix(".gguf")?;
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (prefix, index) = rest.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(index) || !digits(total) {
        return None;
    }
    Some((prefix, index.parse().ok()?, total.parse().ok()?))
}

/// `dir/Model-00002-of-00003.gguf` → all three shard paths.
fn shard_paths(path: &Path, count: u64) -> Option<Vec<PathBuf>> {
    let (prefix, _, total) = split_shard_name(path.file_name()?.to_str()?)?;
    if total != count {
        return None;
    }
    let dir = path.parent().unwrap_or(Path::new(""));
    Some(
        (1..=count)
            .map(|i| dir.join(format!("{prefix}-{i:05}-of-{count:05}.gguf")))
            .collect(),
    )
}

/// Little-endian primitive reader that tracks its position.
struct Reader<R> {
    inner: R,
    pos: u64,
}

impl<R: Read> Reader<R> {
    /// Reads exactly `N` bytes. `const N: usize` is a const generic: the
    /// array size is part of the type, so each call site gets a fixed-size
    /// stack buffer with no heap allocation.
    fn array<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut buf = [0u8; N];
        self.inner.read_exact(&mut buf).map_err(eof_is_malformed)?;
        self.pos += N as u64;
        Ok(buf)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn count(&mut self, max: u64, what: &str) -> Result<u64, GgufError> {
        let n = self.u64()?;
        if n > max {
            return Err(GgufError::Malformed(format!(
                "{what} {n} exceeds limit {max}"
            )));
        }
        Ok(n)
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.count(MAX_STRING_BYTES, "string length")?;
        let mut buf = vec![0u8; len as usize];
        self.inner.read_exact(&mut buf).map_err(eof_is_malformed)?;
        self.pos += len;
        String::from_utf8(buf).map_err(|_| GgufError::Malformed("string is not valid UTF-8".into()))
    }

    fn skip(&mut self, n: u64) -> Result<(), GgufError> {
        // `by_ref()` borrows the reader so `take` doesn't consume it.
        let copied = io::copy(&mut self.inner.by_ref().take(n), &mut io::sink())?;
        if copied != n {
            return Err(GgufError::Malformed("file ends inside the header".into()));
        }
        self.pos += n;
        Ok(())
    }

    fn value(&mut self, value_type: u32) -> Result<MetaValue, GgufError> {
        Ok(match value_type {
            0 => MetaValue::UInt(self.u8()?.into()),
            1 => MetaValue::Int((self.u8()? as i8).into()),
            2 => MetaValue::UInt(self.u16()?.into()),
            3 => MetaValue::Int((self.u16()? as i16).into()),
            4 => MetaValue::UInt(self.u32()?.into()),
            5 => MetaValue::Int((self.u32()? as i32).into()),
            6 => MetaValue::Float(f32::from_le_bytes(self.array()?).into()),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::Str(self.string()?),
            9 => self.array_value()?,
            10 => MetaValue::UInt(self.u64()?),
            11 => MetaValue::Int(self.u64()? as i64),
            12 => MetaValue::Float(f64::from_le_bytes(self.array()?)),
            other => return Err(GgufError::Malformed(format!("unknown value type {other}"))),
        })
    }

    fn array_value(&mut self) -> Result<MetaValue, GgufError> {
        let elem_type = self.u32()?;
        let len = self.u64()?;
        let is_integer_or_bool = matches!(elem_type, 0..=5 | 7 | 10 | 11);

        if is_integer_or_bool && len <= MAX_KEPT_ARRAY {
            let mut values = Vec::with_capacity(len as usize);
            for _ in 0..len {
                let v = self.value(elem_type)?;
                values.push(match v {
                    MetaValue::UInt(u) => i64::try_from(u).unwrap_or(i64::MAX),
                    MetaValue::Int(i) => i,
                    MetaValue::Bool(b) => i64::from(b),
                    _ => unreachable!("integer element types only"),
                });
            }
            return Ok(MetaValue::Ints(values));
        }

        match elem_type {
            // Strings (vocabulary, merges): skip each one by its length.
            8 => {
                for _ in 0..len {
                    let n = self.count(MAX_STRING_BYTES, "string length")?;
                    self.skip(n)?;
                }
            }
            // Nested arrays are legal but unused by llama.cpp; walk and drop them.
            9 => {
                for _ in 0..len {
                    self.array_value()?;
                }
            }
            _ => {
                let size = scalar_size(elem_type).ok_or_else(|| {
                    GgufError::Malformed(format!("unknown array element type {elem_type}"))
                })?;
                let bytes = len
                    .checked_mul(size)
                    .ok_or_else(|| GgufError::Malformed("array size overflows".into()))?;
                self.skip(bytes)?;
            }
        }
        Ok(MetaValue::Skipped { elem_type, len })
    }
}

fn scalar_size(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn eof_is_malformed(err: io::Error) -> GgufError {
    if err.kind() == io::ErrorKind::UnexpectedEof {
        GgufError::Malformed("file ends inside the header".into())
    } else {
        GgufError::Io(err)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Builds GGUF headers byte by byte for tests.
    #[derive(Default)]
    pub(crate) struct HeaderBuilder {
        kv: Vec<u8>,
        kv_count: u64,
        tensors: Vec<u8>,
        tensor_count: u64,
    }

    fn put_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend((s.len() as u64).to_le_bytes());
        buf.extend(s.as_bytes());
    }

    impl HeaderBuilder {
        pub(crate) fn u32(mut self, key: &str, v: u32) -> Self {
            put_str(&mut self.kv, key);
            self.kv.extend(4u32.to_le_bytes());
            self.kv.extend(v.to_le_bytes());
            self.kv_count += 1;
            self
        }

        pub(crate) fn i32(mut self, key: &str, v: i32) -> Self {
            put_str(&mut self.kv, key);
            self.kv.extend(5u32.to_le_bytes());
            self.kv.extend(v.to_le_bytes());
            self.kv_count += 1;
            self
        }

        pub(crate) fn f32(mut self, key: &str, v: f32) -> Self {
            put_str(&mut self.kv, key);
            self.kv.extend(6u32.to_le_bytes());
            self.kv.extend(v.to_le_bytes());
            self.kv_count += 1;
            self
        }

        pub(crate) fn str(mut self, key: &str, v: &str) -> Self {
            put_str(&mut self.kv, key);
            self.kv.extend(8u32.to_le_bytes());
            put_str(&mut self.kv, v);
            self.kv_count += 1;
            self
        }

        pub(crate) fn u32_array(mut self, key: &str, values: &[u32]) -> Self {
            put_str(&mut self.kv, key);
            self.kv.extend(9u32.to_le_bytes());
            self.kv.extend(4u32.to_le_bytes());
            self.kv.extend((values.len() as u64).to_le_bytes());
            for v in values {
                self.kv.extend(v.to_le_bytes());
            }
            self.kv_count += 1;
            self
        }

        pub(crate) fn string_array(mut self, key: &str, values: &[&str]) -> Self {
            put_str(&mut self.kv, key);
            self.kv.extend(9u32.to_le_bytes());
            self.kv.extend(8u32.to_le_bytes());
            self.kv.extend((values.len() as u64).to_le_bytes());
            for v in values {
                put_str(&mut self.kv, v);
            }
            self.kv_count += 1;
            self
        }

        pub(crate) fn tensor(mut self, name: &str, dims: &[u64], ggml_type: u32) -> Self {
            put_str(&mut self.tensors, name);
            self.tensors.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                self.tensors.extend(d.to_le_bytes());
            }
            self.tensors.extend(ggml_type.to_le_bytes());
            self.tensors.extend(0u64.to_le_bytes()); // offsets are not used by the parser
            self.tensor_count += 1;
            self
        }

        pub(crate) fn build(self) -> Vec<u8> {
            let mut out = b"GGUF".to_vec();
            out.extend(3u32.to_le_bytes());
            out.extend(self.tensor_count.to_le_bytes());
            out.extend(self.kv_count.to_le_bytes());
            out.extend(self.kv);
            out.extend(self.tensors);
            out
        }
    }

    #[test]
    fn parses_metadata_and_tensors() {
        let bytes = HeaderBuilder::default()
            .str("general.architecture", "llama")
            .u32("llama.block_count", 2)
            .u32_array("llama.attention.head_count_kv", &[8, 0])
            .string_array("tokenizer.ggml.tokens", &["<s>", "hello"])
            .tensor("blk.0.attn_q.weight", &[4096, 4096], 14)
            .build();

        let file = parse(bytes.as_slice()).unwrap();

        assert_eq!(file.get_str("general.architecture"), Some("llama"));
        assert_eq!(file.get_u64("llama.block_count"), Some(2));
        assert_eq!(
            file.get("llama.attention.head_count_kv")
                .and_then(MetaValue::as_ints),
            Some(&[8, 0][..])
        );
        assert_eq!(
            file.get("tokenizer.ggml.tokens"),
            Some(&MetaValue::Skipped {
                elem_type: 8,
                len: 2
            })
        );
        // Q6_K: 4096 / 256 blocks × 210 bytes per row, 4096 rows.
        assert_eq!(file.tensors[0].n_bytes(), Some(4096 / 256 * 210 * 4096));
        assert_eq!(file.data_offset % 32, 0);
    }

    #[test]
    fn rejects_bad_input_without_allocating() {
        assert!(matches!(
            parse(&b"GGML\x03\0\0\0"[..]),
            Err(GgufError::BadMagic)
        ));

        let mut v4 = b"GGUF".to_vec();
        v4.extend(4u32.to_le_bytes());
        assert!(matches!(
            parse(v4.as_slice()),
            Err(GgufError::UnsupportedVersion(4))
        ));

        // A string claiming to be 1 TiB long must fail before allocating.
        let mut huge = b"GGUF".to_vec();
        huge.extend(3u32.to_le_bytes());
        huge.extend(0u64.to_le_bytes());
        huge.extend(1u64.to_le_bytes());
        huge.extend((1u64 << 40).to_le_bytes());
        assert!(matches!(
            parse(huge.as_slice()),
            Err(GgufError::Malformed(_))
        ));

        // Truncated input.
        let full = HeaderBuilder::default().u32("x", 1).build();
        assert!(matches!(
            parse(&full[..full.len() - 2]),
            Err(GgufError::Malformed(_))
        ));

        // The 37-byte file from candle issue #3533: one tensor claiming
        // 2^32 − 1 dimensions. It must fail before allocating them.
        let mut dims = b"GGUF".to_vec();
        dims.extend(3u32.to_le_bytes());
        dims.extend(1u64.to_le_bytes());
        dims.extend(0u64.to_le_bytes());
        dims.extend(1u64.to_le_bytes());
        dims.push(b't');
        dims.extend(u32::MAX.to_le_bytes());
        assert!(matches!(
            parse(dims.as_slice()),
            Err(GgufError::Malformed(_))
        ));
    }

    #[test]
    fn rejects_duplicates_like_llama_cpp() {
        let keys = HeaderBuilder::default().u32("a", 1).u32("a", 2).build();
        assert!(
            matches!(parse(keys.as_slice()), Err(GgufError::Malformed(m)) if m.contains("duplicate"))
        );
        let tensors = HeaderBuilder::default()
            .tensor("t", &[32], 0)
            .tensor("t", &[32], 0)
            .build();
        assert!(
            matches!(parse(tensors.as_slice()), Err(GgufError::Malformed(m)) if m.contains("duplicate"))
        );
    }

    #[test]
    fn shard_names_are_expanded() {
        let paths = shard_paths(Path::new("/m/Qwen-UD-Q6_K_XL-00002-of-00003.gguf"), 3).unwrap();
        assert_eq!(paths.len(), 3);
        assert_eq!(
            paths[0],
            Path::new("/m/Qwen-UD-Q6_K_XL-00001-of-00003.gguf")
        );
        assert_eq!(
            paths[2],
            Path::new("/m/Qwen-UD-Q6_K_XL-00003-of-00003.gguf")
        );
        assert!(shard_paths(Path::new("/m/model.gguf"), 2).is_none());
        assert!(shard_paths(Path::new("/m/a-00001-of-00004.gguf"), 2).is_none());
    }
}
