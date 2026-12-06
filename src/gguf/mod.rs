//! What llama-tuner needs to know about a model, read from its GGUF header.
//!
//! [`reader`] parses the binary format. This module interprets the result:
//! * [`ModelMetadata`]: block layout (attention, sliding-window or recurrent)
//!   and KV-cache geometry, following the conventions in llama.cpp's
//!   `llama-model.cpp` and `llama-hparams.cpp`;
//! * [`WeightBreakdown`]: tensor bytes grouped by where llama.cpp can place
//!   them (input layer, output layer, each block's dense part and experts).
//!
//! These figures drive the *pre-download* estimate used to pick a quant.
//! Once a model is on disk, llama.cpp's own fitter (`llama-fit-params`)
//! gives exact numbers for every architecture.

pub mod reader;

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use self::reader::{GgufError, GgufFile, MetaValue, TensorInfo, ggml_type_name};

/// How a block remembers earlier tokens, which decides its cache size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlockMemory {
    /// Full attention: the KV cache grows with the context.
    Attention { kv_heads: u32 },
    /// Sliding-window attention: the KV cache is capped near the window.
    SlidingWindow { kv_heads: u32, window: u32 },
    /// Recurrent or linear attention (Mamba, Gated DeltaNet): a fixed-size
    /// state per sequence, independent of context length.
    Recurrent,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// `general.architecture`, e.g. `qwen4exp`.
    pub architecture: String,
    /// Main repeating blocks: `block_count` minus the MTP draft blocks.
    pub block_count: u32,
    /// MTP ("NextN") draft blocks stored after the main blocks. llama.cpp
    /// counts them in `-ngl` even when MTP decoding is off.
    pub mtp_block_count: u32,
    /// Context length the model was trained for.
    pub context_length: u32,
    pub embedding_length: u32,
    pub vocab_size: u32,
    /// One entry per main block.
    pub blocks: Vec<BlockMemory>,
    /// Per-head K and V dimensions.
    pub key_length: u32,
    pub value_length: u32,
    /// MLA models (DeepSeek style) cache one compressed K row per token
    /// (`kv_lora_rank + rope dims`) instead of per-head K and V. 0 if not MLA.
    pub mla_cache_length: u32,
    /// Sparse-attention indexer key cached per token on attention blocks
    /// (DSA / QSA). 0 if the model has no indexer.
    pub indexer_key_length: u32,
    /// f32 values of recurrent state per recurrent block per sequence.
    pub recurrent_state_elements: u64,
    pub expert_count: u32,
    pub expert_used_count: u32,
}

impl ModelMetadata {
    pub fn from_gguf(file: &GgufFile) -> Result<Self, GgufError> {
        let arch = file
            .get_str("general.architecture")
            .ok_or_else(|| missing("general.architecture"))?
            .to_owned();
        let key = |suffix: &str| format!("{arch}.{suffix}");
        let get = |suffix: &str| file.get(&key(suffix));
        let num = |suffix: &str| get(suffix).and_then(MetaValue::as_u64);
        let num32 = |suffix: &str| num(suffix).map(|v| v.min(u64::from(u32::MAX)) as u32);

        let total_blocks = num32("block_count").ok_or_else(|| missing(&key("block_count")))?;
        // Looped models run some or all blocks several times per token,
        // reading their weights again on each pass, and give every pass its
        // own cache. llama.cpp expands the layer list to one cache slot per
        // pass, and `-ngl` and `-ts` count those slots: `n + (count - 1) *
        // (end - start)` for `loop.start`..`loop.end` run `loop.count` times
        // (src/models/inkling2-loop.cpp), `n * num_loops` when every block
        // repeats (src/models/nanbeige.cpp). Planned as the file's `n`
        // blocks, the cache and bytes per token come out too small and
        // "every layer on the GPU" leaves the first blocks on the CPU, so
        // refuse until the planner models the passes.
        let looped = match (num("loop.count"), num("num_loops")) {
            (Some(passes), _) => Some(format!(
                "blocks {}-{} run up to {passes} times per token",
                num("loop.start").unwrap_or(0),
                num("loop.end").unwrap_or(0).saturating_sub(1)
            )),
            (None, Some(passes)) if passes > 1 => {
                Some(format!("every block runs {passes} times per token"))
            }
            _ => None,
        };
        if let Some(how) = looped {
            return Err(GgufError::Unsupported(format!(
                "this is a looped model: {how}, each pass with its own cache. llama-tuner cannot \
                 plan looped models yet; llama-server's own fitter can (`llama-server -m <file> \
                 --fit on`)"
            )));
        }
        let mtp_block_count = num32("nextn_predict_layers").unwrap_or(0).min(total_blocks);
        let block_count = total_blocks - mtp_block_count;
        let n = block_count as usize;

        let embedding_length = num32("embedding_length").unwrap_or(0);
        let head_count = per_layer(get("attention.head_count"), n, 0);
        let kv_heads = per_layer(
            get("attention.head_count_kv"),
            n,
            head_count.first().copied().unwrap_or(0),
        );
        let first_heads = head_count.iter().copied().find(|&h| h > 0).unwrap_or(1);
        let key_length = num32("attention.key_length").unwrap_or(embedding_length / first_heads);
        let value_length = num32("attention.value_length").unwrap_or(key_length);

        let recurrent = recurrent_blocks(file, &arch, n, &kv_heads);
        let (window, swa) = sliding_window_blocks(
            &arch,
            n,
            num32("attention.sliding_window"),
            get("attention.sliding_window_pattern"),
        );

        let blocks = (0..n)
            .map(|i| {
                if recurrent[i] {
                    BlockMemory::Recurrent
                } else if window > 0 && swa.get(i).copied().unwrap_or(false) {
                    BlockMemory::SlidingWindow {
                        kv_heads: kv_heads[i],
                        window,
                    }
                } else {
                    BlockMemory::Attention {
                        kv_heads: kv_heads[i],
                    }
                }
            })
            .collect();

        let mla_rank = num32("attention.kv_lora_rank").unwrap_or(0);
        let mla_cache_length = if mla_rank > 0 {
            mla_rank + num32("rope.dimension_count").unwrap_or(0)
        } else {
            0
        };

        // Mamba2 and Gated DeltaNet both keep a conv state of
        // (conv_kernel − 1) × channels plus an SSM state of state_size × inner_size.
        let (conv, inner, state, groups) = (
            num("ssm.conv_kernel").unwrap_or(0),
            num("ssm.inner_size").unwrap_or(0),
            num("ssm.state_size").unwrap_or(0),
            num("ssm.group_count").unwrap_or(0),
        );
        let recurrent_state_elements =
            conv.saturating_sub(1) * (inner + 2 * groups * state) + state * inner;

        let vocab_size = match file.get("tokenizer.ggml.tokens") {
            Some(MetaValue::Skipped { len, .. }) => *len as u32,
            _ => num32("vocab_size").unwrap_or(0),
        };

        Ok(Self {
            block_count,
            mtp_block_count,
            context_length: num32("context_length").unwrap_or(0),
            embedding_length,
            vocab_size,
            blocks,
            key_length,
            value_length,
            mla_cache_length,
            indexer_key_length: num32("attention.indexer.key_length").unwrap_or(0),
            recurrent_state_elements,
            expert_count: num32("expert_count").unwrap_or(0),
            expert_used_count: num32("expert_used_count").unwrap_or(0),
            architecture: arch,
        })
    }

    pub fn attention_block_count(&self) -> usize {
        self.blocks
            .iter()
            .filter(|b| !matches!(b, BlockMemory::Recurrent))
            .count()
    }
}

/// A scalar applies to every layer; an array gives one value per layer.
fn per_layer(value: Option<&MetaValue>, n: usize, default: u32) -> Vec<u32> {
    match value {
        Some(MetaValue::Ints(values)) => {
            let mut v: Vec<u32> = values
                .iter()
                .map(|&x| x.clamp(0, i64::from(u32::MAX)) as u32)
                .collect();
            v.resize(n, 0);
            v
        }
        Some(other) => vec![other.as_u64().map_or(default, |x| x as u32); n],
        None => vec![default; n],
    }
}

/// Which blocks are recurrent, in llama.cpp's order of precedence: an explicit
/// `attention.recurrent_layers` list, then `full_attention_interval`
/// (every k-th block, counting from 1, is attention), then all-recurrent
/// architectures, then blocks with zero KV heads.
fn recurrent_blocks(file: &GgufFile, arch: &str, n: usize, kv_heads: &[u32]) -> Vec<bool> {
    if let Some(list) = file
        .get(&format!("{arch}.attention.recurrent_layers"))
        .and_then(MetaValue::as_ints)
    {
        return (0..n)
            .map(|i| list.get(i).is_some_and(|&v| v != 0))
            .collect();
    }
    // The Qwen3-Next family hard-codes an interval of 4 when the file has none
    // (llama.cpp `src/models/qwen3next.cpp`, `qwen35*.cpp`, `qwen4exp.cpp`).
    let default_interval =
        matches!(arch, "qwen3next" | "qwen35" | "qwen35moe" | "qwen4exp").then_some(4);
    if let Some(k) = file
        .get_u64(&format!("{arch}.full_attention_interval"))
        .or(default_interval)
        .filter(|&k| k > 1)
    {
        return (0..n).map(|i| !(i as u64 + 1).is_multiple_of(k)).collect();
    }
    if arch.starts_with("mamba") || arch.starts_with("rwkv") {
        return vec![true; n];
    }
    kv_heads.iter().map(|&h| h == 0).collect()
}

/// Sliding-window layout llama.cpp sets in code, used when the file has no
/// `sliding_window_pattern`: `(window, period, dense_first)`. With period
/// `p`, block `i` is sliding-window when `i % p < p − 1` (the last block of
/// each group is full attention), or when `i % p != 0` if `dense_first`.
///
/// Taken from `load_arch_hparams` in llama.cpp `src/models/<arch>.cpp`
/// (build b12995). An architecture missing here falls back to full
/// attention everywhere, which overestimates the cache: safe, not tight.
fn default_swa(arch: &str, n: usize, window_key: Option<u32>) -> Option<(u32, u32, bool)> {
    let window = window_key.unwrap_or(0);
    let when_set = |period| (window > 0).then_some((window, period, false));
    match arch {
        "gemma2" => Some((window_key.unwrap_or(4096), 2, false)),
        "gemma3" => when_set(6),
        "gemma3n" => when_set(5),
        "gpt-oss" => when_set(2),
        "cohere2" | "olmo2" | "afmoe" | "mellum" => when_set(4),
        "exaone-moe" => Some((window_key.unwrap_or(128), 4, false)),
        // Only the 32B (64-block) EXAONE 4 uses sliding windows.
        "exaone4" if n == 64 => Some((window_key.unwrap_or(4096), 4, false)),
        "smallthinker" => (window > 0).then_some((4096, 4, true)),
        // Llama 4 uses 8192-token chunked attention on 3 of every 4 blocks,
        // which caches about as much as a sliding window of that size.
        "llama4" if window_key != Some(0) => Some((8192, 4, false)),
        _ => None,
    }
}

/// The sliding window size and which blocks use it. A pattern in the file
/// (a per-layer list, or a period) overrides the architecture default.
fn sliding_window_blocks(
    arch: &str,
    n: usize,
    window_key: Option<u32>,
    pattern: Option<&MetaValue>,
) -> (u32, Vec<bool>) {
    let default = default_swa(arch, n, window_key);
    let window = default.map_or(window_key.unwrap_or(0), |(w, _, _)| w);
    if window == 0 {
        return (0, vec![false; n]);
    }
    if let Some(MetaValue::Ints(flags)) = pattern {
        return (
            window,
            (0..n)
                .map(|i| flags.get(i).is_some_and(|&f| f != 0))
                .collect(),
        );
    }
    let dense_first = default.is_some_and(|(_, _, d)| d);
    let Some(period) = pattern
        .and_then(MetaValue::as_u64)
        .or(default.map(|(_, p, _)| u64::from(p)))
    else {
        // A window with no pattern and no known default: assume full
        // attention everywhere, which errs on the safe side.
        return (window, vec![false; n]);
    };
    let flags = (0..n as u64)
        .map(|i| match period {
            0 => true,
            p if dense_first => i % p != 0,
            p => i % p < p - 1,
        })
        .collect();
    (window, flags)
}

fn missing(key: &str) -> GgufError {
    GgufError::Malformed(format!("missing metadata key {key}"))
}

/// Model weight bytes grouped by where llama.cpp can place them.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct WeightBreakdown {
    pub total_bytes: u64,
    /// `token_embd`: an input-layer tensor, which llama.cpp always keeps in
    /// system RAM.
    pub token_embd_bytes: u64,
    /// `per_layer_token_embd`: also input layer, so always in system RAM.
    /// Tables over 4 GiB (or any size with `--lazy-mode on`) are read from
    /// disk on demand and never become resident.
    pub per_layer_token_embd_bytes: u64,
    /// Output head, final norms and other global tensors. These go to the
    /// device holding the last block. If the model ties its output to
    /// `token_embd`, llama.cpp loads a second copy here, and so do we.
    pub output_bytes: u64,
    /// Per main block: everything except the routed experts.
    pub block_dense_bytes: Vec<u64>,
    /// Per main block: routed experts (`ffn_*_exps`, `ffn_*_chexps`).
    pub block_expert_bytes: Vec<u64>,
    /// MTP draft blocks. llama.cpp only loads them when MTP decoding is on.
    pub mtp_bytes: u64,
    /// Weight elements in the main blocks, for bits per weight.
    pub block_params: u64,
    /// The main blocks' weight elements by ggml type (`Q4_K`, `Q6_K`, ...),
    /// for [`WeightBreakdown::quality_bits_per_weight`]. Empty in files read
    /// before it was recorded.
    #[serde(default)]
    pub block_params_by_type: BTreeMap<String, u64>,
}

impl WeightBreakdown {
    pub fn from_tensors(meta: &ModelMetadata, tensors: &[TensorInfo]) -> Result<Self, GgufError> {
        let n = meta.block_count as usize;
        let mut w = Self {
            block_dense_bytes: vec![0; n],
            block_expert_bytes: vec![0; n],
            ..Self::default()
        };
        let mut has_output_weight = false;

        for t in tensors {
            let bytes = t.n_bytes().ok_or_else(|| {
                GgufError::Malformed(format!(
                    "tensor {} has unknown ggml type {}",
                    t.name, t.ggml_type
                ))
            })?;
            w.total_bytes += bytes;

            if t.name.starts_with("per_layer_token_embd.") {
                w.per_layer_token_embd_bytes += bytes;
            } else if t.name.starts_with("token_embd.") {
                w.token_embd_bytes += bytes;
            } else if let Some((block, tensor)) = block_tensor(&t.name) {
                if block >= n {
                    w.mtp_bytes += bytes;
                } else {
                    if is_routed_expert(tensor) {
                        w.block_expert_bytes[block] += bytes;
                    } else {
                        w.block_dense_bytes[block] += bytes;
                    }
                    let elements = t.n_elements().unwrap_or(0);
                    w.block_params += elements;
                    // `n_bytes` above succeeded, so the type is known.
                    let name = ggml_type_name(t.ggml_type).unwrap_or("unknown");
                    *w.block_params_by_type.entry(name.to_owned()).or_default() += elements;
                }
            } else {
                has_output_weight |= t.name == "output.weight";
                w.output_bytes += bytes;
            }
        }
        if !has_output_weight {
            w.output_bytes += w.token_embd_bytes;
        }
        if meta.expert_count > 0 && w.expert_bytes() == 0 {
            // Files converted before April 2024 store each expert as its own
            // tensor (`blk.0.ffn_down.3.weight`). llama.cpp now requires the
            // merged `ffn_*_exps` tensors and refuses to load these.
            let split = tensors
                .iter()
                .any(|t| block_tensor(&t.name).is_some_and(|(_, tensor)| is_split_expert(tensor)));
            return Err(GgufError::Unsupported(if split {
                "this file stores each expert as a separate tensor, a layout from before \
                 April 2024 that current llama.cpp no longer loads; choose a newer GGUF \
                 conversion of this model"
                    .into()
            } else {
                format!(
                    "the header declares {} experts but the file has no expert tensors \
                     llama.cpp recognises",
                    meta.expert_count
                )
            }));
        }
        Ok(w)
    }

    pub fn expert_bytes(&self) -> u64 {
        self.block_expert_bytes.iter().sum()
    }

    pub fn block_bytes(&self) -> u64 {
        self.block_dense_bytes.iter().sum::<u64>() + self.expert_bytes()
    }

    /// Average bits per weight over the repeating blocks: the best single
    /// measure of quantization quality. Embedding tables are excluded because
    /// quantizers often keep them at 8 bits whatever the quant label says.
    pub fn block_bits_per_weight(&self) -> f64 {
        if self.block_params == 0 {
            return 0.0;
        }
        self.block_bytes() as f64 * 8.0 / self.block_params as f64
    }

    /// Bits per weight as a measure of quality: [`Self::block_bits_per_weight`],
    /// with each weight in a format that buys less than its bits counted at
    /// what it is worth ([`QUALITY_BITS`]). Speed and memory still use the
    /// bytes the file stores.
    pub fn quality_bits_per_weight(&self) -> f64 {
        if self.block_params == 0 {
            return 0.0;
        }
        let excess: f64 = QUALITY_BITS
            .iter()
            .filter_map(|&(name, stored, worth)| {
                let n = *self.block_params_by_type.get(name)?;
                Some((stored - worth) * n as f64)
            })
            .sum();
        (self.block_bytes() as f64 * 8.0 - excess) / self.block_params as f64
    }
}

/// Formats that store more bits than they are worth in quality:
/// `(type, bits stored, bits worth)`. Q4_1 and Q5_1 add a minimum to
/// Q4_0's and Q5_0's one scale per 32 weights. llama.cpp's own table shows
/// the K-quant mix of each class, mostly Q4_K or Q5_K, beating them while no
/// larger (tools/quantize/quantize.cpp, Llama-3-8B: Q4_K_S 4.37 GB +0.2689
/// perplexity against Q4_1 4.78 GB +0.4511; Q5_K_S 5.21 GB +0.1049 against
/// Q5_1 5.65 GB +0.1062). So they count at most at the 4.5 and 5.5 bits of
/// Q4_K and Q5_K, which ranks them below the K-quants they lose to. Q4_0
/// and Q5_0 also lose to those mixes but store no more bits than Q4_K and
/// Q5_K, so they already rank no higher.
pub const QUALITY_BITS: &[(&str, f64, f64)] = &[("Q4_1", 5.0, 4.5), ("Q5_1", 6.0, 5.5)];

/// `blk.12.ffn_down_exps.weight` → `Some((12, "ffn_down_exps.weight"))`.
fn block_tensor(name: &str) -> Option<(usize, &str)> {
    let (block, tensor) = name.strip_prefix("blk.")?.split_once('.')?;
    Some((block.parse().ok()?, tensor))
}

/// `ffn_gate.3.weight`: one expert of the pre-2024 split layout.
fn is_split_expert(tensor: &str) -> bool {
    ["ffn_gate.", "ffn_down.", "ffn_up."].iter().any(|p| {
        tensor
            .strip_prefix(p)
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(n, _)| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    })
}

/// Mirrors llama.cpp's `LLM_FFN_EXPS_REGEX`, `\.ffn_(up|down|gate|gate_up)_(ch|)exps`.
/// Shared experts (`_shexp`) and the router (`ffn_gate_inp`) do not match.
fn is_routed_expert(tensor: &str) -> bool {
    let Some(rest) = tensor.strip_prefix("ffn_") else {
        return false;
    };
    ["up_", "down_", "gate_", "gate_up_"].iter().any(|proj| {
        rest.strip_prefix(proj)
            .is_some_and(|tail| tail.starts_with("exps") || tail.starts_with("chexps"))
    })
}

/// The quant label from a file name:
/// Sampling settings the model's publisher put in the file
/// (`general.sampling.*`), as `(name, value)` in llama.cpp's flag spelling:
/// `[("temp", 1.0), ("top-k", 20.0), ("top-p", 0.95)]`. llama.cpp applies
/// these itself unless a command-line flag overrides them.
pub fn recommended_sampling(file: &GgufFile) -> Vec<(&'static str, f64)> {
    const KEYS: &[(&str, &str)] = &[
        ("temp", "temp"),
        ("top_k", "top-k"),
        ("top_p", "top-p"),
        ("min_p", "min-p"),
        ("penalty_repeat", "repeat-penalty"),
    ];
    KEYS.iter()
        .filter_map(|&(key, flag)| {
            let value = file.get(&format!("general.sampling.{key}"))?.as_f64()?;
            // Stored as f32: 0.95 reads back as 0.949999988.
            Some((flag, (value * 1000.0).round() / 1000.0))
        })
        .collect()
}

/// `Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf` → `UD-Q6_K_XL`.
pub fn quant_label_from_path(path: &Path) -> Option<String> {
    let name = path.file_name()?.to_str()?;
    // Drop a shard suffix such as "-00001-of-00002".
    let stem = match reader::split_shard_name(name) {
        Some((prefix, _, _)) => prefix,
        None => name.strip_suffix(".gguf")?,
    };
    // Most uploaders separate the quant with '-' (`Llama-3.1-8B-Q4_K_M`);
    // TheBloke-style names use '.' (`mixtral-8x7b-instruct-v0.1.Q5_K_M`).
    let parts: Vec<&str> = stem.split(['-', '.']).collect();
    let looks_like_quant = |p: &str| {
        let p = p.to_ascii_uppercase();
        (p.starts_with('Q') && p[1..].starts_with(|c: char| c.is_ascii_digit()))
            || p.starts_with("IQ")
            || p.starts_with("TQ")
            || matches!(p.as_str(), "F16" | "BF16" | "F32")
            // Also `MXFP4_MOE`: MXFP4 experts, other tensors at higher precision.
            || p.starts_with("MXFP4")
            || p.starts_with("NVFP4")
    };
    let i = parts.iter().rposition(|p| looks_like_quant(p))?;
    // Unsloth "UD-" (dynamic) quants keep their prefix.
    let start = if i > 0 && parts[i - 1].eq_ignore_ascii_case("UD") {
        i - 1
    } else {
        i
    };
    Some(parts[start..=i].join("-"))
}

#[cfg(test)]
mod tests {
    use super::reader::{self, tests::HeaderBuilder};
    use super::*;

    fn hybrid_header() -> GgufFile {
        let bytes = HeaderBuilder::default()
            .str("general.architecture", "qwen4exp")
            .u32("qwen4exp.block_count", 5) // 4 main blocks + 1 MTP block
            .u32("qwen4exp.nextn_predict_layers", 1)
            .u32("qwen4exp.context_length", 262_144)
            .u32("qwen4exp.embedding_length", 2048)
            .u32("qwen4exp.attention.head_count", 16)
            .u32("qwen4exp.attention.head_count_kv", 2)
            .u32("qwen4exp.attention.key_length", 256)
            .u32("qwen4exp.attention.value_length", 256)
            .u32("qwen4exp.attention.indexer.key_length", 128)
            .u32_array("qwen4exp.attention.recurrent_layers", &[1, 1, 1, 0, 0])
            .u32("qwen4exp.ssm.conv_kernel", 4)
            .u32("qwen4exp.ssm.inner_size", 4096)
            .u32("qwen4exp.ssm.state_size", 128)
            .u32("qwen4exp.ssm.group_count", 16)
            .string_array("tokenizer.ggml.tokens", &["a", "b", "c"])
            .tensor("token_embd.weight", &[2048, 3], 8)
            .tensor("per_layer_token_embd.weight", &[128, 1024], 8)
            .tensor("blk.0.attn_qkv_gate.weight", &[2048, 256], 8)
            .tensor("blk.0.ffn_up_exps.weight", &[2048, 512, 8], 14)
            .tensor("blk.3.ffn_down_chexps.weight", &[512, 2048, 8], 14)
            .tensor("blk.3.ffn_up_shexp.weight", &[2048, 512], 8)
            .tensor("blk.4.nextn.eh_proj.weight", &[4096, 2048], 8)
            .tensor("output_norm.weight", &[2048], 0)
            .build();
        reader::parse(bytes.as_slice()).unwrap()
    }

    #[test]
    fn reads_the_publishers_sampling_settings() {
        let bytes = HeaderBuilder::default()
            .str("general.architecture", "llama")
            .f32("general.sampling.temp", 1.0)
            .i32("general.sampling.top_k", 20)
            .f32("general.sampling.top_p", 0.95)
            .build();
        let file = reader::parse(bytes.as_slice()).unwrap();
        assert_eq!(
            recommended_sampling(&file),
            [("temp", 1.0), ("top-k", 20.0), ("top-p", 0.95)]
        );
        let bare = HeaderBuilder::default()
            .str("general.architecture", "llama")
            .build();
        assert!(recommended_sampling(&reader::parse(bare.as_slice()).unwrap()).is_empty());
    }

    #[test]
    fn refuses_the_split_expert_layout_llama_cpp_no_longer_loads() {
        // TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF (December 2023) stores
        // `blk.N.ffn_down.E.weight` per expert; current llama.cpp requires
        // `blk.N.ffn_down_exps.weight` and fails to load such files.
        let bytes = HeaderBuilder::default()
            .str("general.architecture", "llama")
            .u32("llama.block_count", 1)
            .u32("llama.attention.head_count_kv", 8)
            .u32("llama.expert_count", 8)
            .u32("llama.expert_used_count", 2)
            .tensor("blk.0.attn_q.weight", &[64, 64], 0)
            .tensor("blk.0.ffn_gate_inp.weight", &[64, 8], 0)
            .tensor("blk.0.ffn_down.0.weight", &[128, 64], 0)
            .tensor("blk.0.ffn_down.1.weight", &[128, 64], 0)
            .build();
        let file = reader::parse(bytes.as_slice()).unwrap();
        let meta = ModelMetadata::from_gguf(&file).unwrap();
        let err = WeightBreakdown::from_tensors(&meta, &file.tensors).unwrap_err();
        assert!(matches!(err, GgufError::Unsupported(_)), "{err}");
        assert!(err.to_string().contains("newer GGUF conversion"), "{err}");
    }

    #[test]
    fn refuses_looped_models() {
        // A looped model's cache and layer count are not its blocks', so a
        // plan from the blocks alone would be wrong; it must be refused with
        // the reason, whatever the architecture is called.
        let bytes = HeaderBuilder::default()
            .str("general.architecture", "anyloop")
            .u32("anyloop.block_count", 24)
            .u32("anyloop.attention.head_count_kv", 8)
            .u32("anyloop.loop.start", 8)
            .u32("anyloop.loop.end", 16)
            .u32("anyloop.loop.count", 3)
            .tensor("blk.0.attn_q.weight", &[64, 64], 0)
            .build();
        let file = reader::parse(bytes.as_slice()).unwrap();
        let err = ModelMetadata::from_gguf(&file).unwrap_err();
        assert!(matches!(err, GgufError::Unsupported(_)), "{err}");
        assert!(err.to_string().contains("looped"), "{err}");

        // Every block repeated (`num_loops`); one pass is an ordinary model.
        let whole = |loops: u32| {
            let bytes = HeaderBuilder::default()
                .str("general.architecture", "anyloop")
                .u32("anyloop.block_count", 24)
                .u32("anyloop.attention.head_count_kv", 8)
                .u32("anyloop.num_loops", loops)
                .tensor("blk.0.attn_q.weight", &[64, 64], 0)
                .build();
            ModelMetadata::from_gguf(&reader::parse(bytes.as_slice()).unwrap())
        };
        assert!(matches!(whole(2), Err(GgufError::Unsupported(_))));
        assert!(whole(1).is_ok());
    }

    #[test]
    fn reads_hybrid_layout_and_mtp_blocks() {
        let meta = ModelMetadata::from_gguf(&hybrid_header()).unwrap();
        assert_eq!(meta.block_count, 4);
        assert_eq!(meta.mtp_block_count, 1);
        assert_eq!(
            meta.blocks,
            vec![
                BlockMemory::Recurrent,
                BlockMemory::Recurrent,
                BlockMemory::Recurrent,
                BlockMemory::Attention { kv_heads: 2 }
            ]
        );
        assert_eq!(meta.indexer_key_length, 128);
        assert_eq!(meta.vocab_size, 3);
        // conv: 3 × (4096 + 2·16·128) = 24576; state: 128 × 4096 = 524288.
        assert_eq!(meta.recurrent_state_elements, 24_576 + 524_288);
    }

    #[test]
    fn interval_and_sliding_window_layouts() {
        let bytes = HeaderBuilder::default()
            .str("general.architecture", "qwen3next")
            .u32("qwen3next.block_count", 8)
            .u32("qwen3next.attention.head_count_kv", 2)
            .u32("qwen3next.full_attention_interval", 4)
            .build();
        let meta = ModelMetadata::from_gguf(&reader::parse(bytes.as_slice()).unwrap()).unwrap();
        assert_eq!(meta.attention_block_count(), 2);
        assert_eq!(meta.blocks[3], BlockMemory::Attention { kv_heads: 2 });

        let bytes = HeaderBuilder::default()
            .str("general.architecture", "gemma3")
            .u32("gemma3.block_count", 6)
            .u32("gemma3.attention.head_count_kv", 4)
            .u32("gemma3.attention.sliding_window", 1024)
            .u32("gemma3.attention.sliding_window_pattern", 6)
            .build();
        let meta = ModelMetadata::from_gguf(&reader::parse(bytes.as_slice()).unwrap()).unwrap();
        assert_eq!(
            meta.blocks[0],
            BlockMemory::SlidingWindow {
                kv_heads: 4,
                window: 1024
            }
        );
        assert_eq!(
            meta.blocks[5],
            BlockMemory::Attention { kv_heads: 4 },
            "every 6th block is global"
        );
    }

    /// Real Gemma 3, gpt-oss and Qwen3-Next files carry a window size but no
    /// pattern or interval: llama.cpp supplies those in code.
    #[test]
    fn architecture_defaults_fill_in_missing_layout_keys() {
        let layout = |arch: &str, n: u32, window: Option<u32>| -> Vec<char> {
            let mut b = HeaderBuilder::default()
                .str("general.architecture", arch)
                .u32(&format!("{arch}.block_count"), n)
                .u32(&format!("{arch}.attention.head_count_kv"), 4);
            if let Some(w) = window {
                b = b.u32(&format!("{arch}.attention.sliding_window"), w);
            }
            let meta =
                ModelMetadata::from_gguf(&reader::parse(b.build().as_slice()).unwrap()).unwrap();
            meta.blocks
                .iter()
                .map(|b| match b {
                    BlockMemory::Attention { .. } => 'F',
                    BlockMemory::SlidingWindow { .. } => 's',
                    BlockMemory::Recurrent => 'r',
                })
                .collect()
        };
        let s = |text: &str| text.chars().collect::<Vec<_>>();
        assert_eq!(layout("gemma3", 12, Some(1024)), s("sssssFsssssF"));
        assert_eq!(
            layout("gemma3", 6, None),
            s("FFFFFF"),
            "no window: global attention"
        );
        assert_eq!(layout("gpt-oss", 4, Some(128)), s("sFsF"));
        assert_eq!(
            layout("gemma2", 4, None),
            s("sFsF"),
            "Gemma 2's window defaults to 4096"
        );
        assert_eq!(
            layout("smallthinker", 8, Some(4096)),
            s("FsssFsss"),
            "full attention first"
        );
        assert_eq!(layout("qwen3next", 8, None), s("rrrFrrrF"));
        assert_eq!(
            layout("llama", 4, Some(4096)),
            s("FFFF"),
            "unknown pattern: assume full"
        );
    }

    #[test]
    fn groups_tensors_by_placement() {
        let file = hybrid_header();
        let meta = ModelMetadata::from_gguf(&file).unwrap();
        let w = WeightBreakdown::from_tensors(&meta, &file.tensors).unwrap();
        let q8 = |elements: u64| elements / 32 * 34;
        let q6k = |elements: u64| elements / 256 * 210;

        assert_eq!(w.token_embd_bytes, q8(2048 * 3));
        assert_eq!(w.per_layer_token_embd_bytes, q8(128 * 1024));
        assert_eq!(
            w.block_expert_bytes,
            vec![q6k(2048 * 512 * 8), 0, 0, q6k(512 * 2048 * 8)]
        );
        assert_eq!(
            w.block_dense_bytes[3],
            q8(2048 * 512),
            "shared expert is dense"
        );
        assert_eq!(w.mtp_bytes, q8(4096 * 2048));
        // No output.weight: tied embeddings, so token_embd is counted again.
        assert_eq!(w.output_bytes, 2048 * 4 + w.token_embd_bytes);
        assert_eq!(
            w.total_bytes,
            w.token_embd_bytes
                + w.per_layer_token_embd_bytes
                + w.block_bytes()
                + w.mtp_bytes
                + 2048 * 4
        );
    }

    #[test]
    fn quant_labels_from_file_names() {
        let label = |name: &str| quant_label_from_path(Path::new(name));
        assert_eq!(
            label("Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf").as_deref(),
            Some("UD-Q6_K_XL")
        );
        assert_eq!(
            label("granite-3.3-2b-instruct-Q4_K_M.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(label("gpt-oss-20b-MXFP4.gguf").as_deref(), Some("MXFP4"));
        assert_eq!(
            label("GLM-4.7-Flash-MXFP4_MOE.gguf").as_deref(),
            Some("MXFP4_MOE")
        );
        assert_eq!(
            label("Llama-3.3-70B-Instruct-IQ3_M.gguf").as_deref(),
            Some("IQ3_M")
        );
        assert_eq!(label("mmproj-BF16.gguf").as_deref(), Some("BF16"));
        // TheBloke's naming, used by thousands of older repos.
        assert_eq!(
            label("mixtral-8x7b-instruct-v0.1.Q5_K_M.gguf").as_deref(),
            Some("Q5_K_M")
        );
        assert_eq!(label("model.gguf"), None);
    }

    /// Runs against a real model when `LLAMA_TUNER_TEST_GGUF` points at one
    /// (any shard). Checks the type table against the file's own layout.
    #[test]
    #[ignore = "needs a local GGUF file; set LLAMA_TUNER_TEST_GGUF"]
    fn real_model_sizes_match_file_layout() {
        let path = std::env::var("LLAMA_TUNER_TEST_GGUF").expect("set LLAMA_TUNER_TEST_GGUF");
        let model = reader::read_model(Path::new(&path)).unwrap();
        let meta = ModelMetadata::from_gguf(&model.header).unwrap();
        let w = WeightBreakdown::from_tensors(&meta, &model.tensors).unwrap();

        // Per shard, consecutive offsets bound each tensor's size (plus alignment padding).
        for shard in &model.shards {
            let file = reader::read_file(shard).unwrap();
            let file_len = std::fs::metadata(shard).unwrap().len();
            let mut tensors = file.tensors.clone();
            tensors.sort_by_key(|t| t.offset);
            for (i, t) in tensors.iter().enumerate() {
                let end = tensors
                    .get(i + 1)
                    .map_or(file_len - file.data_offset, |next| next.offset);
                let room = end - t.offset;
                let bytes = t.n_bytes().unwrap();
                assert!(
                    bytes <= room && room - bytes < 64,
                    "{}: {bytes} bytes in a {room}-byte slot",
                    t.name
                );
            }
        }
        assert!(w.total_bytes <= model.file_bytes);
        assert!(
            model.file_bytes - w.total_bytes < 64 << 20,
            "header + padding should be small"
        );
    }
}
