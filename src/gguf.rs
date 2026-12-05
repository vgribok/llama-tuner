//! GGUF model metadata: the facts the solver needs about a model file.
//!
//! Implemented so far:
//! * the data types the solver consumes ([`ModelMetadata`], [`WeightBreakdown`]);
//! * expanding `attention.head_count_kv` into per-layer values for hybrid models;
//! * classifying tensors by name into offloadable groups.
//!
//! Still to do: reading the GGUF header (key/value metadata and the tensor
//! table) from a local file or over HTTP range requests.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// `general.architecture`, e.g. `qwen3moe`.
    pub architecture: String,
    /// `{arch}.block_count`: number of repeating transformer blocks.
    pub block_count: u32,
    /// `{arch}.context_length`: the context length the model was trained for.
    pub context_length: u32,
    /// KV heads for each block, `block_count` entries. Recurrent
    /// (linear-attention) blocks have 0: they keep a small fixed-size state
    /// instead of a KV cache that grows with context.
    pub kv_heads_per_layer: Vec<u32>,
    /// `{arch}.attention.key_length`: per-head dimension of K.
    pub key_length: u32,
    /// `{arch}.attention.value_length`: per-head dimension of V.
    pub value_length: u32,
}

/// `{arch}.attention.head_count_kv` comes either as one number for every
/// layer or as an array with one entry per layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HeadCountKv {
    Uniform(u32),
    PerLayer(Vec<u32>),
}

/// Expands the KV-head metadata to one value per block.
///
/// `full_attention_interval` is how Qwen3-Next-style hybrids describe their
/// layout. Every k-th block (counting from 1) is full attention and the rest
/// are recurrent (Gated DeltaNet). With k = 4, blocks 3, 7, 11, … keep a KV
/// cache, a 3:1 recurrent-to-attention ratio.
pub fn kv_heads_per_layer(
    block_count: u32,
    head_count_kv: &HeadCountKv,
    full_attention_interval: Option<u32>,
) -> Vec<u32> {
    match head_count_kv {
        HeadCountKv::PerLayer(heads) => {
            let mut heads = heads.clone();
            heads.resize(block_count as usize, 0);
            heads
        }
        HeadCountKv::Uniform(heads) => (0..block_count)
            .map(|block| match full_attention_interval {
                Some(k) if k > 1 && (block + 1) % k != 0 => 0,
                _ => *heads,
            })
            .collect(),
    }
}

/// Model weight bytes grouped by how the solver can move them to system RAM.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightBreakdown {
    /// Every tensor in the file.
    pub total_bytes: u64,
    /// `per_layer_token_embd`: a large lookup table that is cheap to serve
    /// from system RAM because each token only reads a few rows of it.
    pub per_layer_token_embd_bytes: u64,
    /// MoE expert tensors (`blk.N.ffn_*_exps.*`) per block. `block_count`
    /// entries for MoE models; empty or all zeros for dense models.
    pub expert_bytes_per_layer: Vec<u64>,
}

impl WeightBreakdown {
    /// Groups `(tensor name, size in bytes)` pairs from the GGUF tensor table.
    ///
    /// The `'a` lifetime only says the names are borrowed for the duration of
    /// the call; nothing is kept, so callers can pass slices of their own data.
    pub fn from_tensors<'a>(
        block_count: u32,
        tensors: impl IntoIterator<Item = (&'a str, u64)>,
    ) -> Self {
        let mut out = Self {
            total_bytes: 0,
            per_layer_token_embd_bytes: 0,
            expert_bytes_per_layer: vec![0; block_count as usize],
        };
        for (name, bytes) in tensors {
            out.total_bytes += bytes;
            if name.starts_with("per_layer_token_embd") {
                out.per_layer_token_embd_bytes += bytes;
            } else if let Some(slot) =
                expert_block(name).and_then(|b| out.expert_bytes_per_layer.get_mut(b))
            {
                // Blocks past `block_count` (e.g. MTP draft heads) stay "dense".
                *slot += bytes;
            }
        }
        out
    }

    pub fn expert_bytes(&self) -> u64 {
        self.expert_bytes_per_layer.iter().sum()
    }

    /// Everything that is neither PLE nor routed experts: attention, norms,
    /// shared experts, embeddings, output head.
    pub fn dense_bytes(&self) -> u64 {
        self.total_bytes
            .saturating_sub(self.per_layer_token_embd_bytes + self.expert_bytes())
    }
}

/// `blk.12.ffn_down_exps.weight` → `Some(12)`. Matches the same tensors as the
/// solver's `-ot "blk\.(…)\.ffn_.*_exps\.=CPU"` rule. Shared experts
/// (`_shexp`) and the router (`ffn_gate_inp`) are deliberately excluded.
fn expert_block(name: &str) -> Option<usize> {
    let (block, tensor) = name.strip_prefix("blk.")?.split_once('.')?;
    if tensor.starts_with("ffn_") && tensor.contains("_exps.") {
        block.parse().ok()
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_interval_leaves_kv_heads_only_on_attention_blocks() {
        let heads = kv_heads_per_layer(8, &HeadCountKv::Uniform(2), Some(4));
        assert_eq!(heads, vec![0, 0, 0, 2, 0, 0, 0, 2]);
    }

    #[test]
    fn uniform_and_per_layer_head_counts() {
        assert_eq!(
            kv_heads_per_layer(3, &HeadCountKv::Uniform(8), None),
            vec![8, 8, 8]
        );
        // An interval of 1 means every block is full attention.
        assert_eq!(
            kv_heads_per_layer(2, &HeadCountKv::Uniform(8), Some(1)),
            vec![8, 8]
        );
        let per_layer = HeadCountKv::PerLayer(vec![4, 0]);
        assert_eq!(kv_heads_per_layer(3, &per_layer, None), vec![4, 0, 0]);
    }

    #[test]
    fn classifies_tensors_into_offload_groups() {
        let tensors = [
            ("token_embd.weight", 100),
            ("per_layer_token_embd.weight", 40),
            ("blk.0.attn_q.weight", 10),
            ("blk.0.ffn_gate_inp.weight", 1),
            ("blk.0.ffn_up_exps.weight", 30),
            ("blk.0.ffn_down_exps.weight", 30),
            ("blk.1.ffn_gate_up_exps.weight", 50),
            ("blk.1.ffn_down_shexp.weight", 5),
            ("blk.2.ffn_up_exps.weight", 7), // beyond block_count: counts as dense
            ("output.weight", 100),
        ];
        let w = WeightBreakdown::from_tensors(2, tensors);
        assert_eq!(w.total_bytes, 373);
        assert_eq!(w.per_layer_token_embd_bytes, 40);
        assert_eq!(w.expert_bytes_per_layer, vec![60, 50]);
        assert_eq!(w.dense_bytes(), 373 - 40 - 110);
    }
}
