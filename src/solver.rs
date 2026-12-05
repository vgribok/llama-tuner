//! Memory solver: picks a quantization and the `llama-server` flags that
//! place it in memory.
//!
//! The solver is pure (no I/O), so every rule is unit-tested. Its inputs are
//! the hardware profile, the GGUF figures of each available quant, the user's
//! preferences, and the flags the benchmark sweep chose. It works in four steps:
//!
//! 1. **Budget** ([`memory_budget`]). Each GPU may use what is free now minus
//!    a margin. A GPU that drives monitors also keeps a desktop allowance free.
//!    RAM keeps the headroom preset free, and never less than 4 GiB for the OS.
//!    Apple Silicon has one shared pool, so it is counted once.
//! 2. **Candidates.** Each quant gets a tier from its bits per weight (BPW).
//!    The user's tier is tried first, best BPW first; lighter tiers follow.
//! 3. **Placement.** llama.cpp assigns whole layers to devices in order: the
//!    first `L` blocks to the CPU, then a contiguous run on each GPU, with the
//!    output layer on the last GPU used. The solver tries, in order: everything
//!    on GPUs; the routed MoE experts of more and more blocks moved to RAM
//!    (`-ot`); then whole blocks moved to the CPU (`-ngl`). Each GPU is checked
//!    against its own budget, and the fastest GPU is filled first.
//! 4. **Flags.** Layer counts for `--tensor-split`, `--fit-target` margins,
//!    threads, and mmap/lazy loading.
//!
//! These are estimates made before download. Once the model is on disk,
//! llama.cpp's own fitter (`--fit`, on by default) measures exactly, and
//! [`LaunchPlan::fit_target_mib`] hands it our per-GPU margins.

use std::ops::Range;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::gguf::{BlockMemory, ModelMetadata, WeightBreakdown};
use crate::hardware::{Arch, Backend, GIB, HardwareProfile, MIB, Os, fmt_gib};

// ---------------------------------------------------------------------------
// Constants: each one mirrors a llama.cpp default or is a stated safety choice
// ---------------------------------------------------------------------------

/// RAM always left to the OS, whatever the headroom preset says.
pub const OS_RAM_FLOOR_BYTES: u64 = 4 * GIB;

/// VRAM kept free above current usage on every GPU, for the driver context
/// and estimate error. Equals llama.cpp's default `--fit-target` (1024 MiB).
pub const GPU_MARGIN_BYTES: u64 = GIB;

/// Compute scratch per device that runs part of the model. Measured compute
/// buffers with flash attention and the default micro-batch are 0.2–0.5 GiB;
/// the logits buffer is counted separately.
pub const COMPUTE_SCRATCH_BYTES: u64 = 512 * MIB;

/// llama.cpp's default micro-batch (`-ub`). The logits buffer holds one f32
/// row of `vocab_size` values per micro-batch token.
pub const UBATCH_TOKENS: u64 = 512;

/// `llama-server` slots with the default `-np auto`. With the default unified
/// KV cache, `-c` is shared by all slots, but each slot keeps its own
/// recurrent state and sliding window.
pub const SERVER_SLOTS: u64 = 4;

/// With `--lazy-mode auto` (the default), llama.cpp reads CPU tensors larger
/// than this from disk on demand instead of loading them into RAM.
pub const LAZY_TENSOR_BYTES: u64 = 4 * GIB;

/// Above Q8_0's 8.5 bits per weight, quality no longer improves measurably.
/// F16 and BF16 score the same as Q8_0, so the smaller file wins.
const MAX_USEFUL_BPW: f64 = 8.5;

/// Keeps per-layer token embeddings (Engram / PLE tables) in system RAM.
///
/// Current llama.cpp always keeps input-layer tensors on the CPU, so this rule
/// changes nothing. AGENTS.md asks for it whenever the model exceeds VRAM, and
/// it documents the intent in the generated script.
pub const PLE_TO_CPU: &str = "per_layer_token_embd=CPU";

/// llama.cpp's own pattern for routed-expert tensors (`LLM_FFN_EXPS_REGEX`).
const EXPERT_TENSOR_REGEX: &str = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps";

// ---------------------------------------------------------------------------
// User-facing knobs
// ---------------------------------------------------------------------------

/// How much memory to leave for the OS and other apps (Requirements §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Headroom {
    Aggressive,
    #[default]
    Balanced,
    Light,
}

impl Headroom {
    /// System RAM kept free.
    ///
    /// The presets (8 / 24 / 32 GiB) are sized for large desktops, so each is
    /// capped at a share of total RAM (1/8, 1/4, 1/2). Without the cap,
    /// "Balanced" would leave a 32 GiB laptop only 8 GiB for the model. The
    /// result never drops below [`OS_RAM_FLOOR_BYTES`].
    pub fn ram_reserve_bytes(self, total_ram: u64) -> u64 {
        let (preset, cap) = match self {
            Self::Aggressive => (8 * GIB, total_ram / 8),
            Self::Balanced => (24 * GIB, total_ram / 4),
            Self::Light => (32 * GIB, total_ram / 2),
        };
        preset.min(cap).max(OS_RAM_FLOOR_BYTES).min(total_ram)
    }

    /// `(allowance, growth)` for a GPU that drives monitors.
    ///
    /// The allowance is the least VRAM the desktop keeps, whatever it uses
    /// now. Growth is room above current use, because opening a browser or
    /// a video adds to it. The reserve is the larger of the allowance and
    /// current use plus growth. Balanced uses the top of the requirements'
    /// 2–4 GB range because a 4K HDR desktop alone can take 2–3 GiB.
    pub fn display_vram(self, gpu_total: u64) -> (u64, u64) {
        match self {
            Self::Aggressive => (GIB, GIB),
            Self::Balanced => (4 * GIB, 2 * GIB),
            Self::Light => (gpu_total / 2, 2 * GIB),
        }
    }
}

/// Quality-versus-footprint preference (Requirements §4.3).
///
/// Tiers are bands of bits per weight in the repeating blocks, so any repo's
/// naming works: Max Quality holds Q5–Q8 (≥ 5.25), Balanced holds the Q4 and
/// IQ4 family (≥ 4.0), and Max Speed holds everything smaller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum QualityPriority {
    MaxQuality,
    #[default]
    Balanced,
    MaxSpeed,
}

impl QualityPriority {
    pub fn for_bits_per_weight(bpw: f64) -> Self {
        if bpw >= 5.25 {
            Self::MaxQuality
        } else if bpw >= 4.0 {
            Self::Balanced
        } else {
            Self::MaxSpeed
        }
    }

    /// This tier, then the lighter tiers the solver may fall back to. Never
    /// a heavier one: the user asked for at most this footprint.
    fn fallback_chain(self) -> &'static [QualityPriority] {
        match self {
            Self::MaxQuality => &[Self::MaxQuality, Self::Balanced, Self::MaxSpeed],
            Self::Balanced => &[Self::Balanced, Self::MaxSpeed],
            Self::MaxSpeed => &[Self::MaxSpeed],
        }
    }
}

/// KV cache element type (`--cache-type-k` / `--cache-type-v`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum KvCacheType {
    #[default]
    F16,
    Q8_0,
    Q4_0,
}

impl KvCacheType {
    pub fn as_flag(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }

    /// Bytes needed to store `elements` cached values. The quantized types
    /// pack each block of 32 values into 34 (q8_0) or 18 (q4_0) bytes.
    pub fn bytes_for(self, elements: u64) -> u64 {
        match self {
            Self::F16 => elements * 2,
            Self::Q8_0 => elements.div_ceil(32) * 34,
            Self::Q4_0 => elements.div_ceil(32) * 18,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Preferences {
    pub headroom: Headroom,
    pub priority: QualityPriority,
    /// Requested context window in tokens (32K … 512K).
    pub context_tokens: u32,
    /// Replaces the headroom preset's allowance on display-attached GPUs.
    pub display_vram_reserve_override: Option<u64>,
    /// Use the model's MTP layers for speculative decoding (the "Coding &
    /// Agents" workload). Ignored if the model has none.
    pub mtp: bool,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            headroom: Headroom::default(),
            priority: QualityPriority::default(),
            context_tokens: 32_768,
            display_vram_reserve_override: None,
            mtp: false,
        }
    }
}

/// Hardware-optimal flags locked in by the `llama-bench` sweep (`bench.rs`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BaseFlags {
    /// Winning thread count; `None` means "use the performance-core count".
    pub threads: Option<u32>,
    pub flash_attn: bool,
    pub kv_cache_type: KvCacheType,
}

impl Default for BaseFlags {
    fn default() -> Self {
        Self {
            threads: None,
            flash_attn: true,
            kv_cache_type: KvCacheType::F16,
        }
    }
}

// ---------------------------------------------------------------------------
// Model input
// ---------------------------------------------------------------------------

/// One downloadable quantized file of the target model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantVariant {
    /// Quant label as it appears in the file name, e.g. `UD-Q4_K_XL`.
    pub label: String,
    pub weights: WeightBreakdown,
}

/// The target model: architecture facts shared by all quants, plus the quants.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCandidate {
    pub name: String,
    pub metadata: ModelMetadata,
    pub variants: Vec<QuantVariant>,
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

/// Planned use of one GPU, for display and sanity checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceEstimate {
    pub name: String,
    /// llama.cpp layers on this GPU (its entry in `--tensor-split`).
    pub layers: u32,
    pub planned_bytes: u64,
    pub usable_bytes: u64,
}

/// Memory figures behind a [`LaunchPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub struct MemoryEstimate {
    pub devices: Vec<DeviceEstimate>,
    /// Resident system RAM: CPU-side weights, caches and compute buffers.
    pub host_bytes: u64,
    pub host_usable_bytes: u64,
    /// KV cache plus recurrent state, all blocks.
    pub cache_bytes: u64,
    pub cache_on_gpu_bytes: u64,
    /// The per-layer embedding table is read from disk on demand, so it is
    /// not in `host_bytes`.
    pub ple_on_disk: bool,
}

/// The solver's answer: which quant to download and how to place it.
/// `emitter.rs` turns this into `llama-server` arguments.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LaunchPlan {
    pub quant: String,
    pub bits_per_weight: f64,
    pub tier: QualityPriority,
    pub backend: Backend,
    /// Context window after clamping to the model's trained maximum (`-c`).
    pub context_tokens: u32,
    /// `-ngl`. llama.cpp counts the output layer and any MTP blocks as layers,
    /// so "everything" is `block_count + mtp_block_count + 1`.
    pub gpu_layers: u32,
    /// `--tensor-split` as llama.cpp layer counts, one per backend GPU in
    /// device order. `None` with fewer than two GPUs.
    pub tensor_split: Option<Vec<u32>>,
    /// `-ot` rules.
    pub tensor_overrides: Vec<String>,
    /// `--fit-target` margins, one per backend GPU, for when llama.cpp's
    /// fitter places the model itself.
    pub fit_target_mib: Vec<u64>,
    pub threads: u32,
    pub flash_attn: bool,
    pub kv_cache_type: KvCacheType,
    /// `--load-mode mmap --lazy-mode on`: the weights in RAM exceed 70% of
    /// physical memory.
    pub mmap_lazy_load: bool,
    /// Speculative decoding with the model's MTP layers.
    pub mtp: bool,
    pub memory: MemoryEstimate,
    /// Plain-language explanations of non-obvious choices, for the user.
    pub notes: Vec<String>,
}

#[derive(Debug, Error)]
pub enum SolverError {
    #[error("invalid model metadata: {0}")]
    InvalidModel(String),

    #[error(
        "none of the available quantizations ({available}) are in the {priority:?} tier or a lighter one"
    )]
    NoMatchingQuant {
        priority: QualityPriority,
        available: String,
    },

    #[error(
        "no quantization fits: the smallest candidate, {quant}, needs about {} for weights and cache, but only {} is usable",
        fmt_gib(*.needed_bytes),
        fmt_gib(*.available_bytes)
    )]
    DoesNotFit {
        quant: String,
        needed_bytes: u64,
        available_bytes: u64,
    },
}

// ---------------------------------------------------------------------------
// Step 1: memory budget
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceBudget {
    /// Position in `HardwareProfile::gpus`.
    pub gpu_index: usize,
    pub name: String,
    pub bandwidth_gbps: Option<u32>,
    pub drives_display: bool,
    /// VRAM in use when the hardware was probed (desktop, other apps).
    pub in_use_bytes: u64,
    /// VRAM llama.cpp must leave alone, including what is in use now.
    pub reserve_bytes: u64,
    pub usable_bytes: u64,
}

impl DeviceBudget {
    /// llama.cpp's fitter measures free memory at launch, so its margin is
    /// the reserve minus what was already in use.
    pub fn fit_target_bytes(&self) -> u64 {
        self.reserve_bytes - self.in_use_bytes
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MemoryBudget {
    /// GPUs the backend can drive, in llama.cpp device order.
    pub devices: Vec<DeviceBudget>,
    pub ram_total_bytes: u64,
    pub ram_reserve_bytes: u64,
    /// RAM left after the reserve. With unified memory this is the whole
    /// shared pool, GPU share included.
    pub ram_usable_bytes: u64,
    pub unified_memory: bool,
}

pub fn memory_budget(hw: &HardwareProfile, backend: Backend, prefs: &Preferences) -> MemoryBudget {
    let ram_total_bytes = hw.memory.total_bytes;
    let ram_reserve_bytes = prefs.headroom.ram_reserve_bytes(ram_total_bytes);
    let ram_usable_bytes = ram_total_bytes - ram_reserve_bytes;

    let devices: Vec<DeviceBudget> = hw
        .gpus
        .iter()
        .enumerate()
        .filter(|(_, gpu)| backend.can_use(gpu))
        .map(|(gpu_index, gpu)| {
            let total = gpu.vram_total_bytes;
            let (in_use_bytes, reserve_bytes) = if gpu.unified_memory {
                // One pool: the RAM headroom already covers the desktop.
                // `total` is Metal's working-set limit; stay a margin below
                // it, and never plan past the RAM budget.
                let usable = total.saturating_sub(GPU_MARGIN_BYTES).min(ram_usable_bytes);
                (0, total - usable)
            } else {
                let in_use = gpu
                    .vram_free_bytes
                    .map_or(0, |free| total.saturating_sub(free));
                let (allowance, growth) = if gpu.drives_display {
                    let (allowance, growth) = prefs.headroom.display_vram(total);
                    (
                        prefs.display_vram_reserve_override.unwrap_or(allowance),
                        growth,
                    )
                } else {
                    (0, GPU_MARGIN_BYTES)
                };
                (in_use, allowance.max(in_use + growth).min(total))
            };
            DeviceBudget {
                gpu_index,
                name: gpu.name.clone(),
                bandwidth_gbps: gpu.bandwidth_gbps,
                drives_display: gpu.drives_display && !gpu.unified_memory,
                in_use_bytes,
                reserve_bytes,
                usable_bytes: total - reserve_bytes,
            }
        })
        .collect();

    MemoryBudget {
        unified_memory: devices.iter().any(|d| hw.gpus[d.gpu_index].unified_memory),
        devices,
        ram_total_bytes,
        ram_reserve_bytes,
        ram_usable_bytes,
    }
}

impl MemoryBudget {
    fn fits(&self, p: &Placement) -> bool {
        if self.unified_memory {
            // GPU and CPU shares come out of the same RAM.
            p.device_bytes.iter().sum::<u64>() + p.host.bytes <= self.ram_usable_bytes
        } else {
            p.host.bytes <= self.ram_usable_bytes
        }
    }

    /// Total memory a model could occupy, for error messages.
    fn total_usable(&self) -> u64 {
        if self.unified_memory {
            self.ram_usable_bytes
        } else {
            self.ram_usable_bytes + self.devices.iter().map(|d| d.usable_bytes).sum::<u64>()
        }
    }
}

// ---------------------------------------------------------------------------
// Cache sizes
// ---------------------------------------------------------------------------

/// Cache bytes for each main block at `context_tokens`: a KV cache for
/// attention blocks, a fixed recurrent state for linear-attention blocks.
pub fn block_cache_bytes(meta: &ModelMetadata, context_tokens: u32, kv: KvCacheType) -> Vec<u64> {
    let ctx = u64::from(context_tokens);
    meta.blocks
        .iter()
        .map(|block| match *block {
            BlockMemory::Attention { kv_heads } => attention_cache_bytes(meta, kv_heads, ctx, kv),
            BlockMemory::SlidingWindow { kv_heads, window } => {
                // llama.cpp sizes a sliding-window cache to one window per
                // slot plus a micro-batch, rounded up to 256 cells.
                let cells =
                    (u64::from(window) * SERVER_SLOTS + UBATCH_TOKENS).next_multiple_of(256);
                attention_cache_bytes(meta, kv_heads, cells.min(ctx), kv)
            }
            // Recurrent state is f32, one copy per slot.
            BlockMemory::Recurrent => meta.recurrent_state_elements * 4 * SERVER_SLOTS,
        })
        .collect()
}

fn attention_cache_bytes(meta: &ModelMetadata, kv_heads: u32, cells: u64, kv: KvCacheType) -> u64 {
    let row = if meta.mla_cache_length > 0 {
        // MLA caches one compressed row per token instead of K and V per head.
        u64::from(meta.mla_cache_length)
    } else {
        u64::from(kv_heads) * u64::from(meta.key_length + meta.value_length)
    };
    kv.bytes_for(row * cells) + kv.bytes_for(u64::from(meta.indexer_key_length) * cells)
}

/// The MTP draft context keeps its own cache: one attention layer per MTP block.
fn mtp_cache_bytes(meta: &ModelMetadata, context_tokens: u32, kv: KvCacheType) -> u64 {
    let kv_heads =
        meta.blocks
            .iter()
            .rev()
            .find_map(|block| match *block {
                BlockMemory::Attention { kv_heads }
                | BlockMemory::SlidingWindow { kv_heads, .. } => Some(kv_heads),
                BlockMemory::Recurrent => None,
            })
            .unwrap_or(0);
    u64::from(meta.mtp_block_count)
        * attention_cache_bytes(meta, kv_heads, u64::from(context_tokens), kv)
}

// ---------------------------------------------------------------------------
// Step 3: placement
// ---------------------------------------------------------------------------

/// One quant's memory needs at the chosen context, in the units llama.cpp
/// places. The `'a` lifetime says the struct borrows its slices and cannot
/// outlive them; no copies are made.
struct Footprint<'a> {
    weights: &'a WeightBreakdown,
    /// Per main block.
    cache: &'a [u64],
    /// The output layer: output weights, plus MTP weights if MTP is on.
    output_weights: u64,
    /// MTP draft cache (0 if MTP is off).
    output_cache: u64,
    /// Logits buffers: the main context, plus the draft context with MTP.
    logits: u64,
}

impl Footprint<'_> {
    fn new<'a>(
        meta: &ModelMetadata,
        weights: &'a WeightBreakdown,
        cache: &'a [u64],
        mtp_cache: Option<u64>,
    ) -> Footprint<'a> {
        let logits = u64::from(meta.vocab_size) * UBATCH_TOKENS * 4;
        let mtp = mtp_cache.is_some();
        Footprint {
            weights,
            cache,
            output_weights: weights.output_bytes + if mtp { weights.mtp_bytes } else { 0 },
            output_cache: mtp_cache.unwrap_or(0),
            logits: if mtp { 2 * logits } else { logits },
        }
    }

    /// Bytes a block puts on its GPU. A light block has its routed experts in RAM.
    fn block_on_gpu(&self, b: usize, light: bool) -> u64 {
        let experts = if light {
            0
        } else {
            self.weights.block_expert_bytes[b]
        };
        self.weights.block_dense_bytes[b] + experts + self.cache[b]
    }

    fn output_on_gpu(&self) -> u64 {
        self.output_weights + self.output_cache + self.logits
    }

    fn cache_bytes(&self) -> u64 {
        self.cache.iter().sum::<u64>() + self.output_cache
    }

    /// System RAM used when blocks `[0, cpu_blocks)` and the experts of
    /// `light` run on the CPU.
    fn host(
        &self,
        cpu_blocks: usize,
        light: &Range<usize>,
        output_on_cpu: bool,
        total_ram: u64,
    ) -> HostUse {
        let w = self.weights;
        let ple = w.per_layer_token_embd_bytes;
        // The input layer always stays on the CPU.
        let mut weights = w.token_embd_bytes + ple;
        let mut cache = 0;
        let mut compute = 0;
        for b in 0..cpu_blocks {
            weights += w.block_dense_bytes[b] + w.block_expert_bytes[b];
            cache += self.cache[b];
        }
        // A `Range` is an iterator, and iterating consumes it, so iterate a
        // clone instead of moving out of the borrowed one.
        for b in light.clone() {
            weights += w.block_expert_bytes[b];
        }
        if output_on_cpu {
            weights += self.output_weights;
            cache += self.output_cache;
            compute += self.logits;
        }
        if cpu_blocks > 0 || !light.is_empty() || output_on_cpu {
            compute += COMPUTE_SCRATCH_BYTES;
        }

        let mmap_lazy = weights.saturating_mul(10) > total_ram.saturating_mul(7);
        let ple_lazy = ple > 0 && (mmap_lazy || ple > LAZY_TENSOR_BYTES);
        let resident = if ple_lazy { weights - ple } else { weights };
        HostUse {
            bytes: resident + cache + compute,
            mmap_lazy,
            ple_lazy,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HostUse {
    /// Resident RAM.
    bytes: u64,
    /// Weights in RAM (counting a lazy PLE table) exceed 70% of physical RAM.
    mmap_lazy: bool,
    /// The PLE table is read from disk on demand and costs no resident RAM.
    ple_lazy: bool,
}

/// Where one quant's layers go.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Placement {
    /// Main blocks `[0, cpu_blocks)` run entirely on the CPU.
    cpu_blocks: usize,
    /// GPU blocks whose routed experts run on the CPU.
    light: Range<usize>,
    /// llama.cpp layers per backend GPU. The output layer, and any MTP
    /// blocks, are counted on the last GPU used.
    device_layers: Vec<u32>,
    device_bytes: Vec<u64>,
    gpu_layers: u32,
    host: HostUse,
    cache_on_gpu: u64,
}

impl Placement {
    fn fully_on_gpu(&self) -> bool {
        self.gpu_layers > 0 && self.cpu_blocks == 0 && self.light.is_empty()
    }
}

/// Finds the placement that keeps the most work on the GPUs, or `None` if the
/// quant does not fit at all.
fn place(fp: &Footprint, meta: &ModelMetadata, budget: &MemoryBudget) -> Option<Placement> {
    let n = meta.block_count as usize;
    let devices = &budget.devices;
    let total_ram = budget.ram_total_bytes;

    if !devices.is_empty() {
        let caps: Vec<u64> = devices
            .iter()
            .map(|d| d.usable_bytes.saturating_sub(COMPUTE_SCRATCH_BYTES))
            .collect();
        let from_back = fill_from_back(devices);

        for (cpu_blocks, light_count) in offload_steps(n, fp.weights.expert_bytes() > 0) {
            // Light blocks come last in fill order, so the fastest GPU gets
            // full blocks. Front fill ends at the top block; back fill ends
            // at the lowest GPU block.
            let light = if from_back {
                cpu_blocks..cpu_blocks + light_count
            } else {
                n - light_count..n
            };
            let items: Vec<u64> = (cpu_blocks..n)
                .map(|b| fp.block_on_gpu(b, light.contains(&b)))
                .chain([fp.output_on_gpu()])
                .collect();
            // `let ... else` binds on success and must leave the loop
            // iteration otherwise; here it skips to the next step.
            let Some((mut device_layers, bytes)) = fill(&items, &caps, from_back) else {
                continue;
            };
            let output_device = device_layers.iter().rposition(|&count| count > 0)?;
            device_layers[output_device] += meta.mtp_block_count;
            let device_bytes = bytes
                .iter()
                .zip(&device_layers)
                .map(|(&b, &count)| {
                    if count > 0 {
                        b + COMPUTE_SCRATCH_BYTES
                    } else {
                        0
                    }
                })
                .collect();

            let placement = Placement {
                cpu_blocks,
                gpu_layers: (n - cpu_blocks) as u32 + meta.mtp_block_count + 1,
                host: fp.host(cpu_blocks, &light, false, total_ram),
                cache_on_gpu: fp.cache[cpu_blocks..].iter().sum::<u64>() + fp.output_cache,
                light,
                device_layers,
                device_bytes,
            };
            // RAM use usually grows with each step, but turning on lazy
            // loading can shrink it, so keep looking rather than give up.
            if budget.fits(&placement) {
                return Some(placement);
            }
        }
    }

    // Everything on the CPU (`-ngl 0`).
    let placement = Placement {
        cpu_blocks: n,
        light: 0..0,
        device_layers: vec![0; devices.len()],
        device_bytes: vec![0; devices.len()],
        gpu_layers: 0,
        host: fp.host(n, &(0..0), true, total_ram),
        cache_on_gpu: 0,
    };
    budget.fits(&placement).then_some(placement)
}

/// `(cpu_blocks, light_blocks)` pairs from least to most offload. Moving MoE
/// experts keeps attention and caches on the GPU, so all experts go before
/// the first whole block does.
fn offload_steps(n: usize, has_experts: bool) -> Vec<(usize, usize)> {
    if has_experts {
        (0..=n)
            .map(|k| (0, k))
            .chain((1..=n).map(|l| (l, n - l)))
            .collect()
    } else {
        (0..=n).map(|l| (l, 0)).collect()
    }
}

/// With llama.cpp's layer split, each token passes through every GPU in turn,
/// so time per token is the sum of bytes over bandwidth. Filling the fastest
/// GPU first minimises it. Device order is fixed, so if the fastest GPU sits
/// in the back half, filling runs from the last device (and the output layer)
/// backwards.
fn fill_from_back(devices: &[DeviceBudget]) -> bool {
    let fastest = (0..devices.len()).max_by_key(|&i| {
        (
            devices[i].bandwidth_gbps.unwrap_or(0),
            devices[i].usable_bytes,
        )
    });
    fastest.is_some_and(|i| 2 * i >= devices.len())
}

/// Greedy contiguous fill: each device, in fill order, takes the next items
/// while they fit. Returns item counts and bytes per device, or `None` if
/// items are left over.
fn fill(items: &[u64], caps: &[u64], from_back: bool) -> Option<(Vec<u32>, Vec<u64>)> {
    let mut counts = vec![0u32; caps.len()];
    let mut bytes = vec![0u64; caps.len()];
    let order: Vec<usize> = if from_back {
        (0..caps.len()).rev().collect()
    } else {
        (0..caps.len()).collect()
    };
    let mut placed = 0;
    for d in order {
        while placed < items.len() {
            let item = items[if from_back {
                items.len() - 1 - placed
            } else {
                placed
            }];
            if bytes[d] + item > caps[d] {
                break;
            }
            bytes[d] += item;
            counts[d] += 1;
            placed += 1;
        }
    }
    (placed == items.len()).then_some((counts, bytes))
}

/// A regex alternation matching the integers `lo..=hi`, grouped by tens to
/// stay short: `(27, 39)` → `2[7-9]|3[0-9]`. Used inside `-ot` rules, where
/// the surrounding `blk\.` and `\.` stop partial matches (`3[0-9]` cannot
/// match block 130).
pub fn numeric_range_regex(lo: u32, hi: u32) -> String {
    (lo / 10..=hi / 10)
        .map(|tens| {
            let first = if tens == lo / 10 { lo % 10 } else { 0 };
            let last = if tens == hi / 10 { hi % 10 } else { 9 };
            let prefix = if tens == 0 {
                String::new()
            } else {
                tens.to_string()
            };
            if first == last {
                format!("{prefix}{first}")
            } else {
                format!("{prefix}[{first}-{last}]")
            }
        })
        .collect::<Vec<_>>()
        .join("|")
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// A quant with its body BPW and tier.
struct Candidate<'a> {
    variant: &'a QuantVariant,
    bpw: f64,
    tier: QualityPriority,
}

/// Picks the best-fitting quant of `model` and how to place it on `hw`.
pub fn solve(
    hw: &HardwareProfile,
    model: &ModelCandidate,
    prefs: &Preferences,
    base: &BaseFlags,
) -> Result<LaunchPlan, SolverError> {
    let meta = &model.metadata;
    validate(meta, &model.variants)?;

    let windows_arm64 = hw.os == Os::Windows && hw.arch == Arch::Aarch64;
    // Safeguard: never offload to the GPU on Windows ARM64, even if a caller
    // hands us a profile with a GPU backend.
    let backend = if windows_arm64 {
        Backend::Cpu
    } else {
        hw.backend
    };

    let mut notes = Vec::new();
    let context_tokens = if meta.context_length > 0 && prefs.context_tokens > meta.context_length {
        notes.push(format!(
            "The requested context of {} tokens exceeds the model's trained maximum; using {}.",
            prefs.context_tokens, meta.context_length
        ));
        meta.context_length
    } else {
        prefs.context_tokens
    };
    let mtp = prefs.mtp && meta.mtp_block_count > 0;
    if prefs.mtp && !mtp {
        notes.push("This model has no MTP layers, so speculative decoding stays off.".into());
    }

    let kv = base.kv_cache_type;
    let cache = block_cache_bytes(meta, context_tokens, kv);
    let mtp_cache = mtp.then(|| mtp_cache_bytes(meta, context_tokens, kv));
    let budget = memory_budget(hw, backend, prefs);
    let tiers = candidates(model, prefs.priority)?;

    // A labelled block can `break` with a value: here, the first tier that
    // has a fitting candidate.
    let found = 'search: {
        for tier in &tiers {
            let fitting: Vec<(&Candidate, Placement)> = tier
                .iter()
                .filter_map(|c| {
                    let fp = Footprint::new(meta, &c.variant.weights, &cache, mtp_cache);
                    place(&fp, meta, &budget).map(|p| (c, p))
                })
                .collect();
            // Max Speed: a slightly smaller quant that stays entirely in VRAM
            // beats a larger one that spills to the CPU.
            let pick = match tier.first().map(|c| c.tier) {
                Some(QualityPriority::MaxSpeed) => fitting
                    .iter()
                    .position(|(_, p)| p.fully_on_gpu())
                    .unwrap_or(0),
                _ => 0,
            };
            if let Some(hit) = fitting.into_iter().nth(pick) {
                break 'search Some(hit);
            }
        }
        None
    };

    let Some((chosen, placement)) = found else {
        // `candidates()` never returns an empty list, so a smallest one exists.
        let smallest = tiers
            .iter()
            .flatten()
            .min_by_key(|c| c.variant.weights.total_bytes)
            .expect("candidate list is never empty");
        let w = &smallest.variant.weights;
        let lazy_ple = if w.per_layer_token_embd_bytes > LAZY_TENSOR_BYTES {
            w.per_layer_token_embd_bytes
        } else {
            0
        };
        return Err(SolverError::DoesNotFit {
            quant: smallest.variant.label.clone(),
            needed_bytes: w.total_bytes - lazy_ple + cache.iter().sum::<u64>(),
            available_bytes: budget.total_usable(),
        });
    };

    let w = &chosen.variant.weights;
    let fp = Footprint::new(meta, w, &cache, mtp_cache);
    let p = placement;

    let mut tensor_overrides = Vec::new();
    let vram_usable: u64 = budget.devices.iter().map(|d| d.usable_bytes).sum();
    if p.gpu_layers > 0 && w.per_layer_token_embd_bytes > 0 && w.total_bytes > vram_usable {
        tensor_overrides.push(PLE_TO_CPU.to_owned());
    }
    if !p.light.is_empty() {
        let (lo, hi) = (p.light.start as u32, p.light.end as u32 - 1);
        tensor_overrides.push(format!(
            r"blk\.({}){EXPERT_TENSOR_REGEX}=CPU",
            numeric_range_regex(lo, hi)
        ));
    }

    // ---- notes -----------------------------------------------------------
    if chosen.tier != prefs.priority {
        notes.push(format!(
            "No {:?} quantization fits (or the repo has none); using {} ({:.2} bits per weight) from the {:?} tier.",
            prefs.priority, chosen.variant.label, chosen.bpw, chosen.tier
        ));
    }
    for d in budget.devices.iter().filter(|d| d.drives_display) {
        notes.push(format!(
            "Keeping {} of {} free for the desktop ({} in use when probed).",
            fmt_gib(d.reserve_bytes),
            d.name,
            fmt_gib(d.in_use_bytes)
        ));
    }
    if !p.light.is_empty() {
        notes.push(format!(
            "MoE experts of blocks {}-{} run from system RAM; attention and caches stay in VRAM.",
            p.light.start,
            p.light.end - 1
        ));
    }
    if p.gpu_layers > 0 && p.cpu_blocks > 0 {
        notes.push(format!(
            "Blocks 0-{} of {} run on the CPU because VRAM is full, so generation will be slower.",
            p.cpu_blocks - 1,
            meta.block_count
        ));
    }
    if p.host.ple_lazy {
        notes.push(format!(
            "The {} per-layer embedding table stays on disk and is read on demand, so it uses almost no RAM.",
            fmt_gib(w.per_layer_token_embd_bytes)
        ));
    }
    if p.host.mmap_lazy {
        notes.push("Weights in system RAM exceed 70% of physical memory, so they load via mmap and lazy reads.".into());
    }
    let ram_needed = if budget.unified_memory {
        p.device_bytes.iter().sum::<u64>() + p.host.bytes
    } else {
        p.host.bytes
    };
    if ram_needed > hw.memory.available_bytes {
        notes.push(format!(
            "This plan needs about {} of RAM but only {} was free when probed; close other apps before launching.",
            fmt_gib(ram_needed),
            fmt_gib(hw.memory.available_bytes)
        ));
    }

    let devices = budget
        .devices
        .iter()
        .zip(p.device_layers.iter().zip(&p.device_bytes))
        .map(|(d, (&layers, &planned_bytes))| DeviceEstimate {
            name: d.name.clone(),
            layers,
            planned_bytes,
            usable_bytes: d.usable_bytes,
        })
        .collect();

    Ok(LaunchPlan {
        quant: chosen.variant.label.clone(),
        bits_per_weight: chosen.bpw,
        tier: chosen.tier,
        backend,
        context_tokens,
        gpu_layers: p.gpu_layers,
        tensor_split: (budget.devices.len() > 1 && p.gpu_layers > 0)
            .then(|| p.device_layers.clone()),
        tensor_overrides,
        fit_target_mib: budget
            .devices
            .iter()
            .map(|d| d.fit_target_bytes() / MIB)
            .collect(),
        threads: choose_threads(hw, base, windows_arm64),
        flash_attn: base.flash_attn,
        kv_cache_type: kv,
        mmap_lazy_load: p.host.mmap_lazy,
        mtp,
        memory: MemoryEstimate {
            devices,
            host_bytes: p.host.bytes,
            host_usable_bytes: budget.ram_usable_bytes,
            cache_bytes: fp.cache_bytes(),
            cache_on_gpu_bytes: p.cache_on_gpu,
            ple_on_disk: p.host.ple_lazy,
        },
        notes,
    })
}

/// Variants grouped by tier in fallback order, each group best first: highest
/// BPW (capped at [`MAX_USEFUL_BPW`]), then the smaller file.
fn candidates(
    model: &ModelCandidate,
    priority: QualityPriority,
) -> Result<Vec<Vec<Candidate<'_>>>, SolverError> {
    let tiers: Vec<Vec<Candidate>> = priority
        .fallback_chain()
        .iter()
        .map(|&tier| {
            let mut in_tier: Vec<Candidate> = model
                .variants
                .iter()
                .map(|variant| {
                    let bpw = variant.weights.block_bits_per_weight();
                    Candidate {
                        variant,
                        bpw,
                        tier: QualityPriority::for_bits_per_weight(bpw),
                    }
                })
                .filter(|c| c.tier == tier)
                .collect();
            in_tier.sort_by(|a, b| {
                let score = |c: &Candidate| c.bpw.min(MAX_USEFUL_BPW);
                score(b).total_cmp(&score(a)).then(
                    a.variant
                        .weights
                        .total_bytes
                        .cmp(&b.variant.weights.total_bytes),
                )
            });
            in_tier
        })
        .collect();

    if tiers.iter().all(Vec::is_empty) {
        let available = model
            .variants
            .iter()
            .map(|v| v.label.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(SolverError::NoMatchingQuant {
            priority,
            available,
        });
    }
    Ok(tiers)
}

fn choose_threads(hw: &HardwareProfile, base: &BaseFlags, windows_arm64: bool) -> u32 {
    if windows_arm64 {
        // Leave two cores for the OS and NVMe paging, whatever the benchmark said.
        return hw.cpu.physical_cores.saturating_sub(2).max(1);
    }
    base.threads.unwrap_or(hw.cpu.performance_cores).max(1)
}

fn validate(meta: &ModelMetadata, variants: &[QuantVariant]) -> Result<(), SolverError> {
    let n = meta.block_count as usize;
    if n == 0 {
        return Err(SolverError::InvalidModel("block_count is 0".into()));
    }
    if meta.blocks.len() != n {
        return Err(SolverError::InvalidModel(format!(
            "{} block layouts for {n} blocks",
            meta.blocks.len()
        )));
    }
    for v in variants {
        let w = &v.weights;
        if w.block_dense_bytes.len() != n || w.block_expert_bytes.len() != n {
            return Err(SolverError::InvalidModel(format!(
                "{}: per-block sizes for {} blocks, model has {n}",
                v.label,
                w.block_dense_bytes.len()
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests: the three canonical hardware profiles from AGENTS.md
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::{CpuInfo, GpuInfo, GpuVendor, MemoryInfo, select_backend};

    // ---- hardware fixtures -------------------------------------------------

    fn cpu(brand: &str, physical: u32, performance: u32, logical: u32) -> CpuInfo {
        CpuInfo {
            brand: brand.into(),
            physical_cores: physical,
            performance_cores: performance,
            logical_cores: logical,
        }
    }

    fn profile(
        os: Os,
        arch: Arch,
        cpu: CpuInfo,
        ram_gib: u64,
        gpus: Vec<GpuInfo>,
    ) -> HardwareProfile {
        HardwareProfile {
            backend: select_backend(os, arch, &gpus),
            os,
            arch,
            cpu,
            memory: MemoryInfo {
                total_bytes: ram_gib * GIB,
                available_bytes: ram_gib * GIB / 2,
            },
            gpus,
            notes: Vec::new(),
        }
    }

    /// Profile A: macOS M2 Max, 96 GB unified RAM, 38-core Metal GPU. Metal's
    /// working-set limit is 75% of RAM.
    fn profile_a() -> HardwareProfile {
        let mut gpu = GpuInfo::new("Apple M2 Max", GpuVendor::Apple, 72 * GIB);
        gpu.unified_memory = true;
        gpu.gpu_cores = Some(38);
        gpu.drives_display = true;
        profile(
            Os::Macos,
            Arch::Aarch64,
            cpu("Apple M2 Max", 12, 8, 12),
            96,
            vec![gpu],
        )
    }

    /// Profile B: Windows x64, RTX 3090 Ti 24 GB (compute, 0.5 GiB in use) +
    /// RTX 5060 Ti 16 GB (display, desktop using 2.5 GiB), 192 GB DDR5.
    fn profile_b() -> HardwareProfile {
        let mut compute = GpuInfo::new("NVIDIA GeForce RTX 3090 Ti", GpuVendor::Nvidia, 24 * GIB);
        compute.vram_free_bytes = Some(23 * GIB + 512 * MIB);
        let mut display = GpuInfo::new("NVIDIA GeForce RTX 5060 Ti", GpuVendor::Nvidia, 16 * GIB);
        display.drives_display = true;
        display.vram_free_bytes = Some(13 * GIB + 512 * MIB);
        profile(
            Os::Windows,
            Arch::X86_64,
            cpu("AMD Ryzen 9 9950X", 16, 16, 32),
            192,
            vec![compute, display],
        )
    }

    /// The AGENTS.md scenario: 8 GB reserved on the display GPU.
    fn prefs_b() -> Preferences {
        Preferences {
            display_vram_reserve_override: Some(8 * GIB),
            ..Preferences::default()
        }
    }

    /// Profile C: Windows ARM64 laptop, Snapdragon X Elite, 12 cores, 32 GB.
    fn profile_c() -> HardwareProfile {
        let adreno = GpuInfo::new(
            "Qualcomm(R) Adreno(TM) X1-85 GPU",
            GpuVendor::Qualcomm,
            512 * MIB,
        );
        profile(
            Os::Windows,
            Arch::Aarch64,
            cpu("Snapdragon(R) X Elite - X1E80100", 12, 12, 12),
            32,
            vec![adreno],
        )
    }

    // ---- model fixtures ----------------------------------------------------

    /// Qwen4-35B-A3B as read by `llama-tuner inspect` from unsloth's
    /// `UD-Q6_K_XL` GGUF: 40 blocks (every 4th is attention, the rest Gated
    /// DeltaNet) plus 1 MTP block, 256 experts, and a 20 GiB Engram table.
    fn qwen4_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: "qwen4exp".into(),
            block_count: 40,
            mtp_block_count: 1,
            context_length: 1_048_576,
            embedding_length: 2048,
            vocab_size: 248_320,
            blocks: (0..40)
                .map(|i| {
                    if i % 4 == 3 {
                        BlockMemory::Attention { kv_heads: 2 }
                    } else {
                        BlockMemory::Recurrent
                    }
                })
                .collect(),
            key_length: 256,
            value_length: 256,
            mla_cache_length: 0,
            indexer_key_length: 128,
            recurrent_state_elements: 548_864,
            expert_count: 256,
            expert_used_count: 8,
        }
    }

    fn qwen4_measured_weights() -> WeightBreakdown {
        let block_dense_bytes: Vec<u64> = (0..40)
            .map(|i| match i {
                1 => 92_525_312, // also holds the Engram projection
                i if i % 4 == 3 => 46_087_168,
                _ => 50_418_432,
            })
            .collect();
        let block_expert_bytes = vec![660_602_880; 40];
        let (token_embd, ple, output, mtp) =
            (540_344_320, 21_760_487_424, 544_833_536, 915_168_256);
        WeightBreakdown {
            total_bytes: token_embd
                + ple
                + output
                + mtp
                + block_dense_bytes.iter().sum::<u64>()
                + block_expert_bytes.iter().sum::<u64>(),
            token_embd_bytes: token_embd,
            per_layer_token_embd_bytes: ple,
            output_bytes: output,
            block_dense_bytes,
            block_expert_bytes,
            mtp_bytes: mtp,
            block_params: 34_016_285_824,
        }
    }

    /// Another quant of Qwen4: the measured file with block, output and MTP
    /// tensors scaled to `bpw`. The embedding tables stay at Q8_0, as in the
    /// measured file. Real files differ a little; these are test inputs, not
    /// predictions.
    fn qwen4_scaled(bpw: f64) -> WeightBreakdown {
        let m = qwen4_measured_weights();
        let ratio = bpw / m.block_bits_per_weight();
        let scale = |bytes: u64| (bytes as f64 * ratio) as u64;
        let mut w = WeightBreakdown {
            output_bytes: scale(m.output_bytes),
            mtp_bytes: scale(m.mtp_bytes),
            block_dense_bytes: m.block_dense_bytes.iter().map(|&b| scale(b)).collect(),
            block_expert_bytes: m.block_expert_bytes.iter().map(|&b| scale(b)).collect(),
            ..m
        };
        w.total_bytes = w.token_embd_bytes
            + w.per_layer_token_embd_bytes
            + w.output_bytes
            + w.mtp_bytes
            + w.block_bytes();
        w
    }

    /// Quants of unsloth/Qwen4-35B-A3B-GGUF with the bits per weight their
    /// headers report for the repeating blocks (`llama-tuner inspect --hf …
    /// --quant …`, commit 85a51187). Unsloth's dynamic quants run 0.5–0.8
    /// bits heavier than their names suggest, which is why tiers go by bits.
    const QWEN4_QUANTS: &[(&str, f64)] = &[
        ("Q8_0", 8.52),
        ("UD-Q6_K_XL", 6.688), // the measured file
        ("UD-Q6_K", 6.42),
        ("UD-Q5_K_XL", 6.15),
        ("UD-Q4_K_XL", 5.50),
        ("UD-Q4_K_M", 5.21),
        ("UD-IQ4_XS", 4.50),
        ("UD-Q3_K_XL", 4.27),
        ("UD-Q2_K_XL", 3.52),
        ("UD-IQ2_M", 3.28),
    ];

    fn qwen4_with(quants: &[(&str, f64)]) -> ModelCandidate {
        let variants = quants
            .iter()
            .map(|&(label, bpw)| QuantVariant {
                label: label.into(),
                weights: if label == "UD-Q6_K_XL" {
                    qwen4_measured_weights()
                } else {
                    qwen4_scaled(bpw)
                },
            })
            .collect();
        ModelCandidate {
            name: "Qwen4-35B-A3B".into(),
            metadata: qwen4_metadata(),
            variants,
        }
    }

    fn qwen4() -> ModelCandidate {
        qwen4_with(QWEN4_QUANTS)
    }

    /// A dense transformer with Llama-3 proportions.
    struct DenseShape {
        name: &'static str,
        blocks: u32,
        block_params: u64,
        /// Parameters in each of `token_embd` and `output`.
        embd_params: u64,
        kv_heads: u32,
        head_dim: u32,
        context: u32,
        vocab: u32,
    }

    const LLAMA_70B: DenseShape = DenseShape {
        name: "Llama-3.3-70B",
        blocks: 80,
        block_params: 856_000_000,
        embd_params: 128_256 * 8192,
        kv_heads: 8,
        head_dim: 128,
        context: 131_072,
        vocab: 128_256,
    };

    const LLAMA_8B: DenseShape = DenseShape {
        name: "Llama-3.1-8B",
        blocks: 32,
        block_params: 218_112_000,
        embd_params: 128_256 * 4096,
        kv_heads: 8,
        head_dim: 128,
        context: 131_072,
        vocab: 128_256,
    };

    const DENSE_QUANTS: &[(&str, f64)] = &[("Q8_0", 8.5), ("Q6_K", 6.5625), ("Q4_K_M", 4.85)];

    fn dense(shape: &DenseShape, quants: &[(&str, f64)]) -> ModelCandidate {
        let n = shape.blocks as usize;
        let bytes = |params: u64, bpw: f64| (params as f64 * bpw / 8.0) as u64;
        let variants = quants
            .iter()
            .map(|&(label, bpw)| {
                let block = bytes(shape.block_params, bpw);
                let token_embd = bytes(shape.embd_params, bpw);
                // The output head is usually kept at Q6_K or better.
                let output = bytes(shape.embd_params, bpw.max(6.5625));
                QuantVariant {
                    label: label.into(),
                    weights: WeightBreakdown {
                        total_bytes: token_embd + output + block * n as u64,
                        token_embd_bytes: token_embd,
                        per_layer_token_embd_bytes: 0,
                        output_bytes: output,
                        block_dense_bytes: vec![block; n],
                        block_expert_bytes: vec![0; n],
                        mtp_bytes: 0,
                        block_params: shape.block_params * n as u64,
                    },
                }
            })
            .collect();
        ModelCandidate {
            name: shape.name.into(),
            metadata: ModelMetadata {
                architecture: "llama".into(),
                block_count: shape.blocks,
                mtp_block_count: 0,
                context_length: shape.context,
                embedding_length: 0,
                vocab_size: shape.vocab,
                blocks: vec![
                    BlockMemory::Attention {
                        kv_heads: shape.kv_heads
                    };
                    n
                ],
                key_length: shape.head_dim,
                value_length: shape.head_dim,
                mla_cache_length: 0,
                indexer_key_length: 0,
                recurrent_state_elements: 0,
                expert_count: 0,
                expert_used_count: 0,
            },
            variants,
        }
    }

    fn with(priority: QualityPriority, context_tokens: u32, base: Preferences) -> Preferences {
        Preferences {
            priority,
            context_tokens,
            ..base
        }
    }

    fn solve_default(
        hw: &HardwareProfile,
        model: &ModelCandidate,
        prefs: &Preferences,
    ) -> LaunchPlan {
        solve(hw, model, prefs, &BaseFlags::default()).unwrap()
    }

    /// Every plan must respect every budget it was given.
    fn assert_within_budget(plan: &LaunchPlan) {
        for d in &plan.memory.devices {
            assert!(
                d.planned_bytes <= d.usable_bytes,
                "{} overfilled: {d:?}",
                d.name
            );
        }
        assert!(plan.memory.host_bytes <= plan.memory.host_usable_bytes);
        let layers: u32 = plan.memory.devices.iter().map(|d| d.layers).sum();
        if plan.gpu_layers > 0 {
            assert_eq!(layers, plan.gpu_layers, "every GPU layer is on some GPU");
        }
    }

    // ---- building blocks ---------------------------------------------------

    #[test]
    fn qwen4_cache_counts_attention_and_recurrent_blocks() {
        let cache = block_cache_bytes(&qwen4_metadata(), 262_144, KvCacheType::F16);
        // Attention block: (2 heads × (256 + 256) + 128 indexer dims) × 2 bytes
        // = 2304 bytes per token.
        assert_eq!(cache[3], 2304 * 262_144);
        // Gated DeltaNet block: 548,864 f32 values per slot, 4 slots.
        assert_eq!(cache[0], 548_864 * 4 * 4);
        let total: u64 = cache.iter().sum();
        assert_eq!(total, 10 * 2304 * 262_144 + 30 * 548_864 * 16);
    }

    #[test]
    fn sliding_window_and_mla_caches() {
        let mut meta = dense(&LLAMA_8B, DENSE_QUANTS).metadata;
        meta.blocks[0] = BlockMemory::SlidingWindow {
            kv_heads: 8,
            window: 1024,
        };
        let cache = block_cache_bytes(&meta, 131_072, KvCacheType::F16);
        // 1024 × 4 slots + 512 = 4608 cells instead of 131,072.
        assert_eq!(cache[0], 8 * 256 * 4608 * 2);
        assert_eq!(cache[1], 8 * 256 * 131_072 * 2);

        meta.mla_cache_length = 576; // DeepSeek: kv_lora_rank 512 + 64 rope dims
        let cache = block_cache_bytes(&meta, 32_768, KvCacheType::Q8_0);
        assert_eq!(cache[1], 576 * 32_768 / 32 * 34);
    }

    #[test]
    fn ram_reserve_has_an_os_floor_and_a_cap() {
        let reserve = |h: Headroom, ram_gib: u64| h.ram_reserve_bytes(ram_gib * GIB) / GIB;
        assert_eq!(reserve(Headroom::Balanced, 192), 24);
        assert_eq!(reserve(Headroom::Light, 192), 32);
        assert_eq!(reserve(Headroom::Balanced, 96), 24);
        assert_eq!(reserve(Headroom::Balanced, 32), 8, "capped at 1/4");
        assert_eq!(reserve(Headroom::Light, 32), 16, "capped at 1/2");
        assert_eq!(reserve(Headroom::Aggressive, 32), 4);
        assert_eq!(
            reserve(Headroom::Aggressive, 16),
            4,
            "OS floor beats the 1/8 cap"
        );
    }

    #[test]
    fn tiers_follow_bits_per_weight() {
        use QualityPriority::*;
        let tier = QualityPriority::for_bits_per_weight;
        assert_eq!(tier(8.5), MaxQuality); // Q8_0
        assert_eq!(tier(6.56), MaxQuality); // Q6_K
        assert_eq!(tier(5.7), MaxQuality); // Q5_K_M
        assert_eq!(tier(4.85), Balanced); // Q4_K_M
        assert_eq!(tier(4.25), Balanced); // IQ4_XS
        assert_eq!(tier(3.7), MaxSpeed); // IQ3_M
        assert_eq!(tier(3.06), MaxSpeed); // IQ3_XXS
    }

    #[test]
    fn numeric_range_regex_groups_by_tens() {
        assert_eq!(numeric_range_regex(30, 39), "3[0-9]");
        assert_eq!(numeric_range_regex(27, 39), "2[7-9]|3[0-9]");
        assert_eq!(numeric_range_regex(5, 12), "[5-9]|1[0-2]");
        assert_eq!(numeric_range_regex(7, 7), "7");
        assert_eq!(numeric_range_regex(95, 105), "9[5-9]|10[0-5]");
    }

    #[test]
    fn fill_keeps_each_device_contiguous() {
        let items = [5, 5, 5, 5, 3];
        assert_eq!(
            fill(&items, &[20, 14], false),
            Some((vec![4, 1], vec![20, 3]))
        );
        assert_eq!(
            fill(&items, &[20, 14], true),
            Some((vec![2, 3], vec![10, 13]))
        );
        assert_eq!(
            fill(&items, &[12, 10], false),
            None,
            "a 15-byte tail is left over"
        );
    }

    // ---- Profile A: macOS M2 Max ------------------------------------------

    #[test]
    fn profile_a_unified_memory_is_counted_once() {
        let budget = memory_budget(&profile_a(), Backend::Metal, &Preferences::default());
        assert!(budget.unified_memory);
        assert_eq!(budget.ram_usable_bytes, 72 * GIB); // 96 − 24 GiB headroom
        let gpu = &budget.devices[0];
        assert_eq!(
            gpu.usable_bytes,
            71 * GIB,
            "working set minus the 1 GiB margin"
        );
        assert!(!gpu.drives_display, "no display reserve on unified memory");
        assert_eq!(gpu.fit_target_bytes(), GIB);
    }

    #[test]
    fn profile_a_qwen4_q8_fits_on_metal_with_ple_left_on_disk() {
        let prefs = with(QualityPriority::MaxQuality, 262_144, Preferences::default());
        let plan = solve_default(&profile_a(), &qwen4(), &prefs);

        assert_eq!(plan.quant, "Q8_0");
        assert_eq!(plan.backend, Backend::Metal);
        assert_eq!(plan.gpu_layers, 42, "40 blocks + MTP block + output layer");
        assert!(
            plan.tensor_overrides.is_empty(),
            "34 GiB of blocks fit in 71 GiB"
        );
        assert_eq!(plan.tensor_split, None);
        assert_eq!(plan.threads, 8, "performance cores only");
        assert!(!plan.mmap_lazy_load);
        assert!(
            plan.memory.ple_on_disk,
            "the 20 GiB Engram table is over 4 GiB"
        );
        assert!(
            plan.memory.host_bytes < GIB,
            "only token_embd is resident in RAM"
        );
        assert_eq!(plan.memory.cache_on_gpu_bytes, plan.memory.cache_bytes);
        assert_within_budget(&plan);
    }

    #[test]
    fn profile_a_dense_70b_max_quality_picks_q6_k() {
        let prefs = with(QualityPriority::MaxQuality, 32_768, Preferences::default());
        let plan = solve_default(&profile_a(), &dense(&LLAMA_70B, DENSE_QUANTS), &prefs);

        // Q8_0 needs 68 GiB of blocks plus 10 GiB of KV cache: over the 72 GiB pool.
        assert_eq!(plan.quant, "Q6_K");
        assert_eq!(plan.gpu_layers, 81);
        assert!(plan.tensor_overrides.is_empty());
        assert!(!plan.memory.ple_on_disk);
        assert_within_budget(&plan);
    }

    #[test]
    fn context_is_clamped_to_the_trained_maximum() {
        let prefs = with(QualityPriority::Balanced, 524_288, Preferences::default());
        let plan = solve_default(&profile_a(), &dense(&LLAMA_8B, DENSE_QUANTS), &prefs);
        assert_eq!(plan.context_tokens, 131_072);
        assert!(plan.notes.iter().any(|n| n.contains("trained maximum")));
    }

    // ---- Profile B: Windows x64 dual GPU ----------------------------------

    #[test]
    fn profile_b_display_reserve_follows_measured_desktop_use() {
        let hw = profile_b();
        let mib = |prefs: &Preferences| {
            let budget = memory_budget(&hw, Backend::Cuda, prefs);
            let usable = budget
                .devices
                .iter()
                .map(|d| d.usable_bytes / MIB)
                .collect::<Vec<_>>();
            let fit = budget
                .devices
                .iter()
                .map(|d| d.fit_target_bytes() / MIB)
                .collect::<Vec<_>>();
            (usable, fit)
        };
        let headroom = |headroom| Preferences {
            headroom,
            ..Preferences::default()
        };

        // Compute GPU: 0.5 GiB in use + 1 GiB margin. Display GPU: the 8 GiB
        // override beats 2.5 GiB in use + 2 GiB growth.
        assert_eq!(mib(&prefs_b()), (vec![23_040, 8192], vec![1024, 5632]));
        // Balanced: 2.5 + 2 = 4.5 GiB beats the 4 GiB allowance.
        assert_eq!(mib(&headroom(Headroom::Balanced)).0, vec![23_040, 11_776]);
        // Aggressive: 2.5 + 1 = 3.5 GiB.
        assert_eq!(mib(&headroom(Headroom::Aggressive)).0, vec![23_040, 12_800]);
        // Light: half the display GPU.
        assert_eq!(mib(&headroom(Headroom::Light)).0, vec![23_040, 8192]);

        // No measurement: the allowance alone.
        let mut unmeasured = profile_b();
        unmeasured.gpus[1].vram_free_bytes = None;
        let budget = memory_budget(&unmeasured, Backend::Cuda, &Preferences::default());
        assert_eq!(budget.devices[1].usable_bytes, 12 * GIB);
    }

    #[test]
    fn profile_b_qwen4_q8_splits_per_device_and_offloads_top_experts() {
        let prefs = with(QualityPriority::MaxQuality, 131_072, prefs_b());
        let plan = solve_default(&profile_b(), &qwen4(), &prefs);

        assert_eq!(
            plan.quant, "Q8_0",
            "VRAM + RAM is plenty, so quality is not reduced"
        );
        assert_eq!(plan.backend, Backend::Cuda);
        assert_eq!(plan.gpu_layers, 42);
        // The 3090 Ti (22.5 GiB usable) is filled first with 23 full blocks.
        // The 5060 Ti (8 GiB) takes blocks 23-39, the MTP block and the
        // output layer; experts of blocks 27-39 move to RAM to make room.
        assert_eq!(plan.tensor_split, Some(vec![23, 19]));
        assert_eq!(
            plan.tensor_overrides,
            vec![
                PLE_TO_CPU.to_owned(),
                r"blk\.(2[7-9]|3[0-9])\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU".to_owned()
            ]
        );
        assert_eq!(
            plan.memory.cache_on_gpu_bytes, plan.memory.cache_bytes,
            "caches stay in VRAM"
        );
        assert_eq!(plan.fit_target_mib, vec![1024, 5632]);
        assert_eq!(plan.threads, 16);
        assert_within_budget(&plan);
    }

    #[test]
    fn profile_b_balanced_keeps_every_block_on_the_fast_gpu() {
        let prefs = with(QualityPriority::Balanced, 32_768, prefs_b());
        let plan = solve_default(&profile_b(), &qwen4(), &prefs);

        // UD-Q4_K_M has the most bits per weight in the Balanced tier. All 40
        // blocks and their cache fit the 3090 Ti; only the output layer and
        // the MTP block (2 llama.cpp layers) go to the 5060 Ti, and no
        // experts leave VRAM.
        assert_eq!(plan.quant, "UD-Q4_K_M");
        assert_eq!(plan.gpu_layers, 42);
        assert_eq!(plan.tensor_split, Some(vec![40, 2]));
        assert_eq!(
            plan.tensor_overrides,
            vec![PLE_TO_CPU.to_owned()],
            "the 41 GiB file is bigger than VRAM, so the Engram rule is emitted"
        );
        assert_within_budget(&plan);
    }

    #[test]
    fn profile_b_dense_70b_offloads_whole_bottom_blocks() {
        let prefs = with(QualityPriority::Balanced, 32_768, prefs_b());
        let plan = solve_default(&profile_b(), &dense(&LLAMA_70B, DENSE_QUANTS), &prefs);

        // Each block is 0.48 GiB of weights + 0.125 GiB of KV cache. The 3090 Ti
        // holds 36, the 5060 Ti 10 plus the output layer; 34 stay on the CPU.
        assert_eq!(plan.quant, "Q4_K_M");
        assert_eq!(plan.gpu_layers, 47);
        assert_eq!(plan.tensor_split, Some(vec![36, 11]));
        assert!(
            plan.tensor_overrides.is_empty(),
            "no Engram table or experts to move"
        );
        assert!(plan.memory.cache_on_gpu_bytes < plan.memory.cache_bytes);
        assert!(plan.notes.iter().any(|n| n.contains("Blocks 0-33 of 80")));
        assert_within_budget(&plan);
    }

    #[test]
    fn profile_b_mtp_draft_cache_goes_to_the_second_gpu() {
        let prefs = Preferences {
            mtp: true,
            ..with(QualityPriority::Balanced, 32_768, prefs_b())
        };
        let plan = solve_default(&profile_b(), &qwen4(), &prefs);
        let without = solve_default(
            &profile_b(),
            &qwen4(),
            &with(QualityPriority::Balanced, 32_768, prefs_b()),
        );

        // The draft context's cache and logits land with the MTP block on
        // the 5060 Ti; the placement itself is unchanged and no experts
        // need to leave VRAM.
        assert!(plan.mtp);
        assert_eq!(plan.quant, "UD-Q4_K_M");
        assert_eq!(plan.tensor_split, Some(vec![40, 2]));
        assert_eq!(plan.tensor_overrides, vec![PLE_TO_CPU.to_owned()]);
        assert!(
            plan.memory.devices[1].planned_bytes > without.memory.devices[1].planned_bytes,
            "MTP adds its draft cache to the second GPU"
        );
        assert_within_budget(&plan);
    }

    // ---- Profile C: Windows ARM64 laptop -----------------------------------

    #[test]
    fn profile_c_runs_on_cpu_with_mmap_when_ram_is_tight() {
        // 32 GiB RAM, Balanced headroom capped at 8 GiB → 24 GiB usable.
        let prefs = with(QualityPriority::Balanced, 32_768, Preferences::default());
        let plan = solve_default(&profile_c(), &qwen4(), &prefs);

        assert_eq!(plan.quant, "UD-Q4_K_M"); // about 23 GiB resident
        assert_eq!(plan.backend, Backend::Cpu);
        assert_eq!(plan.gpu_layers, 0);
        assert_eq!(plan.tensor_split, None);
        assert!(plan.tensor_overrides.is_empty(), "no GPU, so no -ot rules");
        assert_eq!(plan.threads, 10, "physical cores − 2");
        assert!(
            plan.mmap_lazy_load,
            "40 GiB of weights incl. Engram > 70% of 32 GiB"
        );
        assert!(plan.memory.ple_on_disk);
        assert_within_budget(&plan);
    }

    #[test]
    fn profile_c_small_model_needs_no_mmap() {
        let prefs = with(QualityPriority::Balanced, 32_768, Preferences::default());
        let plan = solve_default(&profile_c(), &dense(&LLAMA_8B, DENSE_QUANTS), &prefs);
        assert_eq!(plan.quant, "Q4_K_M");
        assert!(!plan.mmap_lazy_load, "4.6 GiB of weights < 22.4 GiB");
    }

    #[test]
    fn profile_c_never_offloads_even_if_a_gpu_backend_is_forced() {
        let mut hw = profile_c();
        hw.backend = Backend::Vulkan;
        hw.gpus[0].vram_total_bytes = 16 * GIB;
        hw.gpus[0].vendor = GpuVendor::Amd; // something Vulkan could drive
        let base = BaseFlags {
            threads: Some(12),
            ..BaseFlags::default()
        };

        let plan = solve(&hw, &qwen4(), &Preferences::default(), &base).unwrap();

        assert_eq!(plan.backend, Backend::Cpu);
        assert_eq!(plan.gpu_layers, 0);
        assert_eq!(
            plan.threads, 10,
            "the ARM64 thread rule overrides the benchmark"
        );
    }

    #[test]
    fn profile_c_max_quality_falls_back_to_a_lighter_tier() {
        let prefs = with(QualityPriority::MaxQuality, 32_768, Preferences::default());
        let plan = solve_default(&profile_c(), &qwen4(), &prefs);
        // Every Max Quality quant needs more than the 24 GiB budget.
        assert_eq!(plan.quant, "UD-Q4_K_M");
        assert_eq!(plan.tier, QualityPriority::Balanced);
        assert!(
            plan.notes
                .iter()
                .any(|n| n.contains("from the Balanced tier"))
        );
    }

    #[test]
    fn profile_c_reports_when_nothing_fits() {
        let err = solve(
            &profile_c(),
            &dense(&LLAMA_70B, DENSE_QUANTS),
            &Preferences::default(),
            &BaseFlags::default(),
        )
        .unwrap_err();
        match err {
            SolverError::DoesNotFit {
                quant,
                needed_bytes,
                available_bytes,
            } => {
                assert_eq!(quant, "Q4_K_M");
                assert!(
                    needed_bytes > 48 * GIB,
                    "39 GiB of weights + 10 GiB of KV cache"
                );
                assert_eq!(available_bytes, 24 * GIB);
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    // ---- tier rules and validation -----------------------------------------

    #[test]
    fn max_speed_prefers_a_quant_that_fits_entirely_in_vram() {
        let mut gpu = GpuInfo::new("NVIDIA GeForce RTX 5060 Ti", GpuVendor::Nvidia, 16 * GIB);
        gpu.vram_free_bytes = Some(16 * GIB);
        let hw = profile(
            Os::Windows,
            Arch::X86_64,
            cpu("Ryzen", 8, 8, 16),
            64,
            vec![gpu],
        );
        let model = qwen4_with(&[("UD-Q2_K_XL", 3.52), ("UD-IQ2_XXS", 2.53)]);
        let prefs = with(QualityPriority::MaxSpeed, 32_768, Preferences::default());

        let plan = solve_default(&hw, &model, &prefs);

        // UD-Q2_K_XL (about 15.6 GiB on the GPU) would need some experts in
        // RAM; UD-IQ2_XXS (about 11.5 GiB) fits in the 14.5 GiB left after the
        // margin and scratch.
        assert_eq!(plan.quant, "UD-IQ2_XXS");
        assert_eq!(plan.tensor_overrides, vec![PLE_TO_CPU.to_owned()]);
        assert_within_budget(&plan);
    }

    #[test]
    fn heavier_tiers_are_never_chosen() {
        let prefs = with(QualityPriority::MaxSpeed, 32_768, Preferences::default());
        let err = solve(
            &profile_a(),
            &dense(&LLAMA_70B, DENSE_QUANTS),
            &prefs,
            &BaseFlags::default(),
        )
        .unwrap_err();
        assert!(matches!(err, SolverError::NoMatchingQuant { .. }), "{err}");
    }

    #[test]
    fn mismatched_metadata_is_rejected() {
        let mut model = dense(&LLAMA_70B, DENSE_QUANTS);
        model.metadata.blocks.pop();
        let err = solve(
            &profile_a(),
            &model,
            &Preferences::default(),
            &BaseFlags::default(),
        )
        .unwrap_err();
        assert!(matches!(err, SolverError::InvalidModel(_)), "{err}");
    }

    /// Checks the Qwen4 fixture against the real file when
    /// `LLAMA_TUNER_TEST_QWEN4` points at any shard of unsloth's
    /// `Qwen4-35B-A3B-UD-Q6_K_XL` GGUF.
    #[test]
    #[ignore = "needs the Qwen4 UD-Q6_K_XL GGUF; set LLAMA_TUNER_TEST_QWEN4"]
    fn qwen4_fixture_matches_the_real_file() {
        use crate::gguf::reader;
        let path = std::env::var("LLAMA_TUNER_TEST_QWEN4").expect("set LLAMA_TUNER_TEST_QWEN4");
        let model = reader::read_model(std::path::Path::new(&path)).unwrap();
        let meta = ModelMetadata::from_gguf(&model.header).unwrap();
        let weights = WeightBreakdown::from_tensors(&meta, &model.tensors).unwrap();
        assert_eq!(meta, qwen4_metadata());
        assert_eq!(weights, qwen4_measured_weights());
    }
}
