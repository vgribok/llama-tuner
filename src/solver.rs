//! Memory solver: picks a quantization and the `llama-server` flags that
//! place it in memory.
//!
//! The solver is pure (no I/O), so every rule is covered by unit tests. It
//! takes the hardware, the model, the user's preferences and the flags the
//! benchmark sweep chose, then works through four steps:
//!
//! 1. **Budget.** Each GPU can use its total VRAM minus a desktop reserve if
//!    it drives a monitor. System RAM is total minus the headroom preset. On
//!    Apple Silicon, CPU and GPU share one pool, so it is never counted twice.
//! 2. **Candidates.** Quantizations in the user's quality tier, then in
//!    lighter tiers, largest file first. Within a tier, bigger means more
//!    bits per weight, which means higher quality.
//! 3. **Placement.** For each candidate, stop as soon as the GPU share fits:
//!    everything on GPU → `per_layer_token_embd` to CPU → MoE experts of the
//!    top blocks to CPU → whole blocks to CPU (`-ngl`). The first candidate
//!    whose CPU share also fits in RAM wins.
//! 4. **Flags.** Tensor split, thread count, and mmap/lazy loading.

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::gguf::{ModelMetadata, WeightBreakdown};
use crate::hardware::{Arch, Backend, GIB, HardwareProfile, Os, fmt_gib};

/// Per-GPU allowance for the driver context and llama.cpp's compute buffers,
/// which are neither weights nor KV cache. It is a conservative estimate; the
/// 128-token validation run is the real check.
pub const GPU_OVERHEAD_BYTES: u64 = GIB;

/// The `-ot` rule that keeps per-layer token embeddings in system RAM.
pub const PLE_TO_CPU: &str = "per_layer_token_embd=CPU";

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
    /// "Balanced" would leave a 32 GiB laptop just 8 GiB for the model.
    pub fn ram_reserve_bytes(self, total_ram: u64) -> u64 {
        let (preset, cap) = match self {
            Self::Aggressive => (8 * GIB, total_ram / 8),
            Self::Balanced => (24 * GIB, total_ram / 4),
            Self::Light => (32 * GIB, total_ram / 2),
        };
        preset.min(cap)
    }

    /// VRAM kept free on a GPU that drives monitors, for the desktop
    /// compositor and GPU-accelerated apps. Balanced uses 4 GiB, the top of
    /// the 2–4 GB range in the requirements, because a 4K HDR desktop alone
    /// can take 2–3 GiB.
    pub fn display_vram_reserve_bytes(self, gpu_total: u64) -> u64 {
        let reserve = match self {
            Self::Aggressive => GIB,
            Self::Balanced => 4 * GIB,
            Self::Light => gpu_total / 2,
        };
        reserve.min(gpu_total)
    }
}

/// Quality-versus-footprint preference (Requirements §4.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum QualityPriority {
    MaxQuality,
    #[default]
    Balanced,
    MaxSpeed,
}

impl QualityPriority {
    /// Quant labels in this tier. The first three come from the requirements.
    /// The rest are near neighbours, so a repo missing those exact names
    /// still yields candidates.
    pub fn quant_labels(self) -> &'static [&'static str] {
        match self {
            Self::MaxQuality => &[
                "Q8_0",
                "UD-Q6_K_XL",
                "Q6_K",
                "UD-Q8_K_XL",
                "Q5_K_M",
                "UD-Q5_K_XL",
            ],
            Self::Balanced => &[
                "UD-Q4_K_XL",
                "Q4_K_M",
                "UD-IQ4_XS",
                "IQ4_XS",
                "IQ4_NL",
                "Q4_K_S",
            ],
            Self::MaxSpeed => &["UD-IQ3_XXS", "IQ3_M", "IQ3_XXS", "UD-Q3_K_XL", "Q3_K_M"],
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

    /// Bytes needed to store `elements` K or V values. The quantized types
    /// pack each block of 32 values into 34 (q8_0) or 18 (q4_0) bytes.
    pub fn bytes_for(self, elements: u64) -> u64 {
        match self {
            Self::F16 => elements * 2,
            Self::Q8_0 => elements / 32 * 34,
            Self::Q4_0 => elements / 32 * 18,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Preferences {
    pub headroom: Headroom,
    pub priority: QualityPriority,
    /// Requested context window in tokens (32K … 512K).
    pub context_tokens: u32,
    /// Replaces the headroom preset's display reserve on display-attached GPUs.
    pub display_vram_reserve_override: Option<u64>,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            headroom: Headroom::default(),
            priority: QualityPriority::default(),
            context_tokens: 32_768,
            display_vram_reserve_override: None,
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

/// Memory figures behind a [`LaunchPlan`], for display and sanity checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MemoryEstimate {
    pub weights_gpu_bytes: u64,
    pub weights_cpu_bytes: u64,
    pub kv_cache_bytes: u64,
    pub kv_cache_gpu_bytes: u64,
    /// VRAM the placement was allowed to use, after reserves and overhead.
    pub gpu_budget_bytes: u64,
    pub ram_budget_bytes: u64,
}

/// The solver's answer: which quant to download and how to place it.
/// `emitter.rs` turns this into `llama-server` arguments.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LaunchPlan {
    pub quant: String,
    pub backend: Backend,
    /// Context window after clamping to the model's trained maximum (`-c`).
    pub context_tokens: u32,
    /// `-ngl`. `block_count + 1` means every block plus the output layer.
    pub gpu_layers: u32,
    /// `--tensor-split` proportions, one per backend GPU in device order.
    /// `None` with fewer than two GPUs.
    pub tensor_split: Option<Vec<f64>>,
    /// `-ot` rules, in the order they were applied.
    pub tensor_overrides: Vec<String>,
    pub threads: u32,
    pub flash_attn: bool,
    pub kv_cache_type: KvCacheType,
    /// Load with mmap and lazy paging, because the CPU-resident weights
    /// exceed 70% of physical RAM.
    pub mmap_lazy_load: bool,
    pub memory: MemoryEstimate,
    /// Plain-language explanations of non-obvious choices, for the user.
    pub notes: Vec<String>,
}

#[derive(Debug, Error)]
pub enum SolverError {
    #[error("invalid model metadata: {0}")]
    InvalidModel(String),

    #[error(
        "none of the available quantizations ({available}) belong to the {priority:?} tier or a lighter one"
    )]
    NoMatchingQuant {
        priority: QualityPriority,
        available: String,
    },

    #[error(
        "no quantization fits: the smallest candidate, {quant}, needs about {} for weights and KV cache, but only {} is usable",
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
pub struct GpuBudget {
    /// Position in `HardwareProfile::gpus`.
    pub gpu_index: usize,
    pub name: String,
    /// Desktop reserve subtracted from this GPU (0 if it drives no monitor).
    pub display_reserve_bytes: u64,
    /// What llama.cpp may use: total minus the display reserve. For unified
    /// memory, also capped by the shared RAM budget.
    pub usable_bytes: u64,
    pub bandwidth_gbps: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MemoryBudget {
    /// GPUs the backend can drive, in device order. `--tensor-split` has one
    /// entry per element.
    pub gpus: Vec<GpuBudget>,
    /// RAM left after the headroom reserve. With unified memory this is the
    /// whole shared pool, GPU share included.
    pub ram_usable_bytes: u64,
    pub unified_memory: bool,
}

pub fn memory_budget(hw: &HardwareProfile, backend: Backend, prefs: &Preferences) -> MemoryBudget {
    let total_ram = hw.memory.total_bytes;
    let ram_usable_bytes = total_ram - prefs.headroom.ram_reserve_bytes(total_ram);

    let gpus: Vec<GpuBudget> = hw
        .gpus
        .iter()
        .enumerate()
        .filter(|(_, gpu)| backend.can_use(gpu))
        .map(|(gpu_index, gpu)| {
            // Unified memory: the RAM headroom already covers the desktop.
            let display_reserve_bytes = if gpu.drives_display && !gpu.unified_memory {
                prefs
                    .display_vram_reserve_override
                    .unwrap_or_else(|| {
                        prefs
                            .headroom
                            .display_vram_reserve_bytes(gpu.vram_total_bytes)
                    })
                    .min(gpu.vram_total_bytes)
            } else {
                0
            };
            let mut usable_bytes = gpu.vram_total_bytes - display_reserve_bytes;
            if gpu.unified_memory {
                usable_bytes = usable_bytes.min(ram_usable_bytes);
            }
            GpuBudget {
                gpu_index,
                name: gpu.name.clone(),
                display_reserve_bytes,
                usable_bytes,
                bandwidth_gbps: gpu.bandwidth_gbps,
            }
        })
        .collect();

    MemoryBudget {
        unified_memory: gpus.iter().any(|g| hw.gpus[g.gpu_index].unified_memory),
        gpus,
        ram_usable_bytes,
    }
}

impl MemoryBudget {
    /// Whether the CPU-resident share of `placement` fits in RAM. The GPU
    /// share always fits, because [`place`] only stops once it does.
    fn fits(&self, placement: &Placement) -> bool {
        if self.unified_memory {
            // One shared pool: the GPU share, its overhead and the CPU share
            // all come out of the same RAM.
            let overhead = if placement.gpu_bytes() > 0 {
                GPU_OVERHEAD_BYTES
            } else {
                0
            };
            placement.gpu_bytes() + overhead + placement.cpu_bytes() <= self.ram_usable_bytes
        } else {
            placement.cpu_bytes() <= self.ram_usable_bytes
        }
    }

    /// Total memory a model could occupy, for error messages.
    fn total_usable(&self) -> u64 {
        if self.unified_memory {
            self.ram_usable_bytes
        } else {
            self.ram_usable_bytes + self.gpus.iter().map(|g| g.usable_bytes).sum::<u64>()
        }
    }
}

// ---------------------------------------------------------------------------
// KV cache
// ---------------------------------------------------------------------------

/// KV cache bytes for each block at `context_tokens`.
///
/// Per block: `kv_heads × (key_length + value_length) × context` elements.
/// Recurrent blocks of hybrid models have 0 KV heads, so they cost nothing.
pub fn kv_cache_bytes_per_layer(
    meta: &ModelMetadata,
    context_tokens: u32,
    kv_type: KvCacheType,
) -> Vec<u64> {
    let dims_per_head = u64::from(meta.key_length + meta.value_length);
    meta.kv_heads_per_layer
        .iter()
        .map(|&heads| {
            kv_type.bytes_for(u64::from(heads) * dims_per_head * u64::from(context_tokens))
        })
        .collect()
}

pub fn kv_cache_bytes(meta: &ModelMetadata, context_tokens: u32, kv_type: KvCacheType) -> u64 {
    kv_cache_bytes_per_layer(meta, context_tokens, kv_type)
        .iter()
        .sum()
}

// ---------------------------------------------------------------------------
// Step 3: placement
// ---------------------------------------------------------------------------

/// Where one quantized model's bytes end up, before the RAM check.
#[derive(Debug, Clone)]
struct Placement {
    gpu_layers: u32,
    overrides: Vec<String>,
    weights_gpu: u64,
    weights_cpu: u64,
    kv_gpu: u64,
    kv_cpu: u64,
    /// First block whose MoE experts moved to RAM; every block above it moved too.
    experts_on_cpu_from: Option<u32>,
}

impl Placement {
    fn gpu_bytes(&self) -> u64 {
        self.weights_gpu + self.kv_gpu
    }

    fn cpu_bytes(&self) -> u64 {
        self.weights_cpu + self.kv_cpu
    }

    /// True if every block and every expert stayed on the GPU. Moving PLE
    /// tables off is allowed because it costs almost no speed.
    fn keeps_everything_on_gpu(&self, block_count: u32) -> bool {
        self.gpu_layers > block_count && self.experts_on_cpu_from.is_none()
    }

    fn move_to_cpu(&mut self, weights: u64, kv: u64) {
        let weights = weights.min(self.weights_gpu);
        let kv = kv.min(self.kv_gpu);
        self.weights_gpu -= weights;
        self.weights_cpu += weights;
        self.kv_gpu -= kv;
        self.kv_cpu += kv;
    }
}

/// Fits one quant into `gpu_budget` bytes of VRAM, moving the cheapest
/// tensors to system RAM first.
fn place(
    meta: &ModelMetadata,
    weights: &WeightBreakdown,
    kv_per_layer: &[u64],
    gpu_budget: u64,
) -> Placement {
    let blocks = meta.block_count;
    let kv_total: u64 = kv_per_layer.iter().sum();
    let mut p = Placement {
        gpu_layers: blocks + 1,
        overrides: Vec::new(),
        weights_gpu: weights.total_bytes,
        weights_cpu: 0,
        kv_gpu: kv_total,
        kv_cpu: 0,
        experts_on_cpu_from: None,
    };

    if gpu_budget == 0 {
        // CPU backend, or no GPU with room: plain `-ngl 0`, no override rules.
        p.gpu_layers = 0;
        p.move_to_cpu(weights.total_bytes, kv_total);
        return p;
    }

    // (a) Per-layer token embeddings: almost free to serve from RAM.
    let ple = weights.per_layer_token_embd_bytes;
    if p.gpu_bytes() > gpu_budget && ple > 0 {
        p.overrides.push(PLE_TO_CPU.to_owned());
        p.move_to_cpu(ple, 0);
    }

    // (b) MoE experts, from the top block down. Only a few experts run per
    // token, so the CPU handles them reasonably well. Attention weights and
    // the KV cache stay in VRAM.
    if p.gpu_bytes() > gpu_budget && weights.expert_bytes() > 0 {
        let mut first = blocks;
        while p.gpu_bytes() > gpu_budget && first > 0 {
            first -= 1;
            p.move_to_cpu(weights.expert_bytes_per_layer[first as usize], 0);
        }
        p.overrides.push(format!(
            r"blk\.({})\.ffn_.*_exps\.=CPU",
            numeric_range_regex(first, blocks - 1)
        ));
        p.experts_on_cpu_from = Some(first);
    }

    // (c) Whole blocks. `-ngl N` keeps the *last* N blocks on the GPU, so
    // blocks leave from the bottom, taking their KV cache with them.
    if p.gpu_bytes() > gpu_budget {
        let dense_per_block = weights.dense_bytes() / u64::from(blocks);
        let mut on_gpu = blocks;
        for &kv in kv_per_layer {
            if p.gpu_bytes() <= gpu_budget {
                break;
            }
            p.move_to_cpu(dense_per_block, kv);
            on_gpu -= 1;
        }
        if on_gpu == 0 {
            // Sweep up the rounding remainder of the per-block division.
            let rest = p.weights_gpu;
            p.move_to_cpu(rest, 0);
        }
        p.gpu_layers = on_gpu;
    }
    p
}

/// Chooses which GPUs to use, places the model, and returns the tensor split.
///
/// The single fastest GPU wins if it can hold every block and expert (PLE
/// offload allowed). With llama.cpp's default layer split, GPUs take turns on
/// each token, so adding a slower card would only add latency. Otherwise all
/// usable GPUs share the model in proportion to their usable VRAM.
fn place_on_gpus(
    meta: &ModelMetadata,
    weights: &WeightBreakdown,
    kv_per_layer: &[u64],
    budget: &MemoryBudget,
) -> (Placement, Option<Vec<f64>>, u64) {
    let gpus = &budget.gpus;
    // A GPU too small to hold even the overhead gets a 0 share.
    let active: Vec<usize> = (0..gpus.len())
        .filter(|&i| gpus[i].usable_bytes > GPU_OVERHEAD_BYTES)
        .collect();

    let fastest = active
        .iter()
        .copied()
        .max_by_key(|&i| (gpus[i].bandwidth_gbps.unwrap_or(0), gpus[i].usable_bytes));
    let Some(fastest) = fastest else {
        return (place(meta, weights, kv_per_layer, 0), None, 0);
    };

    let single_budget = gpus[fastest].usable_bytes - GPU_OVERHEAD_BYTES;
    let single = place(meta, weights, kv_per_layer, single_budget);
    if active.len() == 1 || single.keeps_everything_on_gpu(meta.block_count) {
        let split = (gpus.len() > 1).then(|| {
            (0..gpus.len())
                .map(|i| if i == fastest { 1.0 } else { 0.0 })
                .collect()
        });
        return (single, split, single_budget);
    }

    let pooled_budget: u64 = active
        .iter()
        .map(|&i| gpus[i].usable_bytes - GPU_OVERHEAD_BYTES)
        .sum();
    let usable_total: u64 = active.iter().map(|&i| gpus[i].usable_bytes).sum();
    let split = (0..gpus.len())
        .map(|i| {
            if active.contains(&i) {
                gpus[i].usable_bytes as f64 / usable_total as f64
            } else {
                0.0
            }
        })
        .collect();
    (
        place(meta, weights, kv_per_layer, pooled_budget),
        Some(split),
        pooled_budget,
    )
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

/// Picks the best-fitting quant of `model` and how to place it on `hw`.
pub fn solve(
    hw: &HardwareProfile,
    model: &ModelCandidate,
    prefs: &Preferences,
    base: &BaseFlags,
) -> Result<LaunchPlan, SolverError> {
    let meta = &model.metadata;
    validate_metadata(meta)?;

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
            "Requested context of {} tokens exceeds the model's trained maximum; using {}.",
            prefs.context_tokens, meta.context_length
        ));
        meta.context_length
    } else {
        prefs.context_tokens
    };

    let kv_per_layer = kv_cache_bytes_per_layer(meta, context_tokens, base.kv_cache_type);
    let kv_total: u64 = kv_per_layer.iter().sum();
    let budget = memory_budget(hw, backend, prefs);
    let candidates = candidates(model, prefs.priority)?;

    for &(variant, tier) in &candidates {
        validate_weights(meta, variant)?;
        let (placement, tensor_split, gpu_budget) =
            place_on_gpus(meta, &variant.weights, &kv_per_layer, &budget);
        if !budget.fits(&placement) {
            continue;
        }

        if tier != prefs.priority {
            notes.push(format!(
                "No {:?} quantization fits; fell back to {} from the {tier:?} tier.",
                prefs.priority, variant.label
            ));
        }
        for gpu in budget.gpus.iter().filter(|g| g.display_reserve_bytes > 0) {
            notes.push(format!(
                "Reserved {} on display GPU {} for the desktop.",
                fmt_gib(gpu.display_reserve_bytes),
                gpu.name
            ));
        }
        if placement.overrides.iter().any(|rule| rule == PLE_TO_CPU) {
            notes.push(
                "Per-layer token embeddings run from system RAM (negligible speed cost).".into(),
            );
        }
        if let Some(first) = placement.experts_on_cpu_from {
            notes.push(format!(
                "MoE experts of blocks {first}-{} run from system RAM; attention and KV cache stay in VRAM.",
                meta.block_count - 1
            ));
        }
        if backend != Backend::Cpu && placement.gpu_layers <= meta.block_count {
            notes.push(format!(
                "Only {} of {} blocks fit in VRAM; the rest run on the CPU, so generation will be slower.",
                placement.gpu_layers, meta.block_count
            ));
        }

        // "Model larger than 70% of physical RAM", measured on what actually
        // lives in RAM. On Windows ARM64 that is the whole model.
        let mmap_lazy_load =
            placement.weights_cpu.saturating_mul(10) > hw.memory.total_bytes.saturating_mul(7);
        if mmap_lazy_load {
            notes.push(
                "CPU-resident weights exceed 70% of physical RAM; loading lazily via mmap.".into(),
            );
        }

        return Ok(LaunchPlan {
            quant: variant.label.clone(),
            backend,
            context_tokens,
            gpu_layers: placement.gpu_layers,
            tensor_split,
            threads: choose_threads(hw, base, windows_arm64),
            flash_attn: base.flash_attn,
            kv_cache_type: base.kv_cache_type,
            mmap_lazy_load,
            memory: MemoryEstimate {
                weights_gpu_bytes: placement.weights_gpu,
                weights_cpu_bytes: placement.weights_cpu,
                kv_cache_bytes: kv_total,
                kv_cache_gpu_bytes: placement.kv_gpu,
                gpu_budget_bytes: gpu_budget,
                ram_budget_bytes: budget.ram_usable_bytes,
            },
            tensor_overrides: placement.overrides,
            notes,
        });
    }

    // `candidates()` never returns an empty list, so a smallest one exists.
    let smallest = candidates
        .iter()
        .map(|&(variant, _)| variant)
        .min_by_key(|v| v.weights.total_bytes)
        .expect("candidate list is never empty");
    Err(SolverError::DoesNotFit {
        quant: smallest.label.clone(),
        needed_bytes: smallest.weights.total_bytes + kv_total,
        available_bytes: budget.total_usable(),
    })
}

/// Variants in the allowed tiers, best first, each tagged with its tier.
/// The returned references borrow from `model`; the lifetime ties them together.
fn candidates(
    model: &ModelCandidate,
    priority: QualityPriority,
) -> Result<Vec<(&QuantVariant, QualityPriority)>, SolverError> {
    let mut out = Vec::new();
    for &tier in priority.fallback_chain() {
        let mut in_tier: Vec<&QuantVariant> = model
            .variants
            .iter()
            .filter(|v| {
                tier.quant_labels()
                    .iter()
                    .any(|label| label.eq_ignore_ascii_case(&v.label))
            })
            .collect();
        in_tier.sort_by_key(|v| std::cmp::Reverse(v.weights.total_bytes));
        out.extend(in_tier.into_iter().map(|v| (v, tier)));
    }
    if out.is_empty() {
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
    Ok(out)
}

fn choose_threads(hw: &HardwareProfile, base: &BaseFlags, windows_arm64: bool) -> u32 {
    if windows_arm64 {
        // Leave two cores for the OS and NVMe paging, whatever the benchmark said.
        return hw.cpu.physical_cores.saturating_sub(2).max(1);
    }
    base.threads.unwrap_or(hw.cpu.performance_cores).max(1)
}

fn validate_metadata(meta: &ModelMetadata) -> Result<(), SolverError> {
    if meta.block_count == 0 {
        return Err(SolverError::InvalidModel("block_count is 0".into()));
    }
    if meta.kv_heads_per_layer.len() != meta.block_count as usize {
        return Err(SolverError::InvalidModel(format!(
            "{} KV-head entries for {} blocks",
            meta.kv_heads_per_layer.len(),
            meta.block_count
        )));
    }
    Ok(())
}

fn validate_weights(meta: &ModelMetadata, variant: &QuantVariant) -> Result<(), SolverError> {
    let experts = variant.weights.expert_bytes_per_layer.len();
    if experts != 0 && experts != meta.block_count as usize {
        return Err(SolverError::InvalidModel(format!(
            "{}: expert sizes for {experts} blocks, model has {}",
            variant.label, meta.block_count
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests: the three canonical hardware profiles from AGENTS.md
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{HeadCountKv, kv_heads_per_layer};
    use crate::hardware::{CpuInfo, GpuInfo, GpuVendor, MIB, MemoryInfo, select_backend};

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

    /// Profile A: macOS M2 Max, 96 GB unified RAM, 38-core Metal GPU.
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

    /// Profile B: Windows x64, RTX 3090 Ti 24 GB + RTX 5060 Ti 16 GB (the
    /// display GPU, 8 GB reserved), 192 GB DDR5.
    fn profile_b() -> HardwareProfile {
        let compute = GpuInfo::new("NVIDIA GeForce RTX 3090 Ti", GpuVendor::Nvidia, 24 * GIB);
        let mut display = GpuInfo::new("NVIDIA GeForce RTX 5060 Ti", GpuVendor::Nvidia, 16 * GIB);
        display.drives_display = true;
        profile(
            Os::Windows,
            Arch::X86_64,
            cpu("AMD Ryzen 9 9950X", 16, 16, 32),
            192,
            vec![compute, display],
        )
    }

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

    fn gib(x: f64) -> u64 {
        (x * GIB as f64) as u64
    }

    /// Synthetic Qwen4-35B-A3B-style hybrid MoE with Engram embeddings:
    /// 40 blocks, 1 in 4 full attention (2 KV heads, 256-dim heads).
    /// Each quant is 12% PLE and 75% routed experts, spread evenly.
    fn hybrid_moe() -> ModelCandidate {
        let quants = [
            ("Q8_0", 39.0),
            ("UD-Q6_K_XL", 31.0),
            ("Q6_K", 30.0),
            ("UD-Q4_K_XL", 23.0),
            ("Q4_K_M", 22.5),
            ("UD-IQ4_XS", 20.0),
            ("IQ3_M", 17.0),
            ("UD-IQ3_XXS", 15.0),
        ];
        let variants = quants
            .iter()
            .map(|&(label, size)| {
                let total = gib(size);
                QuantVariant {
                    label: label.into(),
                    weights: WeightBreakdown {
                        total_bytes: total,
                        per_layer_token_embd_bytes: total * 12 / 100,
                        expert_bytes_per_layer: vec![total * 75 / 100 / 40; 40],
                    },
                }
            })
            .collect();
        ModelCandidate {
            name: "Qwen4-35B-A3B (synthetic)".into(),
            metadata: ModelMetadata {
                architecture: "qwen4moe".into(),
                block_count: 40,
                context_length: 262_144,
                kv_heads_per_layer: kv_heads_per_layer(40, &HeadCountKv::Uniform(2), Some(4)),
                key_length: 256,
                value_length: 256,
            },
            variants,
        }
    }

    /// Synthetic 70B dense transformer: 80 blocks, 8 KV heads, 128-dim heads.
    fn dense_70b() -> ModelCandidate {
        let variants = [("Q8_0", 75.0), ("Q6_K", 58.0), ("Q4_K_M", 42.5)]
            .iter()
            .map(|&(label, size)| QuantVariant {
                label: label.into(),
                weights: WeightBreakdown {
                    total_bytes: gib(size),
                    per_layer_token_embd_bytes: 0,
                    expert_bytes_per_layer: Vec::new(),
                },
            })
            .collect();
        ModelCandidate {
            name: "Dense-70B (synthetic)".into(),
            metadata: ModelMetadata {
                architecture: "llama".into(),
                block_count: 80,
                context_length: 131_072,
                kv_heads_per_layer: vec![8; 80],
                key_length: 128,
                value_length: 128,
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

    fn assert_split(plan: &LaunchPlan, expected: &[f64]) {
        let split = plan.tensor_split.as_ref().expect("expected a tensor split");
        assert_eq!(split.len(), expected.len());
        for (got, want) in split.iter().zip(expected) {
            assert!(
                (got - want).abs() < 1e-9,
                "split {split:?}, expected {expected:?}"
            );
        }
    }

    // ---- building blocks ---------------------------------------------------

    #[test]
    fn hybrid_kv_cache_counts_only_attention_blocks() {
        let meta = hybrid_moe().metadata;
        // 10 attention blocks × 2 heads × (256 + 256) dims × 262144 tokens × 2 bytes.
        assert_eq!(kv_cache_bytes(&meta, 262_144, KvCacheType::F16), 5 * GIB);

        let all_attention = ModelMetadata {
            kv_heads_per_layer: vec![2; 40],
            ..meta.clone()
        };
        assert_eq!(
            kv_cache_bytes(&all_attention, 262_144, KvCacheType::F16),
            20 * GIB
        );

        // q8_0 stores 32 values in 34 bytes instead of 64.
        assert_eq!(
            kv_cache_bytes(&meta, 262_144, KvCacheType::Q8_0),
            5 * GIB / 64 * 34
        );
    }

    #[test]
    fn ram_reserve_presets_are_capped_on_small_machines() {
        let reserve = |h: Headroom, ram_gib: u64| h.ram_reserve_bytes(ram_gib * GIB) / GIB;
        assert_eq!(reserve(Headroom::Balanced, 192), 24);
        assert_eq!(reserve(Headroom::Light, 192), 32);
        assert_eq!(reserve(Headroom::Balanced, 96), 24);
        assert_eq!(reserve(Headroom::Aggressive, 32), 4);
        assert_eq!(reserve(Headroom::Balanced, 32), 8);
        assert_eq!(reserve(Headroom::Light, 32), 16);
    }

    #[test]
    fn numeric_range_regex_groups_by_tens() {
        assert_eq!(numeric_range_regex(30, 39), "3[0-9]");
        assert_eq!(numeric_range_regex(27, 39), "2[7-9]|3[0-9]");
        assert_eq!(numeric_range_regex(5, 12), "[5-9]|1[0-2]");
        assert_eq!(numeric_range_regex(7, 7), "7");
        assert_eq!(numeric_range_regex(95, 105), "9[5-9]|10[0-5]");
    }

    // ---- Profile A: macOS M2 Max ------------------------------------------

    #[test]
    fn profile_a_unified_memory_is_counted_once() {
        let budget = memory_budget(&profile_a(), Backend::Metal, &Preferences::default());
        assert!(budget.unified_memory);
        assert_eq!(budget.ram_usable_bytes, 72 * GIB); // 96 − 24 GiB headroom
        assert_eq!(budget.gpus.len(), 1);
        assert_eq!(budget.gpus[0].usable_bytes, 72 * GIB);
        assert_eq!(
            budget.gpus[0].display_reserve_bytes, 0,
            "no display reserve on unified memory"
        );
    }

    #[test]
    fn profile_a_dense_70b_max_quality_picks_q6_k_fully_on_metal() {
        let prefs = with(QualityPriority::MaxQuality, 32_768, Preferences::default());
        let plan = solve(&profile_a(), &dense_70b(), &prefs, &BaseFlags::default()).unwrap();

        // Q8_0 (75 GiB + 10 GiB KV) cannot fit the 72 GiB shared pool.
        assert_eq!(plan.quant, "Q6_K");
        assert_eq!(plan.backend, Backend::Metal);
        assert_eq!(plan.gpu_layers, 81);
        assert!(plan.tensor_overrides.is_empty());
        assert_eq!(plan.tensor_split, None);
        assert_eq!(plan.threads, 8, "performance cores only");
        assert!(!plan.mmap_lazy_load);
    }

    #[test]
    fn profile_a_hybrid_moe_q8_at_256k_context() {
        let prefs = with(QualityPriority::MaxQuality, 262_144, Preferences::default());
        let base = BaseFlags {
            threads: Some(6),
            ..BaseFlags::default()
        };
        let plan = solve(&profile_a(), &hybrid_moe(), &prefs, &base).unwrap();

        assert_eq!(plan.quant, "Q8_0");
        assert_eq!(plan.memory.kv_cache_bytes, 5 * GIB);
        assert_eq!(plan.memory.kv_cache_gpu_bytes, 5 * GIB);
        assert!(plan.tensor_overrides.is_empty());
        assert_eq!(plan.threads, 6, "benchmark winner is honoured");
    }

    #[test]
    fn context_is_clamped_to_the_trained_maximum() {
        let prefs = with(QualityPriority::Balanced, 524_288, Preferences::default());
        let plan = solve(&profile_a(), &hybrid_moe(), &prefs, &BaseFlags::default()).unwrap();
        assert_eq!(plan.context_tokens, 262_144);
        assert!(plan.notes.iter().any(|n| n.contains("trained maximum")));
    }

    // ---- Profile B: Windows x64 dual GPU ----------------------------------

    #[test]
    fn profile_b_display_reserve_shapes_the_budget() {
        let hw = profile_b();
        let usable = |prefs: &Preferences| {
            memory_budget(&hw, Backend::Cuda, prefs)
                .gpus
                .iter()
                .map(|g| g.usable_bytes / GIB)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            usable(&prefs_b()),
            vec![24, 8],
            "8 GiB override on the display GPU only"
        );
        assert_eq!(
            usable(&Preferences::default()),
            vec![24, 12],
            "Balanced reserves 4 GiB"
        );
        let light = Preferences {
            headroom: Headroom::Light,
            ..Preferences::default()
        };
        assert_eq!(
            usable(&light),
            vec![24, 8],
            "Light caps the display GPU at 50%"
        );
        let aggressive = Preferences {
            headroom: Headroom::Aggressive,
            ..Preferences::default()
        };
        assert_eq!(usable(&aggressive), vec![24, 15]);
    }

    #[test]
    fn profile_b_large_moe_splits_by_usable_vram_and_offloads_top_experts() {
        let prefs = with(QualityPriority::MaxQuality, 131_072, prefs_b());
        let plan = solve(&profile_b(), &hybrid_moe(), &prefs, &BaseFlags::default()).unwrap();

        assert_eq!(
            plan.quant, "Q8_0",
            "VRAM + RAM is plenty, so quality is not reduced"
        );
        assert_eq!(plan.backend, Backend::Cuda);
        assert_split(&plan, &[0.75, 0.25]);
        // PLE goes first; then the top 10 blocks' experts (30-39) move to RAM.
        assert_eq!(
            plan.tensor_overrides,
            vec![
                PLE_TO_CPU.to_owned(),
                r"blk\.(3[0-9])\.ffn_.*_exps\.=CPU".to_owned()
            ]
        );
        assert_eq!(
            plan.gpu_layers, 41,
            "attention for every block stays on GPU"
        );
        assert_eq!(
            plan.memory.kv_cache_gpu_bytes, plan.memory.kv_cache_bytes,
            "KV cache stays in VRAM"
        );
        assert!(
            plan.memory.weights_gpu_bytes + plan.memory.kv_cache_bytes
                <= plan.memory.gpu_budget_bytes
        );
        assert_eq!(plan.threads, 16);
    }

    #[test]
    fn profile_b_ple_offload_alone_keeps_the_model_on_the_fast_gpu() {
        // UD-Q4_K_XL (23 GiB) + KV is just over the 3090 Ti's 23 GiB budget.
        // Dropping PLE to RAM is enough, so the slower 5060 Ti stays out.
        let prefs = with(QualityPriority::Balanced, 32_768, prefs_b());
        let plan = solve(&profile_b(), &hybrid_moe(), &prefs, &BaseFlags::default()).unwrap();

        assert_eq!(plan.quant, "UD-Q4_K_XL");
        assert_eq!(plan.tensor_overrides, vec![PLE_TO_CPU.to_owned()]);
        assert_split(&plan, &[1.0, 0.0]);
        assert_eq!(plan.gpu_layers, 41);
    }

    #[test]
    fn profile_b_small_model_uses_only_the_fastest_gpu() {
        let prefs = with(QualityPriority::MaxSpeed, 32_768, prefs_b());
        let plan = solve(&profile_b(), &hybrid_moe(), &prefs, &BaseFlags::default()).unwrap();

        assert_eq!(plan.quant, "IQ3_M");
        assert!(plan.tensor_overrides.is_empty());
        assert_split(&plan, &[1.0, 0.0]);
    }

    #[test]
    fn profile_b_dense_model_partially_offloads_whole_blocks() {
        // Q4_K_M 42.5 GiB + 10 GiB KV vs 30 GiB of pooled VRAM: each block is
        // 0.53 GiB weights + 0.125 GiB KV, so 35 blocks move to RAM.
        let prefs = with(QualityPriority::Balanced, 32_768, prefs_b());
        let plan = solve(&profile_b(), &dense_70b(), &prefs, &BaseFlags::default()).unwrap();

        assert_eq!(plan.quant, "Q4_K_M");
        assert_eq!(plan.gpu_layers, 45);
        assert!(
            plan.tensor_overrides.is_empty(),
            "no PLE or experts to move"
        );
        assert_split(&plan, &[0.75, 0.25]);
        assert!(plan.memory.kv_cache_gpu_bytes < plan.memory.kv_cache_bytes);
        assert!(plan.notes.iter().any(|n| n.contains("45 of 80 blocks")));
    }

    // ---- Profile C: Windows ARM64 laptop -----------------------------------

    #[test]
    fn profile_c_runs_on_cpu_with_mmap_when_model_exceeds_70_percent_of_ram() {
        // 32 GiB RAM, Balanced headroom capped at 8 GiB → 24 GiB usable.
        let prefs = with(QualityPriority::Balanced, 32_768, Preferences::default());
        let plan = solve(&profile_c(), &hybrid_moe(), &prefs, &BaseFlags::default()).unwrap();

        assert_eq!(plan.quant, "UD-Q4_K_XL"); // 23 GiB + 0.6 GiB KV ≤ 24 GiB
        assert_eq!(plan.backend, Backend::Cpu);
        assert_eq!(plan.gpu_layers, 0);
        assert_eq!(plan.tensor_split, None);
        assert!(plan.tensor_overrides.is_empty());
        assert_eq!(plan.threads, 10, "physical cores − 2");
        assert!(plan.mmap_lazy_load, "23 GiB > 70% of 32 GiB");
    }

    #[test]
    fn profile_c_no_mmap_for_a_model_under_70_percent_of_ram() {
        let prefs = with(QualityPriority::MaxSpeed, 32_768, Preferences::default());
        let plan = solve(&profile_c(), &hybrid_moe(), &prefs, &BaseFlags::default()).unwrap();
        assert_eq!(plan.quant, "IQ3_M");
        assert!(!plan.mmap_lazy_load, "17 GiB < 22.4 GiB");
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

        let plan = solve(&hw, &hybrid_moe(), &Preferences::default(), &base).unwrap();

        assert_eq!(plan.backend, Backend::Cpu);
        assert_eq!(plan.gpu_layers, 0);
        assert_eq!(
            plan.threads, 10,
            "ARM64 thread rule overrides the benchmark"
        );
    }

    #[test]
    fn profile_c_max_quality_falls_back_to_a_lighter_tier() {
        let prefs = with(QualityPriority::MaxQuality, 32_768, Preferences::default());
        let plan = solve(&profile_c(), &hybrid_moe(), &prefs, &BaseFlags::default()).unwrap();
        assert_eq!(plan.quant, "UD-Q4_K_XL");
        assert!(plan.notes.iter().any(|n| n.contains("fell back")));
    }

    #[test]
    fn profile_c_reports_when_nothing_fits() {
        let err = solve(
            &profile_c(),
            &dense_70b(),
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
                assert_eq!(needed_bytes, gib(42.5) + 10 * GIB);
                assert_eq!(available_bytes, 24 * GIB);
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    // ---- input validation --------------------------------------------------

    #[test]
    fn unknown_quant_labels_are_reported() {
        let mut model = dense_70b();
        for v in &mut model.variants {
            v.label = "BF16".into();
        }
        let err = solve(
            &profile_a(),
            &model,
            &Preferences::default(),
            &BaseFlags::default(),
        )
        .unwrap_err();
        assert!(matches!(err, SolverError::NoMatchingQuant { .. }), "{err}");
    }

    #[test]
    fn mismatched_metadata_is_rejected() {
        let mut model = dense_70b();
        model.metadata.kv_heads_per_layer.pop();
        let err = solve(
            &profile_a(),
            &model,
            &Preferences::default(),
            &BaseFlags::default(),
        )
        .unwrap_err();
        assert!(matches!(err, SolverError::InvalidModel(_)), "{err}");
    }
}
