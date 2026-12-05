//! CLI entry point.
//!
//! `detect` and `inspect` are wired up so far. The full interactive flow (pick
//! a model, download llama.cpp, benchmark, solve, write the launcher) arrives
//! as the remaining modules are implemented.

use anyhow::Result;
use clap::{Parser, Subcommand};
use llama_tuner::hardware;

#[derive(Parser)]
#[command(
    version,
    about = "Auto-configure and launch llama.cpp for this machine"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Detect CPU, RAM and GPUs and print the hardware profile.
    Detect {
        /// Print machine-readable JSON instead of a human summary.
        #[arg(long)]
        json: bool,
    },
    /// Show what llama-tuner reads from a GGUF model (any shard of a split model).
    Inspect {
        path: std::path::PathBuf,
        /// Dump every metadata key and a tensor-type summary.
        #[arg(long)]
        raw: bool,
    },
}

// Returning `Result` from `main` means any error propagated with `?` is
// printed (with its `anyhow` context chain) and the process exits non-zero.
fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Detect { json } => {
            let profile = hardware::detect()?;
            if json {
                println!("{}", serde_json::to_string_pretty(&profile)?);
            } else {
                print!("{profile}");
            }
        }
        Command::Inspect { path, raw } => inspect(&path, raw)?,
    }
    Ok(())
}

fn inspect(path: &std::path::Path, raw: bool) -> Result<()> {
    use llama_tuner::gguf::{self, BlockMemory, ModelMetadata, WeightBreakdown};
    use llama_tuner::hardware::fmt_gib;
    use llama_tuner::solver::{self, KvCacheType};

    let model = gguf::reader::read_model(path)?;
    let name = path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    println!(
        "{name}: {} shard(s), {} tensors, {} on disk",
        model.shards.len(),
        model.tensors.len(),
        fmt_gib(model.file_bytes)
    );

    // Vision projectors (`mmproj-*.gguf`) are not language models: no blocks to place.
    if model.header.get_str("general.architecture") == Some("clip") {
        let projector = model
            .header
            .get_str("clip.projector_type")
            .unwrap_or("unknown");
        println!("  Multimodal projector ({projector}); llama-server loads it with --mmproj");
        if raw {
            print_raw(&model);
        }
        return Ok(());
    }

    let meta = ModelMetadata::from_gguf(&model.header)?;
    let w = WeightBreakdown::from_tensors(&meta, &model.tensors)?;
    let mtp = if meta.mtp_block_count > 0 {
        format!(" + {} MTP", meta.mtp_block_count)
    } else {
        String::new()
    };
    println!(
        "  Architecture  {}, {} blocks{mtp}, trained context {} tokens",
        meta.architecture, meta.block_count, meta.context_length
    );

    let count = |f: fn(&BlockMemory) -> bool| meta.blocks.iter().filter(|b| f(b)).count();
    let full = count(|b| matches!(b, BlockMemory::Attention { .. }));
    let sliding = count(|b| matches!(b, BlockMemory::SlidingWindow { .. }));
    let recurrent = count(|b| matches!(b, BlockMemory::Recurrent));
    let mut layout = format!("{full} full attention");
    if sliding > 0 {
        layout += &format!(", {sliding} sliding window");
    }
    if recurrent > 0 {
        layout += &format!(", {recurrent} recurrent");
    }
    println!("  Blocks        {layout}");
    if meta.expert_count > 0 {
        println!(
            "  Experts       {} routed, {} active per token",
            meta.expert_count, meta.expert_used_count
        );
    }

    let mut parts = vec![format!("blocks {}", fmt_gib(w.block_bytes()))];
    if w.expert_bytes() > 0 {
        parts[0] += &format!(" (experts {})", fmt_gib(w.expert_bytes()));
    }
    if w.per_layer_token_embd_bytes > 0 {
        parts.push(format!(
            "per-layer embeddings {}",
            fmt_gib(w.per_layer_token_embd_bytes)
        ));
    }
    parts.push(format!("token_embd {}", fmt_gib(w.token_embd_bytes)));
    parts.push(format!("output {}", fmt_gib(w.output_bytes)));
    if w.mtp_bytes > 0 {
        parts.push(format!("MTP {}", fmt_gib(w.mtp_bytes)));
    }
    println!(
        "  Weights       {}: {}",
        fmt_gib(w.total_bytes),
        parts.join(", ")
    );
    let label = gguf::quant_label_from_path(path).unwrap_or_else(|| "unknown quant".into());
    println!(
        "  Quant         {label}, {:.2} bits per weight in the blocks",
        w.block_bits_per_weight()
    );
    for ctx in [32_768, 131_072, 262_144] {
        let ctx = ctx.min(meta.context_length.max(1));
        let bytes: u64 = solver::block_cache_bytes(&meta, ctx, KvCacheType::F16)
            .iter()
            .sum();
        println!(
            "  Cache @ {:>4}K {} (f16 KV + recurrent state, {} server slots)",
            ctx / 1024,
            fmt_gib(bytes),
            solver::SERVER_SLOTS
        );
    }

    if raw {
        print_raw(&model);
    }
    Ok(())
}

/// Every metadata key, then tensors grouped by name pattern and by type.
fn print_raw(model: &llama_tuner::gguf::reader::GgufModel) {
    use llama_tuner::gguf::reader::MetaValue;
    use llama_tuner::hardware::fmt_gib;
    use std::collections::BTreeMap;

    println!("\nMetadata:");
    for (key, value) in &model.header.metadata {
        let shown = match value {
            // `floor_char_boundary` avoids slicing through a UTF-8 character.
            MetaValue::Str(s) if s.len() > 80 => {
                format!("{:?}… ({} bytes)", &s[..s.floor_char_boundary(80)], s.len())
            }
            other => format!("{other:?}"),
        };
        println!("  {key} = {shown}");
    }

    // Block numbers become `N`, so `blk.7.ffn_up_exps.weight` groups with its peers.
    let mut by_pattern = BTreeMap::<String, (u64, u64, String)>::new();
    let mut by_type = BTreeMap::<u32, (u64, u64)>::new();
    for t in &model.tensors {
        let bytes = t.n_bytes().unwrap_or(0);
        let pattern = t
            .name
            .split('.')
            .map(|p| {
                if p.chars().all(|c| c.is_ascii_digit()) {
                    "N"
                } else {
                    p
                }
            })
            .collect::<Vec<_>>()
            .join(".");
        let e = by_pattern.entry(pattern).or_default();
        e.0 += 1;
        e.1 += bytes;
        if e.2.is_empty() {
            e.2 = format!("{} {:?} type {}", t.name, t.dims, t.ggml_type);
        }
        let e = by_type.entry(t.ggml_type).or_default();
        e.0 += 1;
        e.1 += bytes;
    }
    println!("\nTensors by name:");
    for (pattern, (count, bytes, example)) in by_pattern {
        println!(
            "  {pattern:<42} x{count:<4} {:>9}  e.g. {example}",
            fmt_gib(bytes)
        );
    }
    println!("\nTensors by ggml type:");
    for (ty, (count, bytes)) in by_type {
        println!("  type {ty:>2}: {count:>5} tensors, {}", fmt_gib(bytes));
    }
}
