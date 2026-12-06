//! The models the interactive menu offers, and which one it starts on.
//!
//! This list is the one place that names models, and only to offer them:
//! planning reads the chosen repository's own files, whatever is chosen
//! (AGENTS.md, "No model is special"). Each entry carries two figures so
//! the menu can say how a model would run on this machine before anything
//! is downloaded ([`crate::solver::sketch`]); a test checks them against
//! the headers of the real files in `testdata/models`.

use crate::solver::Sketch;

/// One model on the menu.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Preset {
    pub label: &'static str,
    pub repo: &'static str,
    /// Billions of weights llama.cpp loads: the blocks, the input table and
    /// the output layer (a second copy of the input table when the model
    /// ties them, as llama.cpp loads it).
    pub weights_b: f64,
    /// Billions of weights each generated token reads: each block's dense
    /// weights, the share of routed experts a token activates, and the
    /// output layer.
    pub read_b: f64,
}

/// Popular models, from Hugging Face's most-downloaded GGUF repositories
/// (December 2026), one per kind so the list covers dense, MoE, hybrid and
/// large models. Any other repository can be typed in.
pub const PRESETS: &[Preset] = &[
    Preset {
        label: "Qwen3.8 27B (dense, hybrid attention, MTP)",
        repo: "unsloth/Qwen3.8-27B-GGUF",
        weights_b: 26.9,
        read_b: 25.6,
    },
    Preset {
        label: "Qwen4 35B-A3B (MoE, 1M context, MTP)",
        repo: "unsloth/Qwen4-35B-A3B-GGUF",
        weights_b: 35.0,
        read_b: 3.4,
    },
    Preset {
        label: "Gemma 4 26B-A4B (MoE)",
        repo: "unsloth/gemma-4-26B-A4B-it-GGUF",
        weights_b: 26.0,
        read_b: 3.9,
    },
    Preset {
        label: "Gemma 4 12B (dense)",
        repo: "unsloth/gemma-4-12b-it-GGUF",
        weights_b: 12.9,
        read_b: 11.9,
    },
    Preset {
        label: "Qwen3.5 9B (dense, small)",
        repo: "unsloth/Qwen3.5-9B-GGUF",
        weights_b: 9.0,
        read_b: 7.9,
    },
    Preset {
        label: "GPT-OSS 20B (MoE)",
        repo: "unsloth/gpt-oss-20b-GGUF",
        weights_b: 20.9,
        read_b: 4.1,
    },
    Preset {
        label: "GPT-OSS 120B (MoE, large)",
        repo: "unsloth/gpt-oss-120b-GGUF",
        weights_b: 116.8,
        read_b: 6.1,
    },
    Preset {
        label: "Qwen3.8 Flash-Next (MoE, very large: 62 GiB and up)",
        repo: "unsloth/Qwen3.8-Flash-Next-GGUF",
        weights_b: 125.7,
        read_b: 6.9,
    },
];

/// The entry the menu starts on, given each preset's [`Sketch`] in list
/// order: the first that fits and is predicted to reach `floor` tokens per
/// second; without one, the fastest that fits; without speeds, the first
/// that fits in GPU memory, then the first that fits at all. The list's own
/// order stays the preference among models that run well, because which
/// model is better is not something this machine's numbers can tell.
pub fn starting_choice(sketches: &[Sketch], floor: u32) -> usize {
    let fast = |s: &Sketch| s.fits && s.tps.is_some_and(|t| t >= f64::from(floor));
    let fastest = sketches
        .iter()
        .enumerate()
        .filter(|(_, s)| s.fits && s.tps.is_some())
        .max_by(|(_, a), (_, b)| a.tps.unwrap_or(0.0).total_cmp(&b.tps.unwrap_or(0.0)))
        .map(|(i, _)| i);
    sketches
        .iter()
        .position(fast)
        .or(fastest)
        .or_else(|| sketches.iter().position(|s| s.fits && s.on_gpu))
        .or_else(|| sketches.iter().position(|s| s.fits))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::ModelCandidate;

    /// The fixture of each preset: `inspect --hf REPO --json` of the
    /// repository the preset names.
    fn fixture(repo: &str) -> Option<(ModelCandidate, String)> {
        let text = match repo {
            "unsloth/Qwen3.8-27B-GGUF" => include_str!("../testdata/models/qwen3.8-27b.json"),
            "unsloth/Qwen4-35B-A3B-GGUF" => include_str!("../testdata/models/qwen4-35b-a3b.json"),
            "unsloth/gemma-4-26B-A4B-it-GGUF" => {
                include_str!("../testdata/models/gemma-4-26b-a4b.json")
            }
            "unsloth/gemma-4-12b-it-GGUF" => include_str!("../testdata/models/gemma-4-12b.json"),
            "unsloth/Qwen3.5-9B-GGUF" => include_str!("../testdata/models/qwen3.5-9b.json"),
            "unsloth/gpt-oss-20b-GGUF" => include_str!("../testdata/models/gpt-oss-20b.json"),
            "unsloth/gpt-oss-120b-GGUF" => include_str!("../testdata/models/gpt-oss-120b.json"),
            "unsloth/Qwen3.8-Flash-Next-GGUF" => {
                include_str!("../testdata/models/qwen3.8-flash-next.json")
            }
            _ => return None,
        };
        let value: serde_json::Value = serde_json::from_str(text).ok()?;
        let source = value["source"].as_str()?.to_owned();
        Some((
            serde_json::from_value(value["candidate"].clone()).ok()?,
            source,
        ))
    }

    #[test]
    fn preset_figures_describe_the_real_files() {
        for p in PRESETS {
            let (model, source) =
                fixture(p.repo).unwrap_or_else(|| panic!("{}: no fixture", p.repo));
            assert!(source.starts_with(&format!("{}@", p.repo)), "{source}");
            let m = &model.metadata;
            // Q8_0 keeps nearly every weight at the same bits, so its bytes
            // split dense weights from experts in the same ratio as weights.
            let w = &model
                .variants
                .iter()
                .find(|v| v.label.eq_ignore_ascii_case("Q8_0"))
                .unwrap_or_else(|| panic!("{}: no Q8_0", p.repo))
                .weights;
            let dense: u64 = w.block_dense_bytes.iter().sum();
            let experts: u64 = w.block_expert_bytes.iter().sum();
            let active = if m.expert_count > 0 {
                (dense as f64
                    + experts as f64 * f64::from(m.expert_used_count) / f64::from(m.expert_count))
                    / (dense + experts) as f64
            } else {
                1.0
            };
            let table = f64::from(m.vocab_size) * f64::from(m.embedding_length);
            let weights = (w.block_params as f64 + 2.0 * table) / 1e9;
            let read = (w.block_params as f64 * active + table) / 1e9;
            assert!(
                (weights - p.weights_b).abs() <= 0.1,
                "{}: weights {weights:.2}B",
                p.repo
            );
            assert!(
                (read - p.read_b).abs() <= 0.1,
                "{}: read {read:.2}B",
                p.repo
            );
        }
    }

    fn sketch(fits: bool, on_gpu: bool, tps: Option<f64>) -> Sketch {
        Sketch {
            weight_bytes: 1,
            fits,
            on_gpu,
            tps,
        }
    }

    #[test]
    fn the_menu_starts_on_a_model_that_runs_well_here() {
        let floor = 15;
        // A model that fits and reaches the floor wins over earlier ones
        // that do not fit or are too slow.
        let s = [
            sketch(true, false, Some(4.0)),
            sketch(false, false, Some(40.0)),
            sketch(true, false, Some(22.0)),
            sketch(true, false, Some(30.0)),
        ];
        assert_eq!(starting_choice(&s, floor), 2);
        // None reaches the floor: the fastest that fits.
        let s = [
            sketch(true, false, Some(4.0)),
            sketch(false, false, Some(40.0)),
            sketch(true, false, Some(9.0)),
        ];
        assert_eq!(starting_choice(&s, floor), 2);
        // No speeds: the first that fits in GPU memory, then the first that fits.
        let s = [
            sketch(false, false, None),
            sketch(true, false, None),
            sketch(true, true, None),
        ];
        assert_eq!(starting_choice(&s, floor), 2);
        let s = [sketch(false, false, None), sketch(true, false, None)];
        assert_eq!(starting_choice(&s, floor), 1);
    }
}
