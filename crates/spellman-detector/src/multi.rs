//! Multi-language document segmentation using the existing folded model.
//!
//! Single-language [`crate::SingleDetector`] mean-pools every feature token of a
//! document into one logit vector, which buries embedded quotations under the
//! majority language's cross-negative weights (and whole-document script
//! routing lets a single kana flip an entire document to Japanese).
//!
//! Because spellman's folded table `P = E·W` is strictly linear before softmax,
//! multiplying a span's logit by its token count yields an **exact additive
//! token score**:
//!
//! ```text
//! N(S) · logit(S)_c = Σ_{t ∈ S} (sign(t) · P[bucket(t), c] + b_c)
//! ```
//!
//! This module scores each word-level atom once via a branchless 32-lane int8
//! gather and runs exact minimum-duration Viterbi dynamic programming in
//! `O(M · C)` time over `M` atoms and `C = NUM_LANGS + 1` states (all 30
//! supported languages plus an explicit `None`/`und` state for unsupported
//! alphabetic scripts such as Greek or Hangul):
//!
//! - **Exact alignment with spellman:** for any fixed segment `[l, r)`, its
//!   accumulated emission (dropping the cross-boundary word bigram at `l`) is
//!   bit-for-bit identical to `N(l, r) · logit_spellman(l, r)`, avoiding
//!   single-word softmax noise while keeping exact single-language parity when
//!   no switch occurs.
//! - **Single-word suppression, quote & switch detection:** an embedded
//!   insertion (`A → B → A`) pays `2λ` plus the hard minimum span length
//!   `min_words`, absorbing 1–2 word foreign loanwords while cleanly catching
//!   quotations and permanent language switches (`A → B`, paying `1λ`).
//! - **Direct scripts & CJK:** `cmn`, `jpn`, `hin`, `ara` are never trained in
//!   `P`; they receive scale-calibrated synthetic emissions per script run,
//!   generalizing the Kana-beats-Han rule to multilingual documents.
//! - **Boundary snapping:** structural boundaries (newlines, sentence
//!   terminators, quotes) discount `λ` so ambiguous edge words snap cleanly to
//!   linguistic boundaries.

use std::ops::Range;
use std::path::Path;

use spellman_language::{Lang, NUM_LANGS, Script, char_script};

use crate::Detection;
use crate::features::{
    FeatureConfig, WordClass, classify_word, push_word_unigram_keys, word_bigram_key,
};
use crate::hash::FeatureHasher;
use crate::jit::TABLE_COLS;
use crate::model::{Model, ModelError};
use crate::route::ScriptGroup;

/// Number of model-trained language columns (`Cyrillic` 0..21 + `Latin` 21..26).
const NUM_TRAINED: usize = 26;
/// Extra Viterbi state representing unsupported alphabetic scripts (`lang: None`).
const STATE_UND: usize = NUM_LANGS;
/// Total Viterbi states: 26 trained + 4 direct-script + 1 unsupported-script.
const NUM_STATES: usize = NUM_LANGS + 1;
/// Backpointer sentinel meaning "extend current segment by 1 atom".
const BACK_STAY: u8 = u8::MAX;

/// A contiguous UTF-8 byte span of a document assigned to one language.
///
/// For any non-empty input `text`, the spans returned by
/// [`MultiLangDetector::detect_spans`] partition `0..text.len()` with no gaps
/// or overlaps, and every `start`/`end` lies on a UTF-8 char boundary.
#[derive(Clone, Debug, PartialEq)]
pub struct LanguageSpan {
    /// Start byte offset in the input `&str` (inclusive).
    pub start: usize,
    /// End byte offset in the input `&str` (exclusive).
    pub end: usize,
    /// Language detection over this span (`confidence` and `is_uncertain`
    /// calibrated with the model's θ; `1.0 / false` for direct scripts;
    /// `0.0 / true` when `lang` is `None`).
    pub detection: Detection,
}

impl LanguageSpan {
    /// Convenience byte range for slicing `&text[span.range()]`.
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }
}

/// Aggregated share of one language in a multilingual document.
#[derive(Clone, Debug, PartialEq)]
pub struct LanguageShare {
    /// Language (`None` for unsupported-script / undetermined spans).
    pub lang: Option<Lang>,
    /// Fraction of the document's alphabetic characters (or bytes when no
    /// letters exist) belonging to this language, in `0.0..=1.0`.
    pub share: f32,
    /// Total byte length across all spans of this language.
    pub bytes: usize,
    /// Number of contiguous spans of this language.
    pub span_count: usize,
}

/// Summarize a slice of [`LanguageSpan`]s into per-language document shares,
/// sorted descending by share.
pub fn summarize_spans(text: &str, spans: &[LanguageSpan]) -> Vec<LanguageShare> {
    if spans.is_empty() {
        return Vec::new();
    }
    let mut letter_totals = [0usize; NUM_STATES];
    let mut byte_totals = [0usize; NUM_STATES];
    let mut span_counts = [0usize; NUM_STATES];
    let mut total_letters = 0usize;
    let mut total_bytes = 0usize;

    for span in spans {
        let state = span.detection.lang.map_or(STATE_UND, Lang::index);
        let slice = &text[span.start..span.end];
        let letters = slice.chars().filter(|c| c.is_alphabetic()).count();
        letter_totals[state] += letters;
        byte_totals[state] += slice.len();
        span_counts[state] += 1;
        total_letters += letters;
        total_bytes += slice.len();
    }

    let use_letters = total_letters > 0;
    let denom = if use_letters {
        total_letters as f32
    } else {
        total_bytes.max(1) as f32
    };

    let mut out = Vec::new();
    for state in 0..NUM_STATES {
        if span_counts[state] == 0 {
            continue;
        }
        let num = if use_letters {
            letter_totals[state] as f32
        } else {
            byte_totals[state] as f32
        };
        out.push(LanguageShare {
            lang: if state < NUM_LANGS {
                Some(Lang::ALL[state])
            } else {
                None
            },
            share: num / denom,
            bytes: byte_totals[state],
            span_count: span_counts[state],
        });
    }
    out.sort_by(|a, b| {
        b.share
            .total_cmp(&a.share)
            .then_with(|| b.bytes.cmp(&a.bytes))
    });
    out
}

/// Named sensitivity presets for [`MultiLangConfig`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MultiLangPreset {
    /// Strict monolingual stability for noisy UGC (tweets, chat, comments):
    /// only substantial quotations (5+ cross-script words, ~10+ same-script
    /// words) or full language switches create new spans.
    Conservative,
    /// General-purpose default: suppresses 1–2 word foreign loanwords while
    /// detecting quotations (3–5+ cross-script words, 7–10+ same-script words)
    /// and full language switches with ~99.85%+ monolingual stability.
    #[default]
    Balanced,
    /// High recall for short quotations (3-word cross-script and ~5-word
    /// same-script insertions), while keeping `min_words = 3` so single
    /// foreign words remain absorbed.
    Sensitive,
}

impl MultiLangPreset {
    /// Expand this preset into its concrete [`MultiLangConfig`].
    pub const fn config(self) -> MultiLangConfig {
        match self {
            MultiLangPreset::Conservative => MultiLangConfig::conservative(),
            MultiLangPreset::Balanced => MultiLangConfig::balanced(),
            MultiLangPreset::Sensitive => MultiLangConfig::sensitive(),
        }
    }
}

impl From<MultiLangPreset> for MultiLangConfig {
    fn from(preset: MultiLangPreset) -> Self {
        preset.config()
    }
}

/// Configuration knobs for multi-language segmentation.
///
/// Start from [`Self::balanced`] (the [`Default`]), [`Self::conservative`], or
/// [`Self::sensitive`] (or convert a [`MultiLangPreset`]), and optionally
/// refine individual fields with the `with_*` helpers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultiLangConfig {
    /// Hard minimum span length in word-equivalents (each Latin/Cyrillic/
    /// Arabic/Devanagari word counts as 1; space-less CJK runs are chunked
    /// into ~2-char pseudo-words).
    ///
    /// Prevents single foreign words (even very long compound words) and
    /// isolated opening/closing words from ever forming standalone spans.
    /// Default: `3`.
    pub min_words: usize,
    /// Dimensionless switch resistance, in units of one average word's model
    /// score scale (`25 · token_scale`).
    ///
    /// An embedded quotation (`A → B → A`) pays `2 × switch_penalty`, while a
    /// permanent language change (`A → B`) pays `1 × switch_penalty`. Higher
    /// values suppress shorter insertions and tighten false-split resistance.
    /// Default: `2.3` (~650 token-nats on the shipped v16 model).
    pub switch_penalty: f32,
    /// Multiplier applied to `switch_penalty` at strong structural boundaries
    /// (newlines and sentence terminators `. ! ? …`). Soft boundaries (quotes,
    /// parentheses, colons, dashes) use the midpoint `(1.0 + discount) / 2`.
    /// Default: `0.65`.
    pub boundary_discount: f32,
    /// Multiplier applied to `switch_penalty` when switching directly at a
    /// writing-system change (e.g. Cyrillic ↔ Latin or Cyrillic ↔ CJK) into a
    /// language matching the new script. Cross-script switches carry almost
    /// zero monolingual false-split risk (1–2 word foreign loanwords are
    /// already blocked by `min_words`), so discounting script boundaries
    /// sharply improves recall on short 3–5 word quotations without hurting
    /// same-script precision.
    /// Default: `0.45`.
    pub script_change_discount: f32,
}

impl MultiLangConfig {
    /// Strict monolingual stability for noisy UGC (tweets, chat, comments):
    /// `min_words = 3`, `switch_penalty = 3.0`, `boundary_discount = 0.65`,
    /// `script_change_discount = 0.45`.
    pub const fn conservative() -> Self {
        MultiLangConfig {
            min_words: 3,
            switch_penalty: 3.0,
            boundary_discount: 0.65,
            script_change_discount: 0.45,
        }
    }

    /// General-purpose default (identical to [`Default::default`]):
    /// `min_words = 3`, `switch_penalty = 2.3`, `boundary_discount = 0.65`,
    /// `script_change_discount = 0.45`.
    pub const fn balanced() -> Self {
        MultiLangConfig {
            min_words: 3,
            switch_penalty: 2.3,
            boundary_discount: 0.65,
            script_change_discount: 0.45,
        }
    }

    /// Higher recall on short quotations (3–4 word cross-script and ~5 word
    /// same-script insertions) while keeping `min_words = 3` so single foreign
    /// words remain absorbed: `min_words = 3`, `switch_penalty = 2.1`,
    /// `boundary_discount = 0.65`, `script_change_discount = 0.35`.
    pub const fn sensitive() -> Self {
        MultiLangConfig {
            min_words: 3,
            switch_penalty: 2.1,
            boundary_discount: 0.65,
            script_change_discount: 0.35,
        }
    }

    /// Override [`Self::min_words`].
    pub const fn with_min_words(mut self, min_words: usize) -> Self {
        self.min_words = min_words;
        self
    }

    /// Override [`Self::switch_penalty`].
    pub const fn with_switch_penalty(mut self, switch_penalty: f32) -> Self {
        self.switch_penalty = switch_penalty;
        self
    }

    /// Override [`Self::boundary_discount`].
    pub const fn with_boundary_discount(mut self, boundary_discount: f32) -> Self {
        self.boundary_discount = boundary_discount;
        self
    }

    /// Override [`Self::script_change_discount`].
    pub const fn with_script_change_discount(mut self, script_change_discount: f32) -> Self {
        self.script_change_discount = script_change_discount;
        self
    }
}

impl Default for MultiLangConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

/// Errors loading a [`MultiLangDetector`].
#[derive(Debug, snafu::Snafu)]
pub enum MultiLangError {
    #[snafu(display("model: {source}"))]
    Model {
        #[snafu(source(from(ModelError, Box::new)))]
        source: Box<ModelError>,
    },
    #[snafu(display("hub: {source}"))]
    Hub {
        #[snafu(source(from(crate::hub::HubError, Box::new)))]
        source: Box<crate::hub::HubError>,
    },
}

/// Multi-language span detector running directly on the host int8 folded table.
///
/// Immutable and `Sync` once loaded: safe to share via `&MultiLangDetector`
/// across `rayon` threads with zero synchronization or weight duplication.
#[derive(Clone, Debug)]
pub struct MultiLangDetector {
    /// `[D + 1, TABLE_COLS]` int8 folded score table (32-byte aligned rows).
    q_padded: Vec<i8>,
    /// Per-language column scales (`[NUM_LANGS]`).
    scales: [f32; NUM_LANGS],
    /// Per-language biases (`[NUM_LANGS]`).
    bias: [f32; NUM_LANGS],
    /// Characteristic per-token logit RMS across trained columns (for
    /// scale-invariant `switch_penalty` and direct-script calibration).
    token_scale: f32,
    features: FeatureConfig,
    hasher: FeatureHasher,
    log2_d: u32,
    theta: f32,
}

impl MultiLangDetector {
    /// Build a multi-language detector from an already-loaded [`Model`].
    pub fn from_model(model: &Model) -> Self {
        debug_assert_eq!(ScriptGroup::Cyrillic.column_range(), 0..21);
        debug_assert_eq!(ScriptGroup::Latin.column_range(), 21..NUM_TRAINED);

        let rows = model.table.q.len() / NUM_LANGS;
        let mut q_padded = vec![0i8; rows * TABLE_COLS];
        for (dst, src) in q_padded
            .as_chunks_mut::<TABLE_COLS>()
            .0
            .iter_mut()
            .zip(model.table.q.as_chunks::<NUM_LANGS>().0)
        {
            dst[..NUM_LANGS].copy_from_slice(src);
        }

        let mut scales = [0.0f32; NUM_LANGS];
        scales.copy_from_slice(&model.table.scales);
        let mut bias = [0.0f32; NUM_LANGS];
        bias.copy_from_slice(&model.bias);

        let token_scale = compute_token_scale(&q_padded, rows.saturating_sub(1), &scales);

        MultiLangDetector {
            q_padded,
            scales,
            bias,
            token_scale,
            features: model.features,
            hasher: model.hasher,
            log2_d: model.log2_d,
            theta: model.metadata.theta,
        }
    }

    /// Load from a local model directory (`model.json` + `model.safetensors`).
    pub fn load(dir: &Path) -> Result<Self, MultiLangError> {
        use snafu::prelude::*;
        let model = Model::load(dir).context(ModelSnafu)?;
        Ok(Self::from_model(&model))
    }

    /// Load the default model from the Hugging Face Hub cache.
    pub fn from_hub() -> Result<Self, MultiLangError> {
        use snafu::prelude::*;
        let dir =
            crate::hub::download_model(crate::hub::DEFAULT_HUB_REPO, None).context(HubSnafu)?;
        Self::load(&dir)
    }

    /// Load any Hub repo (optionally under a variant subdirectory).
    pub fn from_hub_repo(repo_id: &str, variant: Option<&str>) -> Result<Self, MultiLangError> {
        use snafu::prelude::*;
        let dir = crate::hub::download_model(repo_id, variant).context(HubSnafu)?;
        Self::load(&dir)
    }

    /// Characteristic per-token logit scale derived from the folded table.
    pub fn token_scale(&self) -> f32 {
        self.token_scale
    }

    /// Segment `text` into contiguous language spans using [`MultiLangConfig::balanced`].
    pub fn detect_spans(&self, text: &str) -> Vec<LanguageSpan> {
        self.detect_spans_with_config(text, &MultiLangConfig::default())
    }

    /// Segment `text` into contiguous language spans using a named [`MultiLangPreset`].
    pub fn detect_spans_with_preset(
        &self,
        text: &str,
        preset: MultiLangPreset,
    ) -> Vec<LanguageSpan> {
        self.detect_spans_with_config(text, &preset.config())
    }

    /// Segment `text` into contiguous language spans using an explicit config.
    pub fn detect_spans_with_config(
        &self,
        text: &str,
        config: &MultiLangConfig,
    ) -> Vec<LanguageSpan> {
        if text.is_empty() {
            return Vec::new();
        }
        let atoms = tokenize_atoms(text);
        if atoms.is_empty() {
            return vec![LanguageSpan {
                start: 0,
                end: text.len(),
                detection: Detection {
                    lang: None,
                    confidence: 0.0,
                    is_uncertain: true,
                },
            }];
        }

        let m = atoms.len();
        let min_len = config.min_words.max(1);
        let word_scale = 25.0 * self.token_scale;
        let base_lambda = (config.switch_penalty.max(0.0)) * word_scale;
        let strong_disc = config.boundary_discount.clamp(0.0, 1.0);
        let soft_disc = 0.5 * (1.0 + strong_disc);
        let script_disc = config.script_change_discount.clamp(0.0, 1.0);

        // Score every atom once, building `pref_stay` and running exact
        // minimum-duration Viterbi in O(M * NUM_STATES).
        let mut pref_stay: Vec<[f32; NUM_STATES]> = Vec::with_capacity(m + 1);
        pref_stay.push([0.0f32; NUM_STATES]);
        let mut pref_trained_toks: Vec<u32> = Vec::with_capacity(m + 1);
        pref_trained_toks.push(0);

        // Ring buffers of length `min_len + 1` for `dp` and cross-word bigram
        // emissions (so we can subtract `bi[seg_start]` in O(1) without storing
        // all `M` bigram vectors).
        let ring_len = min_len + 1;
        let mut dp_ring = vec![[0.0f32; NUM_STATES]; ring_len];
        let mut bi_ring = vec![[0.0f32; NUM_STATES]; ring_len];
        let mut bi_tok_ring = vec![0u32; ring_len];

        // Store per-atom bigram hashes (only 8 bytes/atom) so we can recompute
        // the exact boundary bigram subtraction for the few winning spans at
        // readout time.
        let mut atom_hashes: Vec<Option<u64>> = Vec::with_capacity(m);
        let mut back: Vec<[u8; NUM_STATES]> = if m >= 2 * min_len {
            Vec::with_capacity(m)
        } else {
            Vec::new()
        };

        let mut key_buf: Vec<u64> = Vec::with_capacity(128);
        let mut prev_word_hash: Option<u64> = None;
        let mut script_run_len: usize = 0;

        for (i, atom) in atoms.iter().enumerate() {
            if i > 0 && atoms[i - 1].script_class == atom.script_class {
                script_run_len += 1;
            } else {
                script_run_len = 1;
            }
            let (uni_e, n_uni, bi_e, n_bi, word_hash) = self.score_atom(
                text,
                atom,
                if atom.bigram_break {
                    None
                } else {
                    prev_word_hash
                },
                &mut key_buf,
            );
            prev_word_hash = word_hash;
            atom_hashes.push(word_hash);

            let prev_pref = pref_stay[i];
            let mut next_pref = [0.0f32; NUM_STATES];
            for c in 0..NUM_STATES {
                next_pref[c] = prev_pref[c] + uni_e[c] + bi_e[c];
            }
            pref_stay.push(next_pref);
            pref_trained_toks.push(pref_trained_toks[i] + n_uni + n_bi);

            let slot = i % ring_len;
            bi_ring[slot] = bi_e;
            bi_tok_ring[slot] = n_bi;

            if m < 2 * min_len {
                // Too short to contain two segments of length >= min_len:
                // no switches possible, only prefix sums are needed.
                continue;
            }

            if i == 0 {
                dp_ring[slot] = uni_e;
                back.push([BACK_STAY; NUM_STATES]);
            } else if i < 2 * min_len - 1 {
                let prev_dp = dp_ring[(i - 1) % ring_len];
                let mut cur_dp = [0.0f32; NUM_STATES];
                for c in 0..NUM_STATES {
                    cur_dp[c] = prev_dp[c] + uni_e[c] + bi_e[c];
                }
                dp_ring[slot] = cur_dp;
                back.push([BACK_STAY; NUM_STATES]);
            } else {
                let prev_dp = dp_ring[(i - 1) % ring_len];
                let switch_prev_idx = i - min_len;
                let seg_start = switch_prev_idx + 1;
                let switch_dp = dp_ring[switch_prev_idx % ring_len];
                let seg_bi = bi_ring[seg_start % ring_len];
                let pref_start = pref_stay[seg_start];

                // Top-2 of dp[i - min_len] -> O(C) transition max!
                let (best1_c, best1_v, best2_c, best2_v) = top2(&switch_dp);

                let struct_disc = match atoms[seg_start].boundary {
                    Boundary::Strong => strong_disc,
                    Boundary::Soft => soft_disc,
                    Boundary::None => 1.0,
                };
                let lam_same = base_lambda * struct_disc;
                let prev_script = atoms[switch_prev_idx].script_class;
                let cur_script = atoms[seg_start].script_class;
                // Only grant the cross-script discount when the entire seed
                // window `[seg_start..=i]` is homogeneous in `cur_script`, so
                // a single long foreign word cannot steal neighboring words of
                // the original script to qualify for a discounted switch.
                let is_clean_script_edge = prev_script != cur_script && script_run_len >= min_len;
                let lam_cross = base_lambda * struct_disc.min(script_disc);

                let mut cur_dp = [0.0f32; NUM_STATES];
                let mut bp = [BACK_STAY; NUM_STATES];
                for c in 0..NUM_STATES {
                    let stay = prev_dp[c] + uni_e[c] + bi_e[c];
                    let seg_score = (next_pref[c] - pref_start[c]) - seg_bi[c];
                    let (other_c, other_v) = if c == best1_c {
                        (best2_c, best2_v)
                    } else {
                        (best1_c, best1_v)
                    };
                    let lam = if is_clean_script_edge && state_matches_script(c, cur_script) {
                        lam_cross
                    } else {
                        lam_same
                    };
                    let switch = other_v - lam + seg_score;
                    if stay >= switch {
                        cur_dp[c] = stay;
                    } else {
                        cur_dp[c] = switch;
                        bp[c] = other_c as u8;
                    }
                }
                dp_ring[slot] = cur_dp;
                back.push(bp);
            }
        }

        // Recover segment list as `(atom_start, atom_end, state)`.
        let raw_segments: Vec<(usize, usize, usize)> = if m < 2 * min_len {
            let total = &pref_stay[m];
            let best_state = argmax(total);
            vec![(0, m, best_state)]
        } else {
            let last_dp = &dp_ring[(m - 1) % ring_len];
            let mut c = argmax(last_dp);
            let mut segs = Vec::new();
            let mut seg_end = m;
            let mut i = m - 1;
            loop {
                let b = back[i][c];
                if b == BACK_STAY {
                    if i == 0 {
                        segs.push((0, seg_end, c));
                        break;
                    }
                    i -= 1;
                } else {
                    let seg_start = i + 1 - min_len;
                    segs.push((seg_start, seg_end, c));
                    seg_end = seg_start;
                    i = seg_start - 1;
                    c = b as usize;
                }
            }
            segs.reverse();
            segs
        };

        // Convert atom segments into contiguous byte spans with calibrated
        // per-span `Detection`.
        let mut out = Vec::with_capacity(raw_segments.len());
        let mut cur_byte_start = 0usize;
        for (idx, &(atom_start, atom_end, state)) in raw_segments.iter().enumerate() {
            let byte_end = if idx + 1 == raw_segments.len() {
                text.len()
            } else {
                let prev_end = atoms[atom_end - 1].byte_end;
                let next_start = atoms[atom_end].byte_start;
                choose_byte_cut(text, prev_end, next_start)
            };

            let detection = self.readout_span(
                state,
                atom_start,
                atom_end,
                &atoms,
                &atom_hashes,
                &pref_stay,
                &pref_trained_toks,
            );
            out.push(LanguageSpan {
                start: cur_byte_start,
                end: byte_end,
                detection,
            });
            cur_byte_start = byte_end;
        }
        out
    }

    /// Compute exact per-span [`Detection`] using the accumulated prefix sums.
    #[allow(clippy::too_many_arguments)]
    fn readout_span(
        &self,
        state: usize,
        atom_start: usize,
        atom_end: usize,
        atoms: &[Atom],
        atom_hashes: &[Option<u64>],
        pref_stay: &[[f32; NUM_STATES]],
        pref_trained_toks: &[u32],
    ) -> Detection {
        if state == STATE_UND {
            return Detection {
                lang: None,
                confidence: 0.0,
                is_uncertain: true,
            };
        }
        if state >= NUM_TRAINED {
            return Detection {
                lang: Some(Lang::ALL[state]),
                confidence: 1.0,
                is_uncertain: false,
            };
        }

        // Trained language (0..26): subtract any cross-boundary bigram at
        // `atom_start` to recover the exact span logit sum `N(S) * logit(S)`.
        let mut seg_sum = [0.0f32; NUM_TRAINED];
        for c in 0..NUM_TRAINED {
            seg_sum[c] = pref_stay[atom_end][c] - pref_stay[atom_start][c];
        }
        let mut tok_count = pref_trained_toks[atom_end] - pref_trained_toks[atom_start];

        if atom_start > 0
            && !atoms[atom_start].bigram_break
            && let (Some(prev_h), Some(cur_h)) =
                (atom_hashes[atom_start - 1], atom_hashes[atom_start])
        {
            let bi_key = word_bigram_key(prev_h, cur_h);
            let bi_i32 = self.sum_keys_i32(&[bi_key]);
            for c in 0..NUM_TRAINED {
                seg_sum[c] -= bi_i32[c] as f32 * self.scales[c] + self.bias[c];
            }
            tok_count = tok_count.saturating_sub(1);
        }

        if tok_count == 0 {
            return Detection {
                lang: Some(Lang::ALL[state]),
                confidence: 0.0,
                is_uncertain: true,
            };
        }

        let inv = 1.0 / tok_count as f32;
        let mut logits = [0.0f32; NUM_TRAINED];
        let mut max_logit = f32::NEG_INFINITY;
        for c in 0..NUM_TRAINED {
            let l = seg_sum[c] * inv;
            logits[c] = l;
            if l > max_logit {
                max_logit = l;
            }
        }
        let mut exp_sum = 0.0f32;
        let mut state_exp = 0.0f32;
        for (c, &l) in logits.iter().enumerate() {
            let e = (l - max_logit).exp();
            exp_sum += e;
            if c == state {
                state_exp = e;
            }
        }
        let confidence = state_exp / exp_sum;
        Detection {
            lang: Some(Lang::ALL[state]),
            confidence,
            is_uncertain: confidence < self.theta,
        }
    }

    /// Score a single evidential atom into `(uni_emission, n_uni_trained,
    /// bi_emission, n_bi_trained, optional_word_hash)`.
    fn score_atom(
        &self,
        text: &str,
        atom: &Atom,
        prev_word_hash: Option<u64>,
        key_buf: &mut Vec<u64>,
    ) -> ([f32; NUM_STATES], u32, [f32; NUM_STATES], u32, Option<u64>) {
        match atom.kind {
            AtomKind::Trained => {
                let slice = &text[atom.byte_start..atom.byte_end];
                key_buf.clear();
                let h = push_word_unigram_keys(slice, &self.features, key_buf);
                let n_uni = key_buf.len() as u32;
                let uni_i32 = self.sum_keys_i32(key_buf);
                let mut uni_e = [0.0f32; NUM_STATES];
                let mut min_trained = f32::INFINITY;
                for c in 0..NUM_TRAINED {
                    let v = uni_i32[c] as f32 * self.scales[c] + n_uni as f32 * self.bias[c];
                    uni_e[c] = v;
                    if v < min_trained {
                        min_trained = v;
                    }
                }
                // Direct-script and `und` states were never trained in `P`;
                // floor them to the weakest trained column on this Latin/
                // Cyrillic word so cross-script margins match Latin↔Cyrillic.
                for e in &mut uni_e[NUM_TRAINED..NUM_STATES] {
                    *e = min_trained;
                }

                let mut bi_e = [0.0f32; NUM_STATES];
                let mut n_bi = 0u32;
                if let Some(prev_h) = prev_word_hash {
                    let bi_key = word_bigram_key(prev_h, h);
                    let bi_i32 = self.sum_keys_i32(&[bi_key]);
                    let mut min_bi = f32::INFINITY;
                    for c in 0..NUM_TRAINED {
                        let v = bi_i32[c] as f32 * self.scales[c] + self.bias[c];
                        bi_e[c] = v;
                        if v < min_bi {
                            min_bi = v;
                        }
                    }
                    for e in &mut bi_e[NUM_TRAINED..NUM_STATES] {
                        *e = min_bi;
                    }
                    n_bi = 1;
                }
                (uni_e, n_uni, bi_e, n_bi, Some(h))
            }
            AtomKind::Cjk { n_han, n_kana } => {
                // CJK ideographs/kana carry ~2.5-3x the lexical density of a
                // Latin/Cyrillic letter. Generalize route.rs's Kana-beats-Han
                // rule: Han favors Cmn by 25% of char_w over Jpn (small enough
                // that long Kanji compounds inside Japanese never flip to Cmn,
                // large enough that a full Chinese sentence before/after
                // Japanese cleanly splits), while Kana gives 100% margin to Jpn.
                let char_w = 18.0 * self.token_scale;
                let han_eps = 0.25 * char_w;
                let mut uni_e = [0.0f32; NUM_STATES];
                uni_e[Lang::Cmn.index()] = n_han as f32 * char_w;
                uni_e[Lang::Jpn.index()] =
                    n_han as f32 * (char_w - han_eps) + n_kana as f32 * char_w;
                (uni_e, 0, [0.0f32; NUM_STATES], 0, None)
            }
            AtomKind::DirectAlpha { lang, n_chars } => {
                let char_w = 7.0 * self.token_scale;
                let mut uni_e = [0.0f32; NUM_STATES];
                uni_e[lang.index()] = n_chars as f32 * char_w;
                (uni_e, 0, [0.0f32; NUM_STATES], 0, None)
            }
            AtomKind::Unsupported { n_chars, is_hangul } => {
                let char_w = if is_hangul {
                    15.0 * self.token_scale
                } else {
                    7.0 * self.token_scale
                };
                let mut uni_e = [0.0f32; NUM_STATES];
                uni_e[STATE_UND] = n_chars as f32 * char_w;
                (uni_e, 0, [0.0f32; NUM_STATES], 0, None)
            }
        }
    }

    /// Branchless exact `i32` sum over 32-lane padded int8 rows using the
    /// two's complement identity `-x = (x ^ -1) + 1`.
    #[inline]
    fn sum_keys_i32(&self, keys: &[u64]) -> [i32; TABLE_COLS] {
        let mut acc = [0i32; TABLE_COLS];
        let mut neg_count = 0i32;
        let log2_d = self.log2_d;
        let q = &self.q_padded;
        for &k in keys {
            let (bucket, neg) = self.hasher.bucket(k, log2_d);
            let mask = -(neg as i32);
            neg_count += neg as i32;
            let row = &q[bucket as usize * TABLE_COLS..][..TABLE_COLS];
            for (a, &v) in acc.iter_mut().zip(row) {
                *a += i32::from(v) ^ mask;
            }
        }
        for a in &mut acc[..NUM_TRAINED] {
            *a += neg_count;
        }
        acc
    }
}

/// Compute the median per-column RMS of `P` across the 26 trained columns so
/// `switch_penalty` and direct-script margins scale cleanly across models.
fn compute_token_scale(q_padded: &[i8], num_buckets: usize, scales: &[f32; NUM_LANGS]) -> f32 {
    if num_buckets == 0 {
        return 1.0;
    }
    let mut sum_sq = [0.0f64; NUM_TRAINED];
    // Stride-sample up to ~16k buckets for sub-millisecond load time while
    // staying completely deterministic.
    let stride = (num_buckets / 16_384).max(1);
    let mut sampled = 0usize;
    let mut r = 0usize;
    while r < num_buckets {
        let row = &q_padded[r * TABLE_COLS..][..NUM_TRAINED];
        for (acc, &v) in sum_sq.iter_mut().zip(row) {
            let x = f64::from(v);
            *acc += x * x;
        }
        sampled += 1;
        r += stride;
    }
    if sampled == 0 {
        return 1.0;
    }
    let mut rms: Vec<f32> = (0..NUM_TRAINED)
        .map(|c| ((sum_sq[c] / sampled as f64).sqrt() as f32) * scales[c])
        .filter(|&v| v > 0.0 && v.is_finite())
        .collect();
    if rms.is_empty() {
        return 1.0;
    }
    rms.sort_by(f32::total_cmp);
    rms[rms.len() / 2]
}

#[inline]
fn argmax(scores: &[f32; NUM_STATES]) -> usize {
    let mut best_c = 0usize;
    let mut best_v = scores[0];
    for (c, &v) in scores.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_c = c;
        }
    }
    best_c
}

#[inline]
fn top2(scores: &[f32; NUM_STATES]) -> (usize, f32, usize, f32) {
    let (mut c1, mut v1, mut c2, mut v2) = if scores[0] >= scores[1] {
        (0, scores[0], 1, scores[1])
    } else {
        (1, scores[1], 0, scores[0])
    };
    for (c, &v) in scores.iter().enumerate().skip(2) {
        if v > v1 {
            c2 = c1;
            v2 = v1;
            c1 = c;
            v1 = v;
        } else if v > v2 {
            c2 = c;
            v2 = v;
        }
    }
    (c1, v1, c2, v2)
}

/// Strength of the structural boundary immediately preceding an atom.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Boundary {
    None,
    Soft,
    Strong,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AtomKind {
    Trained,
    Cjk { n_han: u16, n_kana: u16 },
    DirectAlpha { lang: Lang, n_chars: u16 },
    Unsupported { n_chars: u16, is_hangul: bool },
}

#[derive(Clone, Debug)]
struct Atom {
    byte_start: usize,
    byte_end: usize,
    kind: AtomKind,
    script_class: CharBucket,
    boundary: Boundary,
    /// True when neutral tokens / hard punctuation / script changes separated
    /// this atom from the previous trained atom, breaking the word-bigram chain.
    bigram_break: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CharBucket {
    Latin,
    Cyrillic,
    Cjk,
    Devanagari,
    Arabic,
    Hangul,
    OtherAlpha,
}

#[inline]
fn state_matches_script(state: usize, script: CharBucket) -> bool {
    match script {
        CharBucket::Cyrillic => state < 21,
        CharBucket::Latin => (21..NUM_TRAINED).contains(&state),
        CharBucket::Cjk => state == Lang::Cmn.index() || state == Lang::Jpn.index(),
        CharBucket::Devanagari => state == Lang::Hin.index(),
        CharBucket::Arabic => state == Lang::Ara.index(),
        CharBucket::Hangul | CharBucket::OtherAlpha => state == STATE_UND,
    }
}

#[inline]
fn is_hangul(c: char) -> bool {
    matches!(
        c as u32,
        0x1100..=0x11FF | 0x3130..=0x318F | 0xA960..=0xA97F | 0xAC00..=0xD7AF | 0xD7B0..=0xD7FF
    )
}

#[inline]
fn char_bucket(c: char) -> Option<CharBucket> {
    if let Some(script) = char_script(c) {
        return Some(match script {
            Script::Latin => CharBucket::Latin,
            Script::Cyrillic => CharBucket::Cyrillic,
            Script::Han | Script::Kana => CharBucket::Cjk,
            Script::Devanagari => CharBucket::Devanagari,
            Script::Arabic => CharBucket::Arabic,
        });
    }
    if c.is_alphabetic() {
        if is_hangul(c) {
            Some(CharBucket::Hangul)
        } else {
            Some(CharBucket::OtherAlpha)
        }
    } else {
        None
    }
}

#[inline]
fn is_sentence_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…' | '。' | '！' | '？' | '؟' | '।')
}

#[inline]
fn is_hard_delimiter(c: char) -> bool {
    matches!(
        c,
        '"' | '«'
            | '»'
            | '“'
            | '”'
            | '„'
            | '‟'
            | '('
            | ')'
            | '['
            | ']'
            | '{'
            | '}'
            | '/'
            | '—'
            | '–'
            | ':'
            | ';'
            | '。'
            | '！'
            | '？'
            | '、'
            | '，'
            | '「'
            | '」'
            | '『'
            | '』'
            | '（'
            | '）'
            | '《'
            | '》'
    )
}

#[inline]
fn is_opener(c: char) -> bool {
    matches!(
        c,
        '«' | '“' | '„' | '(' | '[' | '{' | '「' | '『' | '（' | '《'
    )
}

#[inline]
fn is_closer(c: char) -> bool {
    matches!(
        c,
        '»' | '”' | '"' | '\'' | ')' | ']' | '}' | '」' | '』' | '）' | '》'
    )
}

fn boundary_of_non_alpha(s: &str) -> Boundary {
    let mut b = Boundary::None;
    for c in s.chars() {
        if c == '\n' || is_sentence_terminator(c) {
            return Boundary::Strong;
        }
        if is_hard_delimiter(c) {
            b = b.max(Boundary::Soft);
        }
    }
    b
}

/// Tokenize `text` into evidential word/CJK atoms carrying exact UTF-8 byte
/// offsets and preceding structural boundary strength.
///
/// Neutral tokens (URLs, emails, `@mentions`, ASCII numbers, pure punctuation)
/// emit no atoms so they cannot trigger false language switches, while still
/// propagating sentence/quote boundary flags onto the next atom.
fn tokenize_atoms(text: &str) -> Vec<Atom> {
    let mut atoms = Vec::with_capacity(text.len() / 6 + 4);
    let mut pending_boundary = Boundary::None;
    let mut pending_bigram_break = true;

    let bytes = text.as_bytes();
    let mut pos = 0usize;
    while pos < text.len() {
        // Scan whitespace between tokens, watching for newlines.
        let ws_start = pos;
        while pos < text.len() {
            let c = text[pos..].chars().next().unwrap();
            if !c.is_whitespace() {
                break;
            }
            if c == '\n' {
                pending_boundary = Boundary::Strong;
            }
            pos += c.len_utf8();
        }
        if pos >= text.len() {
            break;
        }
        let _ = ws_start;

        // Scan one whitespace-delimited raw token.
        let tok_start = pos;
        while pos < text.len() {
            let c = text[pos..].chars().next().unwrap();
            if c.is_whitespace() {
                break;
            }
            pos += c.len_utf8();
        }
        let tok_end = pos;
        let raw = &text[tok_start..tok_end];

        // Mirror `features.rs`: strip one leading `#` before classification.
        let (inner_offset, inner) = match raw.strip_prefix('#') {
            Some(rest) => (tok_start + 1, rest),
            None => (tok_start, raw),
        };
        if inner.is_empty() {
            continue;
        }

        // Canonicalized neutral classes (URL/email/mention) carry no language
        // evidence. For `WordClass::Num`, guard against footnote-annotated
        // words like `dites.1`, `peur,2`, `sortie!4` where digits appear only
        // after trailing sentence/clause punctuation — those are real words!
        match classify_word(inner) {
            WordClass::Url | WordClass::Email | WordClass::Mention => {
                pending_boundary = pending_boundary.max(boundary_of_non_alpha(inner));
                pending_bigram_break = true;
                continue;
            }
            WordClass::Num => {
                let core = inner.trim_end_matches(|c: char| !c.is_alphabetic());
                let trail = &inner[core.len()..];
                let is_footnote_word = !core.is_empty()
                    && !core.bytes().any(|b| b.is_ascii_digit())
                    && trail.chars().next().is_some_and(|c| !c.is_ascii_digit());
                if !is_footnote_word {
                    pending_boundary = pending_boundary.max(boundary_of_non_alpha(inner));
                    pending_bigram_break = true;
                    continue;
                }
                // Trailing footnote digits after punctuation (e.g. `dites.1`,
                // `peur,2`): fall through so the alphabetic word is kept and
                // the trailing `.1` / `,2` sets boundary flags cleanly.
            }
            WordClass::Word => {}
        }

        // Split `inner` on hard delimiters (quotes, brackets, CJK punctuation,
        // slashes, dashes, colons), keeping exact byte offsets.
        let mut sub_start = 0usize;
        for (rel, c) in inner.char_indices() {
            if is_hard_delimiter(c) {
                if rel > sub_start {
                    emit_subtoken(
                        inner_offset + sub_start,
                        &inner[sub_start..rel],
                        &mut atoms,
                        &mut pending_boundary,
                        &mut pending_bigram_break,
                    );
                }
                let delim_b = if is_sentence_terminator(c) {
                    Boundary::Strong
                } else {
                    Boundary::Soft
                };
                pending_boundary = pending_boundary.max(delim_b);
                pending_bigram_break = true;
                sub_start = rel + c.len_utf8();
            }
        }
        if sub_start < inner.len() {
            emit_subtoken(
                inner_offset + sub_start,
                &inner[sub_start..],
                &mut atoms,
                &mut pending_boundary,
                &mut pending_bigram_break,
            );
        }
        let _ = bytes;
    }

    atoms
}

/// Process one hard-delimiter-free subtoken: peel outer non-alphabetic chars
/// (updating `pending_boundary`), split internal script transitions, and chunk
/// space-less CJK runs into ~2-char pseudo-words.
fn emit_subtoken(
    base_offset: usize,
    sub: &str,
    atoms: &mut Vec<Atom>,
    pending_boundary: &mut Boundary,
    pending_bigram_break: &mut bool,
) {
    // Find first and last alphabetic character inside `sub`.
    let first_alpha = sub.char_indices().find(|&(_, c)| c.is_alphabetic());
    let Some((a_start, _)) = first_alpha else {
        *pending_boundary = (*pending_boundary).max(boundary_of_non_alpha(sub));
        return;
    };
    let (last_idx, last_c) = sub
        .char_indices()
        .rev()
        .find(|&(_, c)| c.is_alphabetic())
        .unwrap();
    let a_end = last_idx + last_c.len_utf8();

    // Leading non-alpha punctuation affects the boundary before this token.
    if a_start > 0 {
        *pending_boundary = (*pending_boundary).max(boundary_of_non_alpha(&sub[..a_start]));
    }

    // Walk `core = &sub[a_start..a_end]`, splitting when the script bucket
    // changes (while keeping internal apostrophes/hyphens/dots attached when
    // flanked by letters of the same script).
    let core = &sub[a_start..a_end];
    let mut run_start = 0usize;
    let mut run_end = 0usize;
    let mut cur_bucket: Option<CharBucket> = None;

    for (rel, c) in core.char_indices() {
        let Some(b) = char_bucket(c) else {
            // Internal connector (e.g. `'`, `’`, `-`, `.`): wait for next letter.
            continue;
        };
        match cur_bucket {
            None => {
                cur_bucket = Some(b);
                run_start = rel;
                run_end = rel + c.len_utf8();
            }
            Some(prev_b) if prev_b == b => {
                run_end = rel + c.len_utf8();
            }
            Some(prev_b) => {
                push_script_run(
                    base_offset + a_start + run_start,
                    &core[run_start..run_end],
                    prev_b,
                    atoms,
                    pending_boundary,
                    pending_bigram_break,
                );
                // Script change inside a single token is a clean boundary.
                *pending_boundary = (*pending_boundary).max(Boundary::Soft);
                *pending_bigram_break = true;
                cur_bucket = Some(b);
                run_start = rel;
                run_end = rel + c.len_utf8();
            }
        }
    }
    if let Some(b) = cur_bucket {
        push_script_run(
            base_offset + a_start + run_start,
            &core[run_start..run_end],
            b,
            atoms,
            pending_boundary,
            pending_bigram_break,
        );
    }

    // Trailing non-alpha punctuation (e.g. `.`, `,`, `?!`, `.1`) sets the
    // boundary for the NEXT atom.
    if a_end < sub.len() {
        let trail = &sub[a_end..];
        let tb = boundary_of_non_alpha(trail);
        if tb > Boundary::None {
            *pending_boundary = (*pending_boundary).max(tb);
            if tb == Boundary::Strong {
                *pending_bigram_break = true;
            }
        }
    }
}

fn push_script_run(
    byte_offset: usize,
    run: &str,
    bucket: CharBucket,
    atoms: &mut Vec<Atom>,
    pending_boundary: &mut Boundary,
    pending_bigram_break: &mut bool,
) {
    match bucket {
        CharBucket::Latin | CharBucket::Cyrillic => {
            atoms.push(Atom {
                byte_start: byte_offset,
                byte_end: byte_offset + run.len(),
                kind: AtomKind::Trained,
                script_class: bucket,
                boundary: *pending_boundary,
                bigram_break: *pending_bigram_break,
            });
            *pending_boundary = Boundary::None;
            *pending_bigram_break = false;
        }
        CharBucket::Cjk => {
            // Chunk space-less CJK runs into 2-char pseudo-words (folding an
            // odd trailing char into a 3-char final chunk so no 1-char tail
            // lingers).
            let char_offsets: Vec<(usize, char)> = run.char_indices().collect();
            let n = char_offsets.len();
            let mut idx = 0usize;
            while idx < n {
                let remaining = n - idx;
                let step = if remaining == 3 { 3 } else { remaining.min(2) };
                let s = char_offsets[idx].0;
                let e = if idx + step < n {
                    char_offsets[idx + step].0
                } else {
                    run.len()
                };
                let mut n_han = 0u16;
                let mut n_kana = 0u16;
                for &(_, c) in &char_offsets[idx..idx + step] {
                    match char_script(c) {
                        Some(Script::Kana) => n_kana += 1,
                        Some(Script::Han) => n_han += 1,
                        _ => {}
                    }
                }
                atoms.push(Atom {
                    byte_start: byte_offset + s,
                    byte_end: byte_offset + e,
                    kind: AtomKind::Cjk { n_han, n_kana },
                    script_class: CharBucket::Cjk,
                    boundary: *pending_boundary,
                    bigram_break: true,
                });
                *pending_boundary = Boundary::None;
                *pending_bigram_break = true;
                idx += step;
            }
        }
        CharBucket::Devanagari | CharBucket::Arabic => {
            let lang = if bucket == CharBucket::Devanagari {
                Lang::Hin
            } else {
                Lang::Ara
            };
            let n_chars = run
                .chars()
                .filter(|c| c.is_alphabetic())
                .count()
                .min(u16::MAX as usize) as u16;
            atoms.push(Atom {
                byte_start: byte_offset,
                byte_end: byte_offset + run.len(),
                kind: AtomKind::DirectAlpha { lang, n_chars },
                script_class: bucket,
                boundary: *pending_boundary,
                bigram_break: true,
            });
            *pending_boundary = Boundary::None;
            *pending_bigram_break = true;
        }
        CharBucket::Hangul | CharBucket::OtherAlpha => {
            let n_chars = run
                .chars()
                .filter(|c| c.is_alphabetic())
                .count()
                .min(u16::MAX as usize) as u16;
            atoms.push(Atom {
                byte_start: byte_offset,
                byte_end: byte_offset + run.len(),
                kind: AtomKind::Unsupported {
                    n_chars,
                    is_hangul: bucket == CharBucket::Hangul,
                },
                script_class: bucket,
                boundary: *pending_boundary,
                bigram_break: true,
            });
            *pending_boundary = Boundary::None;
            *pending_bigram_break = true;
        }
    }
}

/// Choose a clean UTF-8 byte boundary inside the neutral gap `text[prev_end..next_start]`
/// separating two adjacent spans of different languages.
fn choose_byte_cut(text: &str, prev_end: usize, next_start: usize) -> usize {
    if prev_end >= next_start {
        return prev_end;
    }
    let gap = &text[prev_end..next_start];

    // 1. Newline: keep each line/paragraph inside its own span (cut right
    //    after the last newline in the gap).
    if let Some(nl) = gap.rfind('\n') {
        return prev_end + nl + 1;
    }

    // 2. Opening quote/bracket immediately preceding `next_start` (with only
    //    other openers between it and `next_start`, or straight `"` before a
    //    word): cut right before it so `"This ..."` starts with the quote.
    let mut opener_cut = None;
    for (rel, c) in gap.char_indices().rev() {
        if is_opener(c)
            || (c == '"'
                && (rel == 0 || gap[..rel].ends_with(|p: char| p.is_whitespace() || p == ':')))
        {
            opener_cut = Some(prev_end + rel);
        } else {
            break;
        }
    }
    if let Some(cut) = opener_cut {
        return cut;
    }

    // 3. Otherwise advance past punctuation/closers (and attached footnote
    //    digits like `dites.1` or `peur,2`) directly attached to `prev_end`,
    //    stopping before any whitespace or trailing comma outside a quote.
    let mut cut = prev_end;
    let mut saw_punct = false;
    for (rel, c) in gap.char_indices() {
        if is_sentence_terminator(c) || is_closer(c) || (c == ',' && !saw_punct) {
            cut = prev_end + rel + c.len_utf8();
            saw_punct = true;
        } else if saw_punct && c.is_ascii_digit() {
            // Footnote number glued to sentence/clause punctuation (`dites.1`).
            cut = prev_end + rel + c.len_utf8();
        } else if c.is_whitespace() {
            if cut == prev_end {
                cut = prev_end + rel + c.len_utf8();
            } else {
                break;
            }
        } else {
            break;
        }
    }
    cut
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force O(M^2 * C) exact minimum-duration segmentation solver on
    /// arbitrary synthetic emissions, used to prove our O(M * C) DP recurrence
    /// produces the exact global optimum for every `L >= 1`.
    fn brute_force_viterbi(
        uni: &[[f32; NUM_STATES]],
        bi: &[[f32; NUM_STATES]],
        lams: &[f32],
        min_len: usize,
    ) -> (f32, Vec<(usize, usize, usize)>) {
        let m = uni.len();
        let l = min_len.max(1);
        let mut pref = vec![[0.0f32; NUM_STATES]; m + 1];
        for i in 0..m {
            for c in 0..NUM_STATES {
                pref[i + 1][c] = pref[i][c] + uni[i][c] + bi[i][c];
            }
        }
        let span_score =
            |s: usize, e: usize, c: usize| -> f32 { (pref[e][c] - pref[s][c]) - bi[s][c] };

        let mut dp = vec![[f32::NEG_INFINITY; NUM_STATES]; m + 1];
        let mut back = vec![[(0usize, NUM_STATES); NUM_STATES]; m + 1];
        for e in l..=m {
            for c in 0..NUM_STATES {
                // Single segment [0..e)
                dp[e][c] = span_score(0, e, c);
                back[e][c] = (0, NUM_STATES);
                // Or split at `s` with previous segment ending at `s` (s >= l)
                if e >= 2 * l {
                    for s in l..=(e - l) {
                        let sc = span_score(s, e, c) - lams[s];
                        for prev_c in 0..NUM_STATES {
                            if prev_c == c {
                                continue;
                            }
                            let cand = dp[s][prev_c] + sc;
                            if cand > dp[e][c] {
                                dp[e][c] = cand;
                                back[e][c] = (s, prev_c);
                            }
                        }
                    }
                }
            }
        }
        let best_c = argmax(&dp[m]);
        let best_v = dp[m][best_c];
        let mut segs = Vec::new();
        let mut e = m;
        let mut c = best_c;
        while e > 0 {
            let (s, prev_c) = back[e][c];
            segs.push((s, e, c));
            e = s;
            c = prev_c;
        }
        segs.reverse();
        (best_v, segs)
    }

    fn fast_viterbi_raw(
        uni: &[[f32; NUM_STATES]],
        bi: &[[f32; NUM_STATES]],
        lams: &[f32],
        min_len: usize,
    ) -> (f32, Vec<(usize, usize, usize)>) {
        let m = uni.len();
        let l = min_len.max(1);
        let mut pref = vec![[0.0f32; NUM_STATES]; m + 1];
        let ring_len = l + 1;
        let mut dp_ring = vec![[0.0f32; NUM_STATES]; ring_len];
        let mut back = vec![[BACK_STAY; NUM_STATES]; m];

        for i in 0..m {
            for c in 0..NUM_STATES {
                pref[i + 1][c] = pref[i][c] + uni[i][c] + bi[i][c];
            }
            let slot = i % ring_len;
            if i == 0 {
                dp_ring[slot] = uni[0];
            } else if i < 2 * l - 1 {
                let prev = dp_ring[(i - 1) % ring_len];
                for c in 0..NUM_STATES {
                    dp_ring[slot][c] = prev[c] + uni[i][c] + bi[i][c];
                }
            } else {
                let prev = dp_ring[(i - 1) % ring_len];
                let sw_idx = i - l;
                let seg_start = sw_idx + 1;
                let sw_dp = dp_ring[sw_idx % ring_len];
                let (b1c, b1v, b2c, b2v) = top2(&sw_dp);
                let lam = lams[seg_start];
                for c in 0..NUM_STATES {
                    let stay = prev[c] + uni[i][c] + bi[i][c];
                    let seg = (pref[i + 1][c] - pref[seg_start][c]) - bi[seg_start][c];
                    let (oc, ov) = if c == b1c { (b2c, b2v) } else { (b1c, b1v) };
                    let sw = ov - lam + seg;
                    if stay >= sw {
                        dp_ring[slot][c] = stay;
                        back[i][c] = BACK_STAY;
                    } else {
                        dp_ring[slot][c] = sw;
                        back[i][c] = oc as u8;
                    }
                }
            }
        }
        let last = &dp_ring[(m - 1) % ring_len];
        let mut c = argmax(last);
        let best_v = last[c];
        let mut segs = Vec::new();
        let mut seg_end = m;
        let mut i = m - 1;
        loop {
            let b = back[i][c];
            if b == BACK_STAY {
                if i == 0 {
                    segs.push((0, seg_end, c));
                    break;
                }
                i -= 1;
            } else {
                let seg_start = i + 1 - l;
                segs.push((seg_start, seg_end, c));
                seg_end = seg_start;
                i = seg_start - 1;
                c = b as usize;
            }
        }
        segs.reverse();
        (best_v, segs)
    }

    #[test]
    fn fast_min_duration_dp_matches_brute_force() {
        // Deterministic LCG synthetic emissions with varying switch penalties.
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((rng >> 33) as i32) % 200 - 100) as f32 / 10.0
        };
        for min_len in [1usize, 2, 3, 4] {
            for m in [min_len, 2 * min_len, 2 * min_len + 1, 15, 22] {
                let mut uni = vec![[0.0f32; NUM_STATES]; m];
                let mut bi = vec![[0.0f32; NUM_STATES]; m];
                let mut lams = vec![0.0f32; m];
                for i in 0..m {
                    // Plant strong alternating preferences so real switches happen.
                    let hot = if (i / 5) % 2 == 0 { 0 } else { 21 };
                    for c in 0..NUM_STATES {
                        uni[i][c] = next_f() + if c == hot { 15.0 } else { 0.0 };
                        bi[i][c] = if i == 0 { 0.0 } else { next_f() * 0.2 };
                    }
                    lams[i] = 12.0 + (i % 3) as f32 * 4.0;
                }
                let (bf_v, bf_s) = brute_force_viterbi(&uni, &bi, &lams, min_len);
                let (fast_v, fast_s) = fast_viterbi_raw(&uni, &bi, &lams, min_len);
                assert!(
                    (bf_v - fast_v).abs() < 1e-3,
                    "score mismatch L={min_len} M={m}: bf={bf_v} fast={fast_v}"
                );
                assert_eq!(bf_s, fast_s, "segments mismatch L={min_len} M={m}");
            }
        }
    }

    #[test]
    fn atomizer_strips_outer_punctuation_and_splits_scripts() {
        let s = "Он сказал: \"This is not going to work at all\", и вышел. слово北京是中国的首都!";
        let atoms = tokenize_atoms(s);
        let texts: Vec<&str> = atoms.iter().map(|a| &s[a.byte_start..a.byte_end]).collect();
        assert_eq!(
            texts,
            vec![
                "Он",
                "сказал",
                "This",
                "is",
                "not",
                "going",
                "to",
                "work",
                "at",
                "all",
                "и",
                "вышел",
                "слово",
                "北京",
                "是中",
                "国的",
                "首都"
            ]
        );
        // Opening quote before "This" marks a Soft boundary.
        assert_eq!(atoms[2].boundary, Boundary::Soft);
        // Sentence terminator '.' before "слово" marks a Strong boundary.
        assert_eq!(atoms[12].boundary, Boundary::Strong);
    }

    #[test]
    fn atomizer_keeps_internal_apostrophes_and_ignores_urls() {
        let s = "Я открыл https://example.com/hello-world и @nick_2026: «l’homme n’êtes don't»!";
        let atoms = tokenize_atoms(s);
        let texts: Vec<&str> = atoms.iter().map(|a| &s[a.byte_start..a.byte_end]).collect();
        assert_eq!(
            texts,
            vec!["Я", "открыл", "и", "l’homme", "n’êtes", "don't"]
        );
    }

    #[test]
    fn spans_partition_input_contiguously_and_handle_direct_scripts() {
        let tmp = tempfile::tempdir().unwrap();
        crate::model::test_support::write_test_model(tmp.path());
        let det = MultiLangDetector::load(tmp.path()).unwrap();

        assert!(det.detect_spans("").is_empty());

        let punct = "12345 !!!";
        let spans = det.detect_spans(punct);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].range(), 0..punct.len());
        assert_eq!(spans[0].detection.lang, None);

        // Mixed direct scripts: Chinese quote followed by Japanese quote
        // (Kana beats Han) and Arabic quote, plus a stray single kana absorbed.
        let mixed = "北京是中国的首都非常美丽。\n東京駅へ行くのが好きですか。\nمرحبا بالعالم الجميل اليوم يا صديقي.";
        let spans = det.detect_spans(mixed);
        assert_eq!(spans.first().unwrap().start, 0);
        assert_eq!(spans.last().unwrap().end, mixed.len());
        for w in spans.windows(2) {
            assert_eq!(w[0].end, w[1].start);
            assert_ne!(w[0].detection.lang, w[1].detection.lang);
        }
        let langs: Vec<Option<Lang>> = spans.iter().map(|s| s.detection.lang).collect();
        assert_eq!(
            langs,
            vec![Some(Lang::Cmn), Some(Lang::Jpn), Some(Lang::Ara)]
        );

        // Unsupported alphabetic script (Greek) separated cleanly from Arabic,
        // while a lone Greek symbol `α` stays absorbed.
        let with_greek = "مرحبا بالعالم الجميل α اليوم.\nΚαλημέρα φίλε μου πώς είσαι σήμερα;";
        let spans = det.detect_spans(with_greek);
        let langs: Vec<Option<Lang>> = spans.iter().map(|s| s.detection.lang).collect();
        assert_eq!(langs, vec![Some(Lang::Ara), None]);
        let summary = summarize_spans(with_greek, &spans);
        assert_eq!(summary.len(), 2);
        let total_share: f32 = summary.iter().map(|s| s.share).sum();
        assert!((total_share - 1.0).abs() < 1e-5);
    }

    #[test]
    fn atomizer_keeps_footnote_words_and_drops_numbers() {
        let s = "comme vous dites.1 Ну, 2020 3.5.2 COVID19 peur,2 садитесь!";
        let atoms = tokenize_atoms(s);
        let texts: Vec<&str> = atoms.iter().map(|a| &s[a.byte_start..a.byte_end]).collect();
        assert_eq!(
            texts,
            vec!["comme", "vous", "dites", "Ну", "peur", "садитесь"]
        );
        // `.1` after `dites` propagates a Strong sentence boundary to `Ну`.
        assert_eq!(atoms[3].boundary, Boundary::Strong);
    }

    #[test]
    fn presets_order_conservatism_and_round_trip() {
        let cons = MultiLangPreset::Conservative.config();
        let bal = MultiLangPreset::Balanced.config();
        let sens = MultiLangPreset::Sensitive.config();

        assert_eq!(MultiLangConfig::default(), bal);
        assert_eq!(MultiLangConfig::from(MultiLangPreset::Conservative), cons);
        assert_eq!(MultiLangConfig::from(MultiLangPreset::Balanced), bal);
        assert_eq!(MultiLangConfig::from(MultiLangPreset::Sensitive), sens);
        assert!(cons.switch_penalty > bal.switch_penalty);
        assert!(bal.switch_penalty > sens.switch_penalty);
        assert_eq!(
            bal.with_min_words(5)
                .with_switch_penalty(4.0)
                .with_boundary_discount(0.7)
                .with_script_change_discount(0.5),
            MultiLangConfig {
                min_words: 5,
                switch_penalty: 4.0,
                boundary_discount: 0.7,
                script_change_discount: 0.5,
            }
        );
    }

    #[test]
    fn single_kana_does_not_hijack_chinese_or_arabic() {
        let tmp = tempfile::tempdir().unwrap();
        crate::model::test_support::write_test_model(tmp.path());
        let det = MultiLangDetector::load(tmp.path()).unwrap();

        let text = "مرحبا بالعالم الجميل اليوم يا صديقي の شكرا جزيلا لك على المساعدة.";
        let spans = det.detect_spans(text);
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].detection.lang, Some(Lang::Ara));
    }
}
