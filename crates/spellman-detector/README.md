# spellman-detector

Cyrillic-optimized language detection: 30 classes covering the G10 world
languages plus ~20 Cyrillic-script languages, built to beat existing
detectors on closely-related Cyrillic pairs (ru/be/uk, bg/mk/sr, kk/ky/tt/ba)
in wild, short, real internet text — at whichlang-class CPU speed.

Hashed char n-grams feed a folded fastText-style linear model whose scoring
is expressed as a svod JIT plan (pure table lookups after the algebraic
fold `P = E·W` — no embedding gathers, no matmul).

```rust
use spellman_detector::{
    BulkDetector, Model, MultiLangConfig, MultiLangDetector, MultiLangPreset, SingleDetector,
    summarize_spans,
};

// One document at a time — B=1 is baked into the plan (static kernels).
let mut single = SingleDetector::from_hub(1024)?;
let d = single.detect("Съешь ещё этих мягких французских булок")?;

// Bulk batches — constant K, fixed batch, rayon featurization written
// zero-copy straight into the plan's input buffer.
let mut bulk = BulkDetector::from_hub(1024, 4096)?;
let results = bulk.detect_batch(&["Привет", "Hello"])?;

// Multi-language documents — zero-retrain additive-logit Viterbi segmentation
// over the same model (ignores single foreign words, detects quotes and
// language changes). `MultiLangDetector` is immutable and `Sync`.
let multi = MultiLangDetector::from_hub()?;
let text = "Он сказал: \"This is not going to work at all\", и вышел.";
let spans = multi.detect_spans(text); // uses MultiLangPreset::Balanced
let shares = summarize_spans(text, &spans);

// Tune sensitivity via presets (`Conservative`, `Balanced`, `Sensitive`) or
// custom config:
let strict = multi.detect_spans_with_preset(text, MultiLangPreset::Conservative);
let custom = multi.detect_spans_with_config(
    text,
    &MultiLangConfig::sensitive().with_min_words(4),
);

// Share one local disk load across single/bulk and multi-language detectors:
let model = Model::load("path/to/model".as_ref())?;
let mut single = SingleDetector::from_model(&model, 1024)?;
let multi = MultiLangDetector::from_model(&model);
```

The language inventory is re-exported — always use `spellman_detector::Lang`
rather than a separate `spellman-language` dependency.

Full design, benchmarks and the training pipeline: the
[spellman repository](https://github.com/npatsakula/spellman).

Add it with `cargo add spellman-detector`. Inference runs through the
[svod](https://github.com/npatsakula/svod) JIT, whose default C backend
needs `clang` on `PATH` at run time.
