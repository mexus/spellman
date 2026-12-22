//! Comprehensive accuracy and throughput benchmark for [`MultiLangDetector`].
//!
//! Evaluates the zero-retrain additive-logit Viterbi detector on:
//! 1. Monolingual false-split resistance (13 Tatoeba languages + full 2k-row
//!    literary Russian + 2.6k wild Russian tweets + 2.7k COSMUS Russian posts)
//! 2. Loanword rejection (1-word and 2-word foreign insertions + long compounds)
//! 3. Embedded quotation detection across lengths (3w..sentence) and pair types
//!    (cross-script, direct-script CJK/Arabic/Hindi, same-script close pairs)
//! 4. Full language-change detection (`A -> B`) and boundary error in chars
//! 5. Out-of-inventory insertions (Italian/Polish/Dutch uncertainty + Greek/Korean `und`)
//! 6. Real-world literary code-switching & throughput on the full 6.2 MB
//!    *War and Peace* (`tests/voyna-i-mir.md`), single-thread & multi-core
//! 7. Parameter sweep over `(min_words, switch_penalty, boundary_discount)`
//!
//! Usage:
//!   cargo run --release --example bench_multi -- --model <model_dir> [--sweep]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Parser;
use rayon::prelude::*;
use spellman_detector::{
    Lang, LanguageSpan, Model, MultiLangConfig, MultiLangDetector, MultiLangPreset, SingleDetector,
    summarize_spans,
};

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum PresetArg {
    Conservative,
    Balanced,
    Sensitive,
}

impl From<PresetArg> for MultiLangPreset {
    fn from(p: PresetArg) -> Self {
        match p {
            PresetArg::Conservative => MultiLangPreset::Conservative,
            PresetArg::Balanced => MultiLangPreset::Balanced,
            PresetArg::Sensitive => MultiLangPreset::Sensitive,
        }
    }
}

#[derive(Parser)]
struct Args {
    /// Local model directory (model.json + model.safetensors).
    #[arg(long)]
    model: PathBuf,
    /// Root of the spellman repository (for `train/*.tsv` and `tests/voyna-i-mir.md`).
    #[arg(long, default_value = ".")]
    root: PathBuf,
    /// Sensitivity preset (overridden by explicit flags when given).
    #[arg(long, value_enum, default_value = "balanced")]
    preset: PresetArg,
    /// Minimum span length in word-equivalents.
    #[arg(long)]
    min_words: Option<usize>,
    /// Dimensionless switch penalty multiplier.
    #[arg(long)]
    switch_penalty: Option<f32>,
    /// Boundary discount multiplier.
    #[arg(long)]
    boundary_discount: Option<f32>,
    /// Cross-script transition discount multiplier.
    #[arg(long)]
    script_change_discount: Option<f32>,
    /// Also evaluate all three named presets (`conservative`, `balanced`, `sensitive`).
    #[arg(long)]
    presets: bool,
    /// Also run a parameter grid sweep across suites 1-4.
    #[arg(long)]
    sweep: bool,
    /// Also time SingleDetector on voyna paragraphs for throughput comparison.
    #[arg(long)]
    compare_single: bool,
}

fn load_tsv_by_lang(path: &Path) -> HashMap<Lang, Vec<String>> {
    let content = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let mut map: HashMap<Lang, Vec<String>> = HashMap::new();
    for line in content.lines() {
        let Some((code, text)) = line.split_once('\t') else {
            continue;
        };
        if let Ok(lang) = code.trim().parse::<Lang>() {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                map.entry(lang).or_default().push(trimmed.to_string());
            }
        }
    }
    map
}

fn load_tsv_texts(path: &Path) -> Vec<String> {
    let content = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    content
        .lines()
        .filter_map(|line| line.split_once('\t').map(|(_, t)| t.trim().to_string()))
        .filter(|t| !t.is_empty())
        .collect()
}

/// Take the first `n_words` whitespace words from a pool of sentences starting at `cursor`.
fn take_words(pool: &[String], cursor: &mut usize, n_words: usize) -> String {
    let mut words: Vec<&str> = Vec::with_capacity(n_words);
    while words.len() < n_words {
        let s = &pool[*cursor % pool.len()];
        *cursor += 1;
        for w in s.split_whitespace() {
            words.push(w);
            if words.len() == n_words {
                break;
            }
        }
    }
    words.join(" ")
}

/// Compute char-level F1 between a ground-truth byte interval `[gt_s, gt_e)`
/// and all predicted spans labeled `target_lang`.
fn span_char_f1(
    text: &str,
    gt_s: usize,
    gt_e: usize,
    spans: &[LanguageSpan],
    target_lang: Option<Lang>,
) -> (bool, f64) {
    let gt_chars = text[gt_s..gt_e].chars().count();
    let mut pred_chars = 0usize;
    let mut overlap_chars = 0usize;
    let mut hit = false;
    for sp in spans {
        if sp.detection.lang != target_lang {
            continue;
        }
        pred_chars += text[sp.start..sp.end].chars().count();
        let ov_s = sp.start.max(gt_s);
        let ov_e = sp.end.min(gt_e);
        if ov_s < ov_e {
            let ov = text[ov_s..ov_e].chars().count();
            if ov > 0 {
                hit = true;
                overlap_chars += ov;
            }
        }
    }
    if pred_chars == 0 || gt_chars == 0 || overlap_chars == 0 {
        return (false, 0.0);
    }
    let p = overlap_chars as f64 / pred_chars as f64;
    let r = overlap_chars as f64 / gt_chars as f64;
    (hit, 2.0 * p * r / (p + r))
}

struct SuiteStats {
    mono_false_splits: usize,
    mono_char_acc: f64,
    loan_1w_absorbed: f64,
    loan_2w_absorbed: f64,
    cross_3w_hit: f64,
    cross_3w_f1: f64,
    cross_5w_hit: f64,
    cross_5w_f1: f64,
    cross_10w_hit: f64,
    cross_10w_f1: f64,
    same_5w_hit: f64,
    same_5w_f1: f64,
    same_10w_hit: f64,
    same_10w_f1: f64,
    direct_hit: f64,
    switch_cross_exact: f64,
    switch_same_exact: f64,
    switch_med_err_chars: usize,
}

fn eval_core_suites(
    det: &MultiLangDetector,
    config: &MultiLangConfig,
    tatoeba: &HashMap<Lang, Vec<String>>,
    lit_rus: &[String],
    tweets_rus: &[String],
    cosmus_rus: &[String],
    verbose: bool,
) -> SuiteStats {
    // ---------------------------------------------------------------------
    // Suite 1: Monolingual false-split resistance
    // ---------------------------------------------------------------------
    if verbose {
        println!("\n=== Suite 1: Monolingual False-Split Resistance ===");
    }
    let mono_langs = [
        Lang::Rus,
        Lang::Ukr,
        Lang::Bel,
        Lang::Bul,
        Lang::Mkd,
        Lang::Srp,
        Lang::Kaz,
        Lang::Tat,
        Lang::Eng,
        Lang::Spa,
        Lang::Fra,
        Lang::Por,
        Lang::Deu,
    ];
    let mut mono_false_splits = 0usize;
    let mut mono_ok_chars = 0usize;
    let mut mono_tot_chars = 0usize;

    let mut run_mono = |label: &str, gold: Lang, doc: &str| {
        let spans = det.detect_spans_with_config(doc, config);
        let summary = summarize_spans(doc, &spans);
        let gold_share = summary
            .iter()
            .find(|s| s.lang == Some(gold))
            .map(|s| s.share)
            .unwrap_or(0.0);
        let tot_c = doc.chars().count();
        let ok_c = spans
            .iter()
            .filter(|s| s.detection.lang == Some(gold))
            .map(|s| doc[s.start..s.end].chars().count())
            .sum::<usize>();
        mono_ok_chars += ok_c;
        mono_tot_chars += tot_c;
        let extra = spans.len().saturating_sub(1);
        mono_false_splits += extra;
        if verbose {
            let non_gold: Vec<String> = spans
                .iter()
                .filter(|s| s.detection.lang != Some(gold))
                .take(3)
                .map(|s| {
                    let snip: String = doc[s.start..s.end].chars().take(30).collect();
                    format!(
                        "{}({:?})",
                        s.detection.lang.map(Lang::code).unwrap_or("und"),
                        snip
                    )
                })
                .collect();
            println!(
                "  {label:20}: {:5}w  spans={:<3} gold_share={:5.2}%  non_gold={non_gold:?}",
                doc.split_whitespace().count(),
                spans.len(),
                gold_share * 100.0
            );
        }
    };

    for &lang in &mono_langs {
        if let Some(sents) = tatoeba.get(&lang) {
            let doc = sents
                .iter()
                .take(200)
                .cloned()
                .collect::<Vec<_>>()
                .join(" ");
            run_mono(&format!("tatoeba/{}", lang.code()), lang, &doc);
        }
    }
    let lit_doc = lit_rus.join(" ");
    run_mono("lit_rus (2k sents)", Lang::Rus, &lit_doc);
    let tweets_doc = tweets_rus.join("\n");
    run_mono("rusentitweet (2.6k)", Lang::Rus, &tweets_doc);
    let cosmus_doc = cosmus_rus.join("\n");
    run_mono("cosmus_rus (2.7k)", Lang::Rus, &cosmus_doc);

    // ---------------------------------------------------------------------
    // Suite 2: Loanword rejection (1-word and 2-word insertions inside Russian)
    // ---------------------------------------------------------------------
    if verbose {
        println!("\n=== Suite 2: Loanword Rejection (Single & Pair Foreign Words in Russian) ===");
    }
    let loans_1w = [
        "pull",
        "Kubernetes",
        "GitHub",
        "internationalization",
        "Donaudampfschifffahrtsgesellschaft",
        "Rechtsschutzversicherungsgesellschaften",
        "rendez-vous",
        "Schadenfreude",
        "обіцяють",
        "猫",
        "東京",
        "こんにちは",
        "https://github.com/rust-lang/rust/issues/12345",
        "@english_username_2026",
    ];
    let loans_2w = [
        "pull request",
        "machine learning",
        "open source",
        "code review",
        "bon appétit",
        "status quo",
        "deep learning",
        "best practices",
        "feature flag",
        "hot reload",
        "добрий день",
        "veloz murciélago",
    ];

    let mut l1_ok = 0usize;
    let mut l1_tot = 0usize;
    let mut cursor = 0usize;
    for (idx, &loan) in loans_1w.iter().enumerate() {
        for _ in 0..5 {
            let pre = take_words(lit_rus, &mut cursor, 15);
            let post = take_words(lit_rus, &mut cursor, 15);
            let doc = format!("{pre} {loan} {post}");
            let spans = det.detect_spans_with_config(&doc, config);
            let absorbed = spans.len() == 1 && spans[0].detection.lang == Some(Lang::Rus);
            l1_ok += usize::from(absorbed);
            l1_tot += 1;
            if verbose && !absorbed && idx < loans_1w.len() {
                println!(
                    "  [1w LEAK] loan={loan:?} -> {:?}",
                    spans
                        .iter()
                        .map(|s| (s.detection.lang, &doc[s.start..s.end]))
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    let mut l2_ok = 0usize;
    let mut l2_tot = 0usize;
    for &loan in &loans_2w {
        for _ in 0..5 {
            let pre = take_words(lit_rus, &mut cursor, 15);
            let post = take_words(lit_rus, &mut cursor, 15);
            let doc = format!("{pre} {loan} {post}");
            let spans = det.detect_spans_with_config(&doc, config);
            let absorbed = spans.len() == 1 && spans[0].detection.lang == Some(Lang::Rus);
            l2_ok += usize::from(absorbed);
            l2_tot += 1;
            if verbose && !absorbed {
                println!(
                    "  [2w LEAK] loan={loan:?} -> {:?}",
                    spans
                        .iter()
                        .map(|s| (s.detection.lang, &doc[s.start..s.end]))
                        .collect::<Vec<_>>()
                );
            }
        }
    }
    if verbose {
        println!(
            "  1-word loanwords absorbed: {l1_ok}/{l1_tot} ({:.1}%)",
            100.0 * l1_ok as f64 / l1_tot as f64
        );
        println!(
            "  2-word loanwords absorbed: {l2_ok}/{l2_tot} ({:.1}%)",
            100.0 * l2_ok as f64 / l2_tot as f64
        );
    }

    // ---------------------------------------------------------------------
    // Suite 3: Embedded quotation detection (length ladder + pair groups)
    // ---------------------------------------------------------------------
    let cross_pairs = [
        (Lang::Rus, Lang::Eng),
        (Lang::Rus, Lang::Fra),
        (Lang::Rus, Lang::Deu),
        (Lang::Eng, Lang::Rus),
        (Lang::Fra, Lang::Rus),
    ];
    let same_pairs = [
        (Lang::Rus, Lang::Ukr),
        (Lang::Rus, Lang::Bel),
        (Lang::Rus, Lang::Bul),
        (Lang::Bul, Lang::Mkd),
        (Lang::Kaz, Lang::Kir),
        (Lang::Eng, Lang::Fra),
        (Lang::Eng, Lang::Deu),
        (Lang::Spa, Lang::Por),
    ];

    let eval_splices = |pairs: &[(Lang, Lang)],
                        ins_words: usize,
                        n_per_pair: usize,
                        quoted: bool|
     -> (f64, f64, f64) {
        let mut hits = 0usize;
        let mut f1_sum = 0.0f64;
        let mut spurious = 0usize;
        let mut total = 0usize;
        let mut cur_a = 17usize;
        let mut cur_b = 53usize;
        for &(la, lb) in pairs {
            let pool_a = &tatoeba[&la];
            let pool_b = &tatoeba[&lb];
            for _ in 0..n_per_pair {
                let pre = take_words(pool_a, &mut cur_a, 25);
                let ins = take_words(pool_b, &mut cur_b, ins_words);
                let post = take_words(pool_a, &mut cur_a, 25);
                let (doc, gt_s, gt_e) = if quoted {
                    let prefix = format!("{pre} \"");
                    let s = prefix.len();
                    let full = format!("{prefix}{ins}\" {post}");
                    (full, s, s + ins.len())
                } else {
                    let prefix = format!("{pre} ");
                    let s = prefix.len();
                    let full = format!("{prefix}{ins} {post}");
                    (full, s, s + ins.len())
                };
                let spans = det.detect_spans_with_config(&doc, config);
                let (hit, f1) = span_char_f1(&doc, gt_s, gt_e, &spans, Some(lb));
                hits += usize::from(hit);
                f1_sum += f1;
                if spans
                    .iter()
                    .any(|sp| sp.detection.lang != Some(la) && sp.detection.lang != Some(lb))
                {
                    spurious += 1;
                }
                total += 1;
            }
        }
        (
            100.0 * hits as f64 / total as f64,
            100.0 * f1_sum / total as f64,
            100.0 * spurious as f64 / total as f64,
        )
    };

    if verbose {
        println!(
            "\n=== Suite 3: Embedded Quotation Detection (Recall / Char-F1 / Spurious-Lang%) ==="
        );
        println!("  Cross-script (rus+eng/fra/deu, eng/fra+rus), 30 docs/pair:");
    }
    let mut cross_res = HashMap::new();
    for &w in &[3usize, 4, 5, 7, 10, 15] {
        let (hit, f1, sp) = eval_splices(&cross_pairs, w, 30, true);
        cross_res.insert(w, (hit, f1));
        if verbose {
            let (hit_u, f1_u, _) = eval_splices(&cross_pairs, w, 30, false);
            println!(
                "    {:2}w quoted: hit={:5.1}%  char-F1={:5.1}%  spurious={:4.1}%  | unquoted: hit={:5.1}%  F1={:5.1}%",
                w, hit, f1, sp, hit_u, f1_u
            );
        }
    }

    if verbose {
        println!(
            "  Same-script close pairs (rus+ukr/bel/bul, bul+mkd, kaz+kir, eng+fra/deu, spa+por), 25 docs/pair:"
        );
    }
    let mut same_res = HashMap::new();
    for &w in &[3usize, 4, 5, 7, 10, 15] {
        let (hit, f1, sp) = eval_splices(&same_pairs, w, 25, true);
        same_res.insert(w, (hit, f1));
        if verbose {
            let (hit_u, f1_u, _) = eval_splices(&same_pairs, w, 25, false);
            println!(
                "    {:2}w quoted: hit={:5.1}%  char-F1={:5.1}%  spurious={:4.1}%  | unquoted: hit={:5.1}%  F1={:5.1}%",
                w, hit, f1, sp, hit_u, f1_u
            );
        }
    }

    // Direct-script quotes embedded in Russian (Chinese, Japanese, Arabic, Hindi)
    let direct_quotes: Vec<(Lang, &str)> = vec![
        (Lang::Cmn, "北京是中国的首都"),
        (Lang::Cmn, "快速棕色狐狸跳过了懒狗"),
        (Lang::Cmn, "今天天气很好我们去公园散步吧"),
        (Lang::Jpn, "こんにちは世界"),
        (Lang::Jpn, "東京駅へ行くのが好きですか"),
        (Lang::Jpn, "今日はとても良い天気ですね"),
        (Lang::Ara, "مرحبا بالعالم الجميل اليوم"),
        (Lang::Ara, "اللغة العربية جميلة وغنية جدا بالتاريخ"),
        (Lang::Hin, "नमस्ते दुनिया आज का दिन बहुत अच्छा है"),
        (Lang::Hin, "भारत एक विशाल और विविध देश है"),
    ];
    let mut d_hits = 0usize;
    let mut d_f1 = 0.0f64;
    let mut d_tot = 0usize;
    for &(lang, q) in &direct_quotes {
        for _ in 0..5 {
            let pre = take_words(lit_rus, &mut cursor, 20);
            let post = take_words(lit_rus, &mut cursor, 20);
            let prefix = format!("{pre} «");
            let gt_s = prefix.len();
            let doc = format!("{prefix}{q}» {post}");
            let spans = det.detect_spans_with_config(&doc, config);
            let (hit, f1) = span_char_f1(&doc, gt_s, gt_s + q.len(), &spans, Some(lang));
            d_hits += usize::from(hit);
            d_f1 += f1;
            d_tot += 1;
        }
    }
    let direct_hit = 100.0 * d_hits as f64 / d_tot as f64;
    let direct_f1 = 100.0 * d_f1 / d_tot as f64;
    if verbose {
        println!(
            "  Direct-script quotes in Russian (cmn/jpn/ara/hin): hit={direct_hit:5.1}%  char-F1={direct_f1:5.1}%"
        );
    }

    // ---------------------------------------------------------------------
    // Suite 4: Full language switch (`A -> B`)
    // ---------------------------------------------------------------------
    let eval_switches = |pairs: &[(Lang, Lang)], n_per_pair: usize| -> (f64, Vec<usize>) {
        let mut exact = 0usize;
        let mut total = 0usize;
        let mut errs = Vec::new();
        let mut cur_a = 101usize;
        let mut cur_b = 211usize;
        for &(la, lb) in pairs {
            let pool_a = &tatoeba[&la];
            let pool_b = &tatoeba[&lb];
            for _ in 0..n_per_pair {
                let part_a = take_words(pool_a, &mut cur_a, 30);
                let part_b = take_words(pool_b, &mut cur_b, 30);
                let doc = format!("{part_a}. {part_b}.");
                let gt_cut = part_a.len() + 2;
                let spans = det.detect_spans_with_config(&doc, config);
                if spans.len() == 2
                    && spans[0].detection.lang == Some(la)
                    && spans[1].detection.lang == Some(lb)
                {
                    exact += 1;
                    let pred_cut = spans[0].end;
                    let lo = pred_cut.min(gt_cut);
                    let hi = pred_cut.max(gt_cut);
                    errs.push(doc[lo..hi].chars().count());
                }
                total += 1;
            }
        }
        (100.0 * exact as f64 / total as f64, errs)
    };

    let (sw_cross, mut errs_all) = eval_switches(&cross_pairs, 30);
    let (sw_same, errs_same) = eval_switches(&same_pairs, 25);
    errs_all.extend(errs_same);
    errs_all.sort_unstable();
    let med_err = errs_all.get(errs_all.len() / 2).copied().unwrap_or(0);
    let p90_err = errs_all.get(errs_all.len() * 9 / 10).copied().unwrap_or(0);
    if verbose {
        println!("\n=== Suite 4: Full Language Change (A -> B, 30w + 30w) ===");
        println!("  Cross-script exact [A, B]: {sw_cross:5.1}%");
        println!("  Same-script  exact [A, B]: {sw_same:5.1}%");
        println!("  Boundary error (when exact): median={med_err} chars, p90={p90_err} chars");
    }

    SuiteStats {
        mono_false_splits,
        mono_char_acc: 100.0 * mono_ok_chars as f64 / mono_tot_chars.max(1) as f64,
        loan_1w_absorbed: 100.0 * l1_ok as f64 / l1_tot as f64,
        loan_2w_absorbed: 100.0 * l2_ok as f64 / l2_tot as f64,
        cross_3w_hit: cross_res[&3].0,
        cross_3w_f1: cross_res[&3].1,
        cross_5w_hit: cross_res[&5].0,
        cross_5w_f1: cross_res[&5].1,
        cross_10w_hit: cross_res[&10].0,
        cross_10w_f1: cross_res[&10].1,
        same_5w_hit: same_res[&5].0,
        same_5w_f1: same_res[&5].1,
        same_10w_hit: same_res[&10].0,
        same_10w_f1: same_res[&10].1,
        direct_hit,
        switch_cross_exact: sw_cross,
        switch_same_exact: sw_same,
        switch_med_err_chars: med_err,
    }
}

fn eval_oov_and_edge_cases(det: &MultiLangDetector, config: &MultiLangConfig) {
    println!("\n=== Suite 5: Out-of-Inventory & Edge Cases ===");
    let cases = [
        (
            "rus + Italian quote",
            "Мы долго гуляли по Риму и наконец зашли в маленькое кафе. \"Buongiorno, vorrei un caffè e un cornetto per favore, grazie mille.\" Официант сразу улыбнулся и принес заказ.",
        ),
        (
            "rus + Polish quote",
            "На вокзале в Варшаве он обратился к прохожему с вопросом: \"Dzień dobry, czy mógłby pan powiedzieć jak dojść do dworca głównego?\" Прохожий подробно объяснил дорогу.",
        ),
        (
            "rus + Greek quote",
            "В Афинах нас встретил старый знакомый словами: «Καλημέρα φίλε μου, πώς είσαι σήμερα; Χαίρομαι πολύ που σε βλέπω!» После этого мы отправились ужинать у моря.",
        ),
        (
            "rus + Korean quote",
            "На конференции в Сеуле докладчик начал свое выступление так: \"안녕하세요 여러분, 오늘 이 자리에 참석해 주셔서 정말 감사합니다.\" Зал встретил его аплодисментами.",
        ),
        (
            "rus + lone Greek math α",
            "Пусть коэффициент α определяет скорость сходимости алгоритма на каждом шаге оптимизации, а параметр β задает регуляризацию весов.",
        ),
        (
            "rus + no-space CJK",
            "В документе встретилась фраза北京是中国的首都非常美丽без пробелов, после чего текст снова продолжился по-русски.",
        ),
    ];
    for (name, text) in cases {
        let spans = det.detect_spans_with_config(text, config);
        let desc: Vec<String> = spans
            .iter()
            .map(|s| {
                let snip: String = text[s.start..s.end].trim().chars().take(36).collect();
                let unc = if s.detection.is_uncertain { "?" } else { "" };
                format!(
                    "[{} {:.2}{unc}: {:?}]",
                    s.detection.lang.map(Lang::code).unwrap_or("und"),
                    s.detection.confidence,
                    snip
                )
            })
            .collect();
        println!("  {name:24}: {}", desc.join(" "));
    }
}

fn eval_voyna(
    model: &Model,
    det: &MultiLangDetector,
    config: &MultiLangConfig,
    voyna_path: &Path,
    compare_single: bool,
) {
    println!("\n=== Suite 6: War and Peace (tests/voyna-i-mir.md) ===");
    let md = std::fs::read_to_string(voyna_path).expect("read voyna-i-mir.md");
    let mb = md.len() as f64 / (1024.0 * 1024.0);

    // 1. Whole 6.2 MB book as ONE single document!
    let t0 = Instant::now();
    let full_spans = det.detect_spans_with_config(&md, config);
    let dt_full = t0.elapsed();
    let summary = summarize_spans(&md, &full_spans);
    println!(
        "  Whole book as 1 document ({:.2} MB, {} words): {} spans in {:.3?} ({:.1} MB/s single-thread)",
        mb,
        md.split_whitespace().count(),
        full_spans.len(),
        dt_full,
        mb / dt_full.as_secs_f64()
    );
    for sh in summary.iter().take(8) {
        println!(
            "    {:>4}: {:6.2}%  ({:5} spans, {:7} bytes)",
            sh.lang.map(Lang::code).unwrap_or("und"),
            sh.share * 100.0,
            sh.span_count,
            sh.bytes
        );
    }

    // 2. Paragraph-by-paragraph throughput (single-thread vs rayon multi-core)
    let paras: Vec<&str> = md
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    let para_bytes: usize = paras.iter().map(|p| p.len()).sum();
    let para_mb = para_bytes as f64 / (1024.0 * 1024.0);

    let t1 = Instant::now();
    let st_spans: usize = paras
        .iter()
        .map(|p| det.detect_spans_with_config(p, config).len())
        .sum();
    let dt_st = t1.elapsed();

    let t2 = Instant::now();
    let mt_spans: usize = paras
        .par_iter()
        .map(|p| det.detect_spans_with_config(p, config).len())
        .sum();
    let dt_mt = t2.elapsed();
    assert_eq!(st_spans, mt_spans);

    println!(
        "  Paragraphs ({} paras, {:.2} MB, {} total spans):",
        paras.len(),
        para_mb,
        st_spans
    );
    println!(
        "    MultiLang single-thread: {:.3?} ({:.1} MB/s, {:.1} µs/para)",
        dt_st,
        para_mb / dt_st.as_secs_f64(),
        dt_st.as_micros() as f64 / paras.len() as f64
    );
    println!(
        "    MultiLang rayon ({}T):    {:.3?} ({:.1} MB/s, {:.1} µs/para)",
        rayon::current_num_threads(),
        dt_mt,
        para_mb / dt_mt.as_secs_f64(),
        dt_mt.as_micros() as f64 / paras.len() as f64
    );

    if compare_single {
        let mut single = SingleDetector::from_model(model, 1024).expect("SingleDetector");
        let ts = Instant::now();
        let mut ok = 0usize;
        for p in &paras {
            if single.detect(p).expect("detect").lang.is_some() {
                ok += 1;
            }
        }
        let dt_s = ts.elapsed();
        println!(
            "    SingleDetector (1T, B=1): {:.3?} ({:.1} MB/s, {:.1} µs/para, detected={ok})",
            dt_s,
            para_mb / dt_s.as_secs_f64(),
            dt_s.as_micros() as f64 / paras.len() as f64
        );
    }

    // 3. Spot-check the famous opening paragraph of War and Peace (line 64)
    if let Some(opening) = md.lines().nth(63) {
        println!("\n  Spot-check — War and Peace opening paragraph:");
        let spans = det.detect_spans_with_config(opening, config);
        for sp in &spans {
            println!(
                "    {:>3} (conf={:.2}{}): {:?}",
                sp.detection.lang.map(Lang::code).unwrap_or("und"),
                sp.detection.confidence,
                if sp.detection.is_uncertain { "?" } else { "" },
                &opening[sp.start..sp.end]
            );
        }
    }
}

fn main() {
    let args = Args::parse();
    let t_load = Instant::now();
    let model = Model::load(&args.model).expect("load Model");
    let det = MultiLangDetector::from_model(&model);
    println!(
        "Loaded Model + MultiLangDetector from {} in {:.2?} (token_scale={:.3}, word_scale={:.1})",
        args.model.display(),
        t_load.elapsed(),
        det.token_scale(),
        25.0 * det.token_scale()
    );

    let mut config = MultiLangPreset::from(args.preset).config();
    if let Some(v) = args.min_words {
        config = config.with_min_words(v);
    }
    if let Some(v) = args.switch_penalty {
        config = config.with_switch_penalty(v);
    }
    if let Some(v) = args.boundary_discount {
        config = config.with_boundary_discount(v);
    }
    if let Some(v) = args.script_change_discount {
        config = config.with_script_change_discount(v);
    }
    println!("Config ({:?}): {config:?}", args.preset);

    let tatoeba = load_tsv_by_lang(&args.root.join("train/tatoeba_eval.tsv"));
    let lit_rus = load_tsv_texts(&args.root.join("train/lit_rus_eval.tsv"));
    let tweets_rus = load_tsv_texts(&args.root.join("train/rusentitweet_eval_v2.tsv"));
    let cosmus_rus = load_tsv_texts(&args.root.join("train/cosmus_rus_eval_v2.tsv"));

    let _stats = eval_core_suites(
        &det,
        &config,
        &tatoeba,
        &lit_rus,
        &tweets_rus,
        &cosmus_rus,
        true,
    );
    eval_oov_and_edge_cases(&det, &config);
    eval_voyna(
        &model,
        &det,
        &config,
        &args.root.join("tests/voyna-i-mir.md"),
        args.compare_single,
    );

    if args.presets {
        println!("\n=== Named Presets Comparison ===");
        println!(
            "  {:>12} | {:>6} {:>6} | {:>5} {:>5} | {:>11} {:>11} {:>11} | {:>11} {:>11} | {:>5} | {:>5} {:>5} {:>4}",
            "preset",
            "mSplit",
            "mChar%",
            "1w%",
            "2w%",
            "X3w hit/F1",
            "X5w hit/F1",
            "X10 hit/F1",
            "S5w hit/F1",
            "S10 hit/F1",
            "dir%",
            "swX%",
            "swS%",
            "err"
        );
        for (name, preset) in [
            ("conservative", MultiLangPreset::Conservative),
            ("balanced", MultiLangPreset::Balanced),
            ("sensitive", MultiLangPreset::Sensitive),
        ] {
            let s = eval_core_suites(
                &det,
                &preset.config(),
                &tatoeba,
                &lit_rus,
                &tweets_rus,
                &cosmus_rus,
                false,
            );
            println!(
                "  {:>12} | {:>6} {:>5.2}% | {:>5.1} {:>5.1} | {:>5.1}/{:<5.1} {:>5.1}/{:<5.1} {:>5.1}/{:<5.1} | {:>5.1}/{:<5.1} {:>5.1}/{:<5.1} | {:>5.1} | {:>5.1} {:>5.1} {:>3}c",
                name,
                s.mono_false_splits,
                s.mono_char_acc,
                s.loan_1w_absorbed,
                s.loan_2w_absorbed,
                s.cross_3w_hit,
                s.cross_3w_f1,
                s.cross_5w_hit,
                s.cross_5w_f1,
                s.cross_10w_hit,
                s.cross_10w_f1,
                s.same_5w_hit,
                s.same_5w_f1,
                s.same_10w_hit,
                s.same_10w_f1,
                s.direct_hit,
                s.switch_cross_exact,
                s.switch_same_exact,
                s.switch_med_err_chars
            );
        }
    }

    if args.sweep {
        println!("\n=== Suite 7: Parameter Sensitivity Sweep ===");
        println!(
            "  {:>4} {:>5} {:>4} {:>4} | {:>6} {:>6} | {:>5} {:>5} | {:>11} {:>11} {:>11} | {:>11} {:>11} | {:>5} | {:>5} {:>5} {:>4}",
            "minW",
            "pen",
            "disc",
            "xScr",
            "mSplit",
            "mChar%",
            "1w%",
            "2w%",
            "X3w hit/F1",
            "X5w hit/F1",
            "X10 hit/F1",
            "S5w hit/F1",
            "S10 hit/F1",
            "dir%",
            "swX%",
            "swS%",
            "err"
        );
        for &min_words in &[3usize] {
            for &pen in &[2.0f32, 2.3, 2.5, 3.0] {
                for &xscr in &[0.35f32, 0.45, 0.60, 1.0] {
                    let cfg = MultiLangConfig {
                        min_words,
                        switch_penalty: pen,
                        boundary_discount: 0.65,
                        script_change_discount: xscr,
                    };
                    let s = eval_core_suites(
                        &det,
                        &cfg,
                        &tatoeba,
                        &lit_rus,
                        &tweets_rus,
                        &cosmus_rus,
                        false,
                    );
                    println!(
                        "  {:>4} {:>5.1} {:>4.2} {:>4.2} | {:>6} {:>5.2}% | {:>5.1} {:>5.1} | {:>5.1}/{:<5.1} {:>5.1}/{:<5.1} {:>5.1}/{:<5.1} | {:>5.1}/{:<5.1} {:>5.1}/{:<5.1} | {:>5.1} | {:>5.1} {:>5.1} {:>3}c",
                        min_words,
                        pen,
                        0.65f32,
                        xscr,
                        s.mono_false_splits,
                        s.mono_char_acc,
                        s.loan_1w_absorbed,
                        s.loan_2w_absorbed,
                        s.cross_3w_hit,
                        s.cross_3w_f1,
                        s.cross_5w_hit,
                        s.cross_5w_f1,
                        s.cross_10w_hit,
                        s.cross_10w_f1,
                        s.same_5w_hit,
                        s.same_5w_f1,
                        s.same_10w_hit,
                        s.same_10w_f1,
                        s.direct_hit,
                        s.switch_cross_exact,
                        s.switch_same_exact,
                        s.switch_med_err_chars
                    );
                }
            }
        }
    }
}
