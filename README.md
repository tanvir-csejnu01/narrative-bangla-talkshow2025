# LLM-Enhanced Prototype Learning for Semantic Risk Analysis of Bangla Political Talk-Show Videos

Reproducibility repository for manuscript 7510407 (submitted to *Engineering Reports*).
All numbers in the revised manuscript (Tables 2–4, Section 5.6) come from the scripts in this repository.

Raw video files are **not** included, for copyright reasons. Only transcripts and derived outputs are shared. The dataset is available from the corresponding author on reasonable request, subject to the copyright and terms of the platforms from which the clips were circulated.

## Repository layout

| Location | What it is |
|---|---|
| `scripts/corrected_scoring.py` | Corrected scoring: fixed anchors, renormalised prototypes, softmax score `R` in [1, 11], argmax primary rule, dev-only thresholds, majority + TF–IDF baselines |
| `scripts/train_prototypes.py` | Prototype-training ablation (margin loss, Eq. 8): trains only the three prototype vectors, encoder frozen |
| `scripts/make_figures.py` | Figure-generation script — run it to regenerate Figures 4.7–4.12, 4.15 and the confusion matrix from the CSVs |
| `data/` | All data files (see the data dictionary below) |

## Data dictionary

### `data/fixed_anchors.json` — anchor sentences used to build the prototypes

JSON with four top-level keys: `provenance`, `semantic_anchors`, `sentiment_anchors`, `counts`. The `provenance` note records that the sentences were reconstructed from cell 1 of the original notebook by splitting the concatenated strings on sentence terminators, with no rewording. `semantic_anchors` holds the risk anchors — `safe` (10 Bangla sentences), `borderline` (10), `harmful` (11). `sentiment_anchors` holds `positive` (10), `neutral` (9), `negative` (12). These are the fixed anchors: the original notebook's missing commas had collapsed each risk list to 3 glued-together strings.

### `data/rescored_1023.csv` — all 1,023 segments, rescored with the corrected rule (1,023 rows × 38 columns)

One row per video segment. The first columns come from the shared dataset: `Video_filename`, `Duration_seconds`, `Word_count`, `Char_length`, `transcript` (raw ASR transcript), `Processed_text` (cleaned transcript used for scoring), `Transcription_accuracy: %`, `Processed_accuracy_percentage`, and the topic/theme columns (`topic_polarity`, `topic_category`, `auto_theme_keywords_tfidf`, `auto_theme_keywords_keybert`). The corrected scoring adds: `sim_safe`, `sim_borderline`, `sim_harmful` (cosine similarity of the segment to each renormalised prototype), `prob_safe`, `prob_borderline`, `prob_harmful` (softmax probabilities, τ_p = 0.1), `semantic_score_fixed` (the continuous risk score R in [1, 11]; duplicated as `risk_score`), `semantic_label_argmax` (the primary predicted label), `sentiment_score_fixed` (sim_pos − sim_neg), `sim_pos`, `sim_neg`. The columns `semantic_score`, `semantic_label`, `sentiment_score`, `sentiment_label` and `weighted_sum_sim_score` are the **old** outputs (weighted sum of raw similarities on the collapsed anchors, with thresholds computed on all rows); they are kept only for comparison and must not be used as results.

### `data/test_predictions.csv` — the held-out test set with predictions (100 rows × 37 columns)

The 100 test segments (stratified split, seed 42; 31 Safe, 49 Borderline, 20 Harmful by human label). It carries the same source and corrected-score columns as `rescored_1023.csv`, plus the evaluation columns: `Human Check` and `Human Check.1` (the human labels exactly as written in the source file, including the spelling `negetive`), `human_label` (the cleaned human risk label), `pred_argmax` (primary rule), `pred_percentile` (percentile rule, sensitivity check only) and `pred_sentiment`.

### `data/human_labels.csv` — human labels for the labelled segments (1,023 rows × 3 columns)

Columns: `row` (row number in the canonical 1,023-row file), `human_label` (Safe / Borderline / Harmful), `human_sentiment` (positive / neutral / negative). Only the first 200 rows have a risk label (63 Safe, 97 Borderline, 40 Harmful) and only the first 100 have a sentiment label (38 positive, 35 neutral, 27 negative after fixing the `negetive` spelling); all other rows are empty. This is a plain-text export of the two label columns of the Human Check file; the `.xlsx` itself is not in this repository.

### `data/metrics.json` — results of the corrected scoring run

Settings and results in one file: the split (`stratified`, dev n = 100 / test n = 100, seed 42), the score definition, the development-only thresholds (`thresholds_dev`: semantic q35 = 5.496, q75 = 5.654; sentiment q30 = −0.00792, q70 = 0.00115), `tau_p` = 0.1, `weights` (1, 5, 11), the majority baseline (accuracy 0.49) and the TF–IDF logistic-regression baseline, the proposed argmax results (accuracy 0.28, macro-F1 0.22) and percentile results (0.35 / 0.30), and the sentiment results on the 100 human-labelled segments (accuracy 0.73, macro-F1 0.73).

### `data/metrics_train_main_split.json` — prototype training on the main split

Trained-vs-untrained prototype results on the exact test set of `test_predictions.csv`: development margin loss (1.86 → 1.13), untrained anchor-mean prototypes (accuracy 0.28, macro-F1 0.22) and trained prototypes (accuracy 0.53, macro-F1 0.41), each with per-class precision, recall and F1.

### `data/metrics_train.json` — prototype training on a second split (robustness check)

The same training run on a second stratified split, to check the improvement is not a split artefact: untrained accuracy 0.31, trained accuracy 0.50. Use `metrics_train_main_split.json` for the numbers reported in the manuscript.

## Requirements

- Python 3.12
- PyTorch (CPU is enough), `sentence-transformers`, `scikit-learn`, `openpyxl`, `pandas`, `numpy`, `matplotlib`

## How to reproduce the results

```bash
# 1. Put the two dataset files in this folder, with exactly these names:
#    LLM e5 Learge Model Integration.csv
#    Human Check Untitled_final dataset.xlsx

# 2. Corrected scoring (about 30 minutes on CPU the first time: it downloads
#    intfloat/multilingual-e5-large and encodes 1,023 segments)
python scripts/corrected_scoring.py
# -> writes data/rescored_1023.csv, data/test_predictions.csv, data/metrics.json

# 3. Prototype-training ablation (embeddings are cached to embeddings_cache.npz,
#    so a re-run takes seconds after the first encoding)
python scripts/train_prototypes.py
# -> writes data/metrics_train.json

# 4. Figures
python scripts/make_figures.py
```

## Settings (frozen, reported in the manuscript)

- Encoder: `intfloat/multilingual-e5-large`
- Risk weights: $(w_S, w_B, w_H) = (1, 5, 11)$; prediction temperature $\tau_p = 0.1$
- Development thresholds (dev only): $q_1 = 5.50$, $q_2 = 5.65$ for $R$; sentiment $q_{30} = -0.00792$, $q_{70} = 0.00115$
- Split: development $n = 100$ / test $n = 100$, stratified, seed 42
- Prototype training: margin $m = 0.10$, temperature $\tau = 0.10$, Adam learning rate $0.005$, 100 epochs, encoder frozen, dev labels only

## Results (test set, n = 100)

| Method | Accuracy | Macro-F1 |
|---|---|---|
| Untrained prototypes (anchor means), argmax | 0.28 | 0.22 |
| Untrained prototypes, percentile rule | 0.35 | 0.30 |
| Trained prototypes (margin loss) | 0.53 | 0.41 |
| Majority baseline | 0.49 | — |
| TF–IDF logistic regression | 0.52 | 0.41 |

Mean risk score $R$ by human label (n = 200): Safe 5.54, Borderline 5.58, Harmful 5.54.
Sentiment accuracy on 100 human-labelled segments: 0.73 (macro-F1 0.73).
Correlation between $R$ and the sentiment score: $r = -0.70$.

## Authors

Fayjur Rahman Manik, Tanvir Ahammad (corresponding author, tanvir@cse.jnu.ac.bd), Md. Mahmudul Hasan.
