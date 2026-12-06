# LLM-Enhanced Prototype Learning for Semantic Risk Analysis of Bangla Political Talk-Show Videos

Reproducibility repository for manuscript 7510407 (submitted to *Engineering Reports*).
All numbers in the revised manuscript (Tables 2–4, Section 5.6) come from the scripts in this repository.

## What is in this repository

| File | What it is |
|---|---|
| `scripts/corrected_scoring.py` | Corrected scoring: fixed anchors, renormalised prototypes, softmax score `R` in [1, 11], argmax primary rule, dev-only thresholds, majority + TF–IDF baselines |
| `scripts/train_prototypes.py` | Prototype-training ablation (margin loss, Eq. 8): trains only the three prototype vectors, encoder frozen |
| `fixed_anchors.json` | Fixed anchor sentences: semantic Safe 10 / Borderline 10 / Harmful 11; sentiment Positive 10 / Neutral 9 / Negative 12 |
| `data/rescored_1023.csv` | All 1,023 segments rescored with the corrected rule |
| `data/test_predictions.csv` | The held-out test set (n = 100) with predictions |
| `data/human_labels.csv` | Human labels for the 200 labelled segments (plain-text export of the two label columns of the Human Check file; the .xlsx itself is not in this repo) |
| `data/metrics.json` | Corrected scoring results |
| `data/metrics_train_main_split.json` | Trained-vs-untrained prototype results |
| `scripts/make_figures.py` | Figure-generation script — run it to regenerate Figures 4.7–4.12, 4.15 and the confusion matrix from the CSVs |
| 

Raw video files are **not** included, for copyright reasons. Only transcripts and derived outputs are shared. The dataset is available from the corresponding author on reasonable request, subject to the copyright and terms of the platforms from which the clips were circulated.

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
