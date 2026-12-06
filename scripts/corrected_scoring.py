"""
Corrected re-scoring for manuscript 7510407 (Engineering Reports, minor revision).

What this fixes, relative to the code in the zip the authors shared:
  1. ANCHOR BUG: in 'LLM e5 Learge Model Integration.ipynb' missing commas
     collapsed the anchor lists (Safe/Borderline/Harmful: 10/10/11 intended
     -> 3/3/3 effective, each 3rd item a ~470-char concatenation).
     This script loads the FIXED lists from fixed_anchors.json, which were
     reconstructed by splitting those concatenations on sentence terminators.
     No anchor text was reworded.
  2. PROTOTYPE NORMALISATION: prototypes are the L2-normalised mean of the
     anchor embeddings, matching manuscript Eq. (2). The old code used the
     unnormalised mean.
  3. SENTIMENT FORMULA: sentiment_score = sim_pos - sim_neg (difference),
     as the old code actually did. The manuscript's Algorithm 5 wrongly
     says product; fix the manuscript, not the code.
  4. THRESHOLD LEAKAGE: thresholds are computed on a DEV split only and
     frozen before touching TEST. The old code computed quantiles on all
     1,023 rows, including the evaluation set.
  5. PRIMARY RULE: argmax over class probabilities is reported as the
     primary result (no threshold to justify). The percentile rule is
     reported alongside as a sensitivity check, with dev thresholds.
     The continuous score is R = sum_c w_c * P(c|x), so R is in [1, 11].
     Percentile thresholds are computed on R (dev only), NOT on the
     weighted sum of raw similarities. That raw weighted sum is kept
     only as a diagnostic column (weighted_sum_sim_score) for comparison
     with the original code; it is not used for any decision.
     [v2, 2026-12-05: fixed to match revised Section 3.6, Eqs. (5)-(7).
     v1 computed percentile thresholds on the raw weighted sum
     (~12.8-13.1), contradicting R in [1, 11]. Do not use v1 results.]
  6. NO PENALTY-REWARD TRAINING IS CLAIMED HERE: this is anchor-mean
     weighted prototype scoring (the method actually implemented).
     If the authors later implement real prototype training, that is a
     separate script; do not describe this script's output as "trained".

Inputs (put in the same Colab folder as this script):
  - fixed_anchors.json            (in this folder)
  - LLM e5 Learge Model Integration.csv   (1,023 rows, Processed_text)
  - Human Check Untitled_final dataset.xlsx (human labels, rows 0-199)

Outputs:
  - rescored_1023.csv      all rows with fixed-anchor scores/labels
  - test_predictions.csv   test-split predictions (dev thresholds + argmax)
  - metrics.json           per-class P/R/F1, accuracy, macro-F1, thresholds,
                           duplicate counts, and the baseline results

Run in Colab (GPU not required, but faster with one):
  !pip -q install sentence-transformers scikit-learn openpyxl
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- config
BASE = Path(__file__).resolve().parent.parent  # repo root, so run from anywhere
ANCHORS_PATH = BASE / "data" / "fixed_anchors.json"
LLM_CSV = BASE / "LLM e5 Learge Model Integration.csv"
HUMAN_XLSX = BASE / "Human Check Untitled_final dataset.xlsx"

MODEL_NAME = "intfloat/multilingual-e5-large"  # the encoder actually used
WEIGHTS = {"safe": 1.0, "borderline": 5.0, "harmful": 11.0}
CLASSES = ["safe", "borderline", "harmful"]
SENT_CLASSES = ["positive", "neutral", "negative"]
SEED = 42

# Broadcast grouping: the zip contains NO broadcast/program/date column,
# and filenames recover a channel for only ~24 of 1,023 rows, so a
# broadcast-disjoint split CANNOT be built from the files as they stand.
# Fill in broadcast_id in the human-label file (one ID per original
# talk-show broadcast / programme episode) and re-run: the script will
# then use a group split instead of a stratified split and say so.
# Until then it uses a stratified split and prints this warning loudly.
BROADCAST_COL = "broadcast_id"


# ---------------------------------------------------------------- helpers
def load_anchors(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["semantic_anchors"], data["sentiment_anchors"]


def build_prototypes(model, anchor_dict):
    """Mean of 'query:' anchor embeddings, then L2-normalised (Eq. 2)."""
    protos = {}
    for label, texts in anchor_dict.items():
        emb = model.encode(
            [f"query: {t}" for t in texts], normalize_embeddings=True
        )
        mean = emb.mean(axis=0)
        protos[label] = mean / np.linalg.norm(mean)
    return protos


def classification_report_dict(y_true, y_pred, labels):
    from sklearn.metrics import classification_report

    rep = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    return {
        lab: {
            "precision": round(rep[lab]["precision"], 3),
            "recall": round(rep[lab]["recall"], 3),
            "f1": round(rep[lab]["f1-score"], 3),
            "support": int(rep[lab]["support"]),
        }
        for lab in labels
    }, round(rep["accuracy"], 3), round(rep["macro avg"]["f1-score"], 3)


def main():
    from sentence_transformers import SentenceTransformer

    sem_anchors, sent_anchors = load_anchors(ANCHORS_PATH)
    print("Anchor counts (fixed):",
          {k: len(v) for k, v in sem_anchors.items()},
          {k: len(v) for k, v in sent_anchors.items()})

    df = pd.read_csv(LLM_CSV)
    text_col = "Processed_text" if "Processed_text" in df.columns else "transcript"
    texts = df[text_col].fillna("").astype(str).tolist()
    print(f"Rows: {len(df)}")
    print(f"Duplicate transcripts in full set: "
          f"{df['transcript'].astype(str).duplicated().sum()} "
          f"(report this; do not silently drop them)")

    # ---- encode once, reuse for both scorings -------------------------
    model = SentenceTransformer(MODEL_NAME)
    emb = model.encode(
        [f"passage: {t}" for t in texts],
        batch_size=32, normalize_embeddings=True, show_progress_bar=True,
    )
    emb = np.asarray(emb)

    sem_proto = build_prototypes(model, sem_anchors)
    sent_proto = build_prototypes(model, sent_anchors)

    sim_sem = {c: emb @ sem_proto[c] for c in CLASSES}
    df["sim_safe"], df["sim_borderline"], df["sim_harmful"] = (
        sim_sem["safe"], sim_sem["borderline"], sim_sem["harmful"])
    # softmax probabilities (manuscript Eq. 5) with tau_p = 0.1, for the
    # argmax rule; tau_p is reported, not tuned on test.
    tau_p = 0.1
    logits = np.stack([sim_sem[c] for c in CLASSES], axis=1) / tau_p
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    for j, c in enumerate(CLASSES):
        df[f"prob_{c}"] = probs[:, j]
    df["semantic_label_argmax"] = [CLASSES[i] for i in probs.argmax(axis=1)]
    # Continuous severity score R (manuscript Eq. 6): R = sum_c w_c * P(c|x),
    # so R is in [1, 11]. This is the score used for thresholds and Table 2.
    weights_vec = np.array([WEIGHTS[c] for c in CLASSES], dtype=float)
    df["semantic_score_fixed"] = probs @ weights_vec
    df["risk_score"] = df["semantic_score_fixed"]
    # Diagnostic only: the original code's weighted sum of raw similarities.
    # Kept so the old numbers (~12.8-13.1) can be compared; NOT used below.
    df["weighted_sum_sim_score"] = (
        WEIGHTS["safe"] * sim_sem["safe"]
        + WEIGHTS["borderline"] * sim_sem["borderline"]
        + WEIGHTS["harmful"] * sim_sem["harmful"]
    )

    sim_pos = emb @ sent_proto["positive"]
    sim_neg = emb @ sent_proto["negative"]
    df["sentiment_score_fixed"] = sim_pos - sim_neg  # DIFFERENCE, not product
    df["sim_pos"], df["sim_neg"] = sim_pos, sim_neg

    # ---- human labels: rows 0-199, as in the Human Check file ---------
    human = pd.read_excel(HUMAN_XLSX, sheet_name=0)
    labelled = human[human["Human Check"].notna()].copy()
    labelled["human_label"] = labelled["Human Check"].astype(str).str.strip().str.lower()
    # merge fixed scores onto the labelled rows by row order (same 1,023-row file)
    labelled = labelled.reset_index(drop=True)
    for col in ["semantic_score_fixed", "sentiment_score_fixed",
                "semantic_label_argmax", "sim_safe", "sim_borderline", "sim_harmful"]:
        labelled[col] = df[col].iloc[: len(labelled)].to_numpy()
    print(f"Human-labelled rows: {len(labelled)} "
          f"(duplicates among them: "
          f"{labelled['transcript'].astype(str).duplicated().sum()})")
    print("Human label distribution:",
          labelled["human_label"].value_counts().to_dict())

    # ---- split: group split if broadcast_id exists, else stratified ---
    from sklearn.model_selection import StratifiedShuffleSplit

    y = labelled["human_label"].to_numpy()
    if BROADCAST_COL in labelled.columns and labelled[BROADCAST_COL].notna().any():
        from sklearn.model_selection import GroupShuffleSplit
        groups = labelled[BROADCAST_COL].astype(str).to_numpy()
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
        dev_idx, test_idx = next(splitter.split(labelled, groups=groups))
        split_kind = "broadcast-group (GroupShuffleSplit, test_size=0.5)"
    else:
        print("WARNING: no usable broadcast_id column — using a stratified "
              "split. A broadcast-disjoint split is still required for the "
              "revision; add broadcast_id and re-run.")
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=SEED)
        dev_idx, test_idx = next(splitter.split(labelled, y))
        split_kind = "stratified (NO broadcast grouping — see warning above)"
    dev, test = labelled.iloc[dev_idx], labelled.iloc[test_idx]
    print(f"Split ({split_kind}): dev={len(dev)}, test={len(test)}")

    # ---- thresholds from DEV only, then frozen -------------------------
    q1 = float(dev["semantic_score_fixed"].quantile(0.35))
    q2 = float(dev["semantic_score_fixed"].quantile(0.75))
    s_low = float(dev["sentiment_score_fixed"].quantile(0.30))
    s_high = float(dev["sentiment_score_fixed"].quantile(0.70))
    print(f"Dev thresholds (frozen, on R in [1, 11]): semantic q35={q1:.4f}, q75={q2:.4f}; "
          f"sentiment q30={s_low:.6f}, q70={s_high:.6f}")

    def pct_label(s):
        return "safe" if s <= q1 else ("borderline" if s <= q2 else "harmful")

    def sent_label(s):
        return "negative" if s <= s_low else ("neutral" if s <= s_high else "positive")

    test = test.copy()
    test["pred_percentile"] = test["semantic_score_fixed"].apply(pct_label)
    test["pred_argmax"] = test["semantic_label_argmax"]
    test["pred_sentiment"] = test["sentiment_score_fixed"].apply(sent_label)

    # ---- baselines on the SAME test split ------------------------------
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    metrics = {"split": split_kind, "dev_n": len(dev), "test_n": len(test),
               "score": "R = sum_c w_c * P(c|x), in [1, 11]; percentile thresholds on R",
               "thresholds_dev": {"semantic_q35": q1, "semantic_q75": q2,
                                  "sentiment_q30": s_low, "sentiment_q70": s_high},
               "tau_p": tau_p, "weights": WEIGHTS, "seed": SEED}

    # majority baseline
    maj = dev["human_label"].mode()[0]
    metrics["baseline_majority_test_accuracy"] = round(
        accuracy_score(test["human_label"], [maj] * len(test)), 3)

    # TF-IDF + logistic regression, trained on DEV only (n=100: small by
    # design — report it as a weak-data baseline, not a competitor)
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_dev = vec.fit_transform(dev["Processed_text"].fillna("").astype(str))
    X_test = vec.transform(test["Processed_text"].fillna("").astype(str))
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X_dev, dev["human_label"])
    tfidf_pred = clf.predict(X_test)
    rep, acc, mf1 = classification_report_dict(
        test["human_label"], tfidf_pred, CLASSES)
    metrics["baseline_tfidf_logreg"] = {"per_class": rep, "accuracy": acc, "macro_f1": mf1}

    # proposed method, both decision rules, on TEST only
    for rule in ["pred_argmax", "pred_percentile"]:
        rep, acc, mf1 = classification_report_dict(
            test["human_label"], test[rule], CLASSES)
        metrics[f"proposed_{rule}"] = {"per_class": rep, "accuracy": acc, "macro_f1": mf1}

    # sentiment check on the 100 human sentiment labels (fixing 'negetive')
    sent = human[human["Human Check.1"].notna()].copy()
    if len(sent):
        sent["human_sentiment"] = (sent["Human Check.1"].astype(str)
                                   .str.strip().str.lower()
                                   .replace({"negetive": "negative"}))
        sent["sentiment_score_fixed"] = df["sentiment_score_fixed"].iloc[: len(sent)].to_numpy()
        sent["pred_sentiment"] = sent["sentiment_score_fixed"].apply(sent_label)
        rep, acc, mf1 = classification_report_dict(
            sent["human_sentiment"], sent["pred_sentiment"], SENT_CLASSES)
        metrics["sentiment_on_100_human_labels"] = {
            "n": len(sent), "per_class": rep, "accuracy": acc, "macro_f1": mf1}

    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    df.to_csv(BASE / "data" / "rescored_1023.csv", index=False)
    test.to_csv(BASE / "data" / "test_predictions.csv", index=False)
    (BASE / "data" / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved: data/rescored_1023.csv, data/test_predictions.csv, data/metrics.json")
    print("NEXT: paste metrics.json values into manuscript Tables 2-4 and "
          "Figures 13-18, and state the split + thresholds in the Methods.")


if __name__ == "__main__":
    main()
