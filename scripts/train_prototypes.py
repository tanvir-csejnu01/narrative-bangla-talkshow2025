# Trainable-prototype ablation for manuscript 7510407, Section 3.6 Eq. 8.
#
# What it does
#   1. Encodes the 1,023 segments and the fixed anchors ONCE with
#      intfloat/multilingual-e5-large and caches the embeddings to
#      embeddings_cache.npz, so a re-run does not pay the ~30 min
#      encoding cost again.
#   2. Trains ONLY the three prototype vectors with the margin loss
#      (Eq. 8, m = 0.10, tau = 0.10, Adam lr 0.005, 100 epochs,
#      full-batch on the DEV set only, encoder frozen), initialised
#      from the anchor means.
#   3. Evaluates untrained (anchor-mean) vs trained prototypes on the
#      SAME held-out test set (dev = 100 / test = 100, stratified,
#      seed 42) and writes metrics_train.json.
#
# What it does NOT do: it never trains on the test set, never selects
# thresholds on the test set, and never touches the encoder weights.
# The logistic-regression check on the saved similarities (dev-trained,
# test accuracy 0.58, macro-F1 0.49) suggests the similarities contain
# signal a learned weighting can use; this script tests whether the
# paper's own margin-loss prototype training recovers that signal.
# If trained accuracy is not above the untrained 0.28, report that too.
#
# Run from ~/workspace/audit-talkshow/revision with the venv:
#   ~/workspace/audit-talkshow/venv/bin/python train_prototypes.py
# Smoke-test the training loop without the model (synthetic embeddings):
#   ~/workspace/audit-talkshow/venv/bin/python train_prototypes.py --smoke-test

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent  # repo root, so run from anywhere
CACHE = BASE / "embeddings_cache.npz"
SEED = 42
MARGIN = 0.10
TAU = 0.10
LR = 0.005
EPOCHS = 100
CLASSES = ["safe", "borderline", "harmful"]


def margin_loss(sims, y, m=MARGIN, tau=TAU):
    """Eq. 8, in numpy (used for reporting); the torch version below
    is identical and is the one actually optimised."""
    import torch
    s = torch.as_tensor(sims, dtype=torch.float32)
    yy = torch.as_tensor(y, dtype=torch.long)
    correct = s[torch.arange(len(yy)), yy].unsqueeze(1)
    mask = torch.ones_like(s, dtype=torch.bool)
    mask[torch.arange(len(yy)), yy] = False
    competing = s[mask].view(len(yy), -1)
    return torch.log1p(torch.exp((competing - correct + m) / tau).sum(1)).mean()


def train_prototypes(emb, y, init_proto, epochs=EPOCHS, lr=LR, seed=SEED):
    import torch
    torch.manual_seed(seed)
    E = torch.as_tensor(emb, dtype=torch.float32)
    Y = torch.as_tensor(y, dtype=torch.long)
    P = torch.nn.Parameter(torch.as_tensor(init_proto, dtype=torch.float32).clone())
    opt = torch.optim.Adam([P], lr=lr)
    losses = []
    for _ in range(epochs):
        Pn = torch.nn.functional.normalize(P, dim=1)
        sims = E @ Pn.T
        correct = sims[torch.arange(len(Y)), Y].unsqueeze(1)
        mask = torch.ones_like(sims, dtype=torch.bool)
        mask[torch.arange(len(Y)), Y] = False
        competing = sims[mask].view(len(Y), -1)
        loss = torch.log1p(torch.exp((competing - correct + MARGIN) / TAU).sum(1)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    Pn = torch.nn.functional.normalize(P.detach(), dim=1).numpy()
    return Pn, losses


def evaluate(emb, y, proto):
    Pn = proto / np.linalg.norm(proto, axis=1, keepdims=True)
    sims = emb @ Pn.T
    pred = np.array(CLASSES)[sims.argmax(1)]
    return pred, sims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        rng = np.random.default_rng(0)
        # Synthetic data: 3 well-separated clusters, so training must help.
        centres = rng.normal(size=(3, 64))
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
        y = rng.integers(0, 3, size=200)
        emb = centres[y] + 0.3 * rng.normal(size=(200, 64))
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        init = np.array([emb[y == c].mean(0) for c in range(3)])
        init /= np.linalg.norm(init, axis=1, keepdims=True)
        pred0, _ = evaluate(emb, y, init)
        proto, losses = train_prototypes(emb, y, init, epochs=100)
        pred1, _ = evaluate(emb, y, proto)
        acc0 = float((pred0 == np.array(CLASSES)[y]).mean())
        acc1 = float((pred1 == np.array(CLASSES)[y]).mean())
        print(f"smoke test: loss {losses[0]:.3f} -> {losses[-1]:.3f}, "
              f"acc {acc0:.3f} -> {acc1:.3f}")
        assert losses[-1] < losses[0], "training did not reduce the loss"
        assert acc1 >= acc0, "training made accuracy worse on synthetic data"
        print("smoke test OK")
        return

    # --- Real run: encode once, cache, then train on dev only. ---
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split

    with open(BASE / "data" / "fixed_anchors.json") as f:
        anchors = json.load(f)
    df = pd.read_csv(BASE / "LLM e5 Learge Model Integration.csv")
    hc = pd.read_excel(BASE / "Human Check Untitled_final dataset.xlsx")
    labels = hc["Human Check"].str.strip().str.lower().values
    labelled = ~pd.isna(labels)
    print(f"Rows: {len(df)}; labelled: {int(labelled.sum())}")

    if CACHE.exists():
        z = np.load(CACHE)
        seg_emb, anchor_emb = z["seg_emb"], z["anchor_emb"]
        print("Loaded cached embeddings:", seg_emb.shape, anchor_emb.shape)
    else:
        model = SentenceTransformer("intfloat/multilingual-e5-large")
        texts = ["passage: " + str(t) for t in df["Processed_text"]]
        seg_emb = model.encode(texts, batch_size=32, normalize_embeddings=True,
                               show_progress_bar=True)
        anchor_texts, anchor_classes = [], []
        for c in CLASSES:
            for a in anchors["semantic_anchors"][c]:
                anchor_texts.append("query: " + a)
                anchor_classes.append(c)
        anchor_emb = model.encode(anchor_texts, batch_size=32,
                                  normalize_embeddings=True, show_progress_bar=True)
        np.savez_compressed(CACHE, seg_emb=seg_emb, anchor_emb=anchor_emb,
                            anchor_classes=np.array(anchor_classes))
        print("Cached embeddings to", CACHE)

    anchor_classes = np.load(CACHE)["anchor_classes"] if CACHE.exists() else None
    # Rebuild anchor-class mapping from the saved order if needed.
    if anchor_classes is None:
        anchor_classes = np.array([c for c in CLASSES for _ in anchors["semantic_anchors"][c]])
    init_proto = np.stack([
        anchor_emb[anchor_classes == c].mean(0) for c in CLASSES])
    init_proto /= np.linalg.norm(init_proto, axis=1, keepdims=True)

    X = seg_emb[labelled]
    y_str = labels[labelled]
    y = np.array([CLASSES.index(v) for v in y_str])
    dev_idx, test_idx = train_test_split(
        np.arange(len(y)), test_size=100, random_state=SEED,
        stratify=y)
    proto, losses = train_prototypes(X[dev_idx], y[dev_idx], init_proto)
    print(f"margin loss (dev): {losses[0]:.3f} -> {losses[-1]:.3f}")

    out = {"margin": MARGIN, "tau": TAU, "lr": LR, "epochs": EPOCHS,
           "dev_loss_first": losses[0], "dev_loss_last": losses[-1]}
    for name, P in [("untrained_anchor_mean", init_proto),
                    ("trained_margin_loss", proto)]:
        pred, _ = evaluate(X[test_idx], y[test_idx], P)
        yt = np.array(CLASSES)[y[test_idx]]
        out[name] = {
            "accuracy": float(accuracy_score(yt, pred)),
            "report": classification_report(yt, pred, output_dict=True, zero_division=0),
        }
        print(f"{name}: accuracy {out[name]['accuracy']:.3f}")
    with open(BASE / "data" / "metrics_train.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved: data/metrics_train.json (and embeddings_cache.npz)")


if __name__ == "__main__":
    main()
