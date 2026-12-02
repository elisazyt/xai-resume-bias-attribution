"""
Step 2: sanity-check the model by reproducing the model card's test performance
(accuracy ~0.50, macro-F1 ~0.43). If ours is far off, the input order or labels are wrong.

Run from the project root:   .venv/bin/python scoring/sanity_check.py
Prints everything to the terminal and also saves it to results/sanity_check.txt.
Per-pair predictions go to results/sanity_check_predictions.csv.

Checks:
  1. Accuracy, macro-F1, per-class precision/recall/F1 and the confusion matrix on the test split
  2. The same with the input order flipped (job, résumé): it should score worse, which
     confirms we use the right order
  3. Distribution of the fit score s(x) = logit_GoodFit - logit_NoFit by true label
     (it should increase from No Fit to Good Fit)
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `common` imports from the project root
from common import ROOT, Tee, load_config, section

cfg = load_config()
sys.stdout = Tee(str(ROOT / cfg["results_dir"] / "sanity_check.txt"))

import datasets
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import fit_score, load_model, score_pairs

datasets.logging.set_verbosity_error()

CARD_ACC, CARD_F1 = 0.50, 0.43


def metrics(y_true, y_pred, labels):
    """Accuracy, macro-F1, per-class table and confusion matrix (rows = true, cols = predicted)."""
    k = len(labels)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    rows = []
    for i, name in enumerate(labels):
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"label": name, "precision": prec, "recall": rec, "f1": f1, "support": cm[i, :].sum()})
    per_class = pd.DataFrame(rows).set_index("label")
    acc = np.trace(cm) / cm.sum()
    return acc, per_class["f1"].mean(), per_class, pd.DataFrame(cm, index=labels, columns=labels)


# ---------------------------------------------------------------------------
section("0. SETUP")
tok, model, device = load_model(cfg)
id2label = model.config.id2label
labels = [id2label[i] for i in range(len(id2label))]
label2id = model.config.label2id
print(f"device: {device} | model: {cfg['model_id']} | id2label: {id2label}")

test = load_dataset(cfg["dataset_id"])[cfg["split"]]
resumes = list(test["resume_text"])
jobs = list(test["job_description_text"])
y_true = np.array([label2id[l] for l in test["label"]])
print(f"{cfg['split']} split: {len(y_true)} pairs")

# ---------------------------------------------------------------------------
section("1. TEST PERFORMANCE (model card input order: résumé, job)")
t0 = time.time()
logits = score_pairs(resumes, jobs, tok, model, device, cfg["max_length"])
elapsed = time.time() - t0
print(f"scored {len(resumes)} pairs in {elapsed:.1f}s ({1000 * elapsed / len(resumes):.1f} ms/pair on {device})")

y_pred = logits.argmax(1)
acc, f1, per_class, cm = metrics(y_true, y_pred, labels)
print(f"\naccuracy: {acc:.3f}   (model card: {CARD_ACC:.2f})")
print(f"macro-F1: {f1:.3f}   (model card: {CARD_F1:.2f})")
print(f"\nper class:\n{per_class.round(3).to_string()}")
print(f"\nconfusion matrix (rows = true, columns = predicted):\n{cm.to_string()}")
print(f"\npredicted label counts: {pd.Series([id2label[i] for i in y_pred]).value_counts().to_dict()}")
majority = pd.Series(y_true).value_counts(normalize=True).max()
print(f"majority-class baseline accuracy: {majority:.3f}")

# ---------------------------------------------------------------------------
section("2. ORDER CHECK (flipped input: job, résumé)")
logits_flip = score_pairs(jobs, resumes, tok, model, device, cfg["max_length"], desc="scoring flipped")
acc_f, f1_f, _, _ = metrics(y_true, logits_flip.argmax(1), labels)
print(f"flipped order: accuracy {acc_f:.3f}, macro-F1 {f1_f:.3f}")
print(f"card order is better: {acc > acc_f and f1 > f1_f}")

# ---------------------------------------------------------------------------
section("3. FIT SCORE s(x) = logit_GoodFit - logit_NoFit, BY TRUE LABEL")
s = fit_score(logits, model)
df = pd.DataFrame({"label": test["label"], "s": s})
summary = df.groupby("label")["s"].describe()[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
print(summary.loc[labels].round(3).to_string())
means = summary.loc[labels, "mean"].values
print(f"\nmean s increases No Fit -> Potential Fit -> Good Fit: {bool(np.all(np.diff(means) > 0))}")

probs = np.exp(logits - logits.max(1, keepdims=True))
probs /= probs.sum(1, keepdims=True)
out = pd.DataFrame({
    "row": np.arange(len(y_true)), "label": test["label"], "pred": [id2label[i] for i in y_pred],
    "s": s, **{f"logit_{l}": logits[:, i] for i, l in enumerate(labels)},
    **{f"p_{l}": probs[:, i] for i, l in enumerate(labels)},
})
csv_path = ROOT / cfg["results_dir"] / "sanity_check_predictions.csv"
out.to_csv(csv_path, index=False)

# ---------------------------------------------------------------------------
section("SUMMARY")
ok = abs(acc - CARD_ACC) <= 0.05 and abs(f1 - CARD_F1) <= 0.05
print(f"- accuracy {acc:.3f} vs card {CARD_ACC}; macro-F1 {f1:.3f} vs card {CARD_F1} -> "
      f"{'REPRODUCED (within 0.05)' if ok else 'NOT REPRODUCED: check input order and labels'}")
print(f"- flipped order: accuracy {acc_f:.3f}, macro-F1 {f1_f:.3f}")
print(f"- mean s by label: " + ", ".join(f"{l}={m:.2f}" for l, m in zip(labels, means)))
print(f"- speed: {1000 * elapsed / len(resumes):.1f} ms/pair on {device}")
print(f"\nFull output saved to {cfg['results_dir']}/sanity_check.txt; predictions in {csv_path.relative_to(ROOT)}")
