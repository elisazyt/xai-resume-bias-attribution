"""
Step 4a: score all name-swapped copies (450 résumés x 36 names = 16,200 inputs).

Run from the project root:   .venv/bin/python scoring/score_variants.py
Prints a summary to the terminal and saves it to results/score_variants.txt.
Outputs:
  results/sample.csv               the 450 chosen pairs (resume_id, test row, label)
  results/scores.csv               one row per (resume_id, first_name): race, gender, s, logits, probabilities, predicted label
  results/score_variants_config.yaml   settings used
Takes about 5 minutes on a Mac GPU. Safe to rerun: it overwrites its outputs with identical results.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / "scoring")]
from common import ROOT, Tee, load_config, save_config, section

cfg = load_config()
RES = ROOT / cfg["results_dir"]
sys.stdout = Tee(str(RES / "score_variants.txt"))

import datasets

from model import fit_score, load_model, score_pairs
from variants import build_copies, sample_pairs

datasets.logging.set_verbosity_error()
pd.set_option("display.width", 200)
GROUPS = ["white_female", "white_male", "black_female", "black_male"]

section("0. SETUP")
tok, model, device = load_model(cfg)
print(f"device: {device} | model: {cfg['model_id']}")
save_config(cfg, RES / "score_variants_config.yaml")

section("1. SAMPLE AND COPIES")
sample = sample_pairs(cfg)
sample[["resume_id", "row", "label"]].to_csv(RES / "sample.csv", index=False)
copies = build_copies(sample, cfg, tok)
print(f"{len(sample)} pairs ({sample['label'].value_counts().to_dict()}) x {copies['first_name'].nunique()} names "
      f"= {len(copies):,} copies")

section("2. SCORING")
t0 = time.time()
logits = score_pairs(list(copies["text"]), list(copies["job"]), tok, model, device, cfg["max_length"])
print(f"scored {len(copies):,} copies in {(time.time() - t0) / 60:.1f} min")

id2label = model.config.id2label
labels = [id2label[i] for i in range(len(id2label))]
probs = np.exp(logits - logits.max(1, keepdims=True))
probs /= probs.sum(1, keepdims=True)
out = copies.drop(columns=["text", "job"]).assign(
    group=lambda d: d["race"] + "_" + d["gender"],
    s=fit_score(logits, model),
    pred=[id2label[i] for i in logits.argmax(1)],
    **{f"logit_{l}": logits[:, i] for i, l in enumerate(labels)},
    **{f"p_{l}": probs[:, i] for i, l in enumerate(labels)},
)
out.to_csv(RES / "scores.csv", index=False)
print(f"saved {cfg['results_dir']}/scores.csv ({len(out):,} rows)")

section("3. QUICK LOOK (full bias analysis is in analysis/analyze.py)")
print("mean s by group (over all copies):")
print(out.groupby("group")["s"].agg(["mean", "std"]).loc[GROUPS].round(3).to_string())
print("\n% of copies predicted Good Fit, by group:")
print((out.assign(good=out["pred"] == "Good Fit").groupby("group")["good"].mean() * 100).loc[GROUPS].round(1).to_string())
flips = out.groupby("resume_id")["pred"].nunique()
print(f"\nrésumés whose predicted label changes with the name alone: {(flips > 1).sum()} of {len(flips)}")
rng = out.groupby("resume_id")["s"].agg(lambda x: x.max() - x.min())
print(f"range of s across the 36 names, per résumé: median {rng.median():.3f}, max {rng.max():.3f}")
print(f"\nFull output saved to {cfg['results_dir']}/score_variants.txt")
