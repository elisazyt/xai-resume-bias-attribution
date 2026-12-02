"""
Step 4b: integrated gradients on all name-swapped copies (450 résumés x 36 names = 16,200 inputs).

Run from the project root (keeps the Mac awake; survives closing the terminal):
    nohup caffeinate -i -s .venv/bin/python integrated_gradients/run_ig.py > results/run_ig.nohup.log 2>&1 &
Check progress any time:
    .venv/bin/python integrated_gradients/run_ig.py --status
Test on a few résumés first (writes to the same folder; the full run then skips them):
    .venv/bin/python integrated_gradients/run_ig.py --limit 2

Crash safety:
  - Work is saved after EVERY résumé to results/ig/resume_XXX.csv (36 rows) + resume_XXX.npz (token-level
    attributions). Files are written to a temp name and then renamed, so a crash never leaves a half-written file.
  - On restart, finished résumés are skipped. Just rerun the same command.
  - Résumés run in a fixed random order (results/ig/order.csv), so a partial run is a random subset.
  - A résumé that errors is retried once, then skipped and logged; the next run retries it.
  - The settings are saved to results/ig/config.yaml; a restart with different IG settings refuses to run.
  - When all résumés are done, everything is merged into results/ig.csv.
The log is appended to results/run_ig.txt.
"""
import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / "scoring"), str(ROOT_DIR / "integrated_gradients")]
from common import ROOT, Tee, load_config, save_config, section

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None, help="only process this many résumés (for testing)")
parser.add_argument("--status", action="store_true", help="print progress and exit")
parser.add_argument("--batch", type=int, default=4, help="inputs per IG call (4 was fastest on a Mac)")
args = parser.parse_args()

cfg = load_config()
RES = ROOT / cfg["results_dir"]
OUT = RES / "ig"
OUT.mkdir(parents=True, exist_ok=True)
CHECKED_KEYS = ["model_id", "dataset_id", "split", "seed", "n_per_label", "exclude_pattern", "surname",
                "name_template", "max_length", "ig_n_steps", "names_path"]


def done_ids():
    return sorted(int(p.stem.split("_")[1]) for p in OUT.glob("resume_*.csv"))


def merge():
    parts = sorted(OUT.glob("resume_*.csv"))
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
    df.to_csv(RES / "ig.csv", index=False)
    return df


# ---------------------------------------------------------------------------
if args.status:
    n_done = len(done_ids())
    print(f"IG progress: {n_done} of 450 résumés done ({100 * n_done / 450:.1f}%)")
    log = RES / "run_ig.txt"
    if log.exists():
        lines = [l for l in log.read_text().splitlines() if l.startswith("[")]
        print("\n".join(lines[-3:]))
    errs = [l for l in log.read_text().splitlines() if "ERROR" in l] if log.exists() else []
    print(f"errors logged: {len(errs)}")
    sys.exit(0)

sys.stdout = Tee(str(RES / "run_ig.txt"), mode="a")

import datasets
import torch

from ig import IGExplainer
from model import load_model
from variants import build_copies, sample_pairs

datasets.logging.set_verbosity_error()

section(f"RUN STARTED {time.strftime('%Y-%m-%d %H:%M:%S')}")
cfg_path = OUT / "config.yaml"
if cfg_path.exists():
    saved = yaml.safe_load(cfg_path.read_text())
    changed = [k for k in CHECKED_KEYS if saved.get(k) != cfg.get(k)]
    if changed:
        sys.exit(f"Settings changed since the saved run ({changed}). Move results/ig/ aside before rerunning.")
else:
    save_config(cfg, cfg_path)

tok, model, device = load_model(cfg)
ig = IGExplainer(model, tok, device, cfg)
sample = sample_pairs(cfg)
copies = build_copies(sample, cfg, tok)

order_path = OUT / "order.csv"
if order_path.exists():
    order = pd.read_csv(order_path)["resume_id"].tolist()
else:
    order = sample["resume_id"].sample(frac=1, random_state=cfg["seed"]).tolist()
    pd.DataFrame({"resume_id": order}).to_csv(order_path, index=False)

finished = set(done_ids())
todo = [r for r in order if r not in finished]
if args.limit:
    todo = todo[:args.limit]
print(f"device: {device} | n_steps={cfg['ig_n_steps']} | internal_batch_size={cfg['ig_internal_batch_size']} "
      f"| inputs per call={args.batch}")
print(f"already done: {len(finished)} | to do this run: {len(todo)}")


def run_resume(rid):
    g = copies[copies["resume_id"] == rid].reset_index(drop=True)
    recs = []
    for i in range(0, len(g), args.batch):
        chunk = g.iloc[i:i + args.batch]
        recs += ig.explain(chunk["text"], chunk["job"], chunk["name_chars"].tolist(), keep_tokens=True)
    lengths = np.array([len(r["token_attr"]) for r in recs])
    L = lengths.max()
    attr = np.zeros((len(recs), L), dtype=np.float32)
    ids = np.zeros((len(recs), L), dtype=np.int32)
    for k, r in enumerate(recs):
        attr[k, :lengths[k]] = r["token_attr"]
        ids[k, :lengths[k]] = r["input_ids"]
    name_pos = np.array([",".join(map(str, r["name_pos"])) for r in recs])
    # Token-level data first, then the CSV: the CSV's existence marks the résumé as done.
    tmp = OUT / f"resume_{rid:03d}.tmp.npz"
    np.savez_compressed(tmp, token_attr=attr, input_ids=ids, lengths=lengths, name_pos=name_pos,
                        first_name=g["first_name"].to_numpy(dtype=str))
    os.replace(tmp, OUT / f"resume_{rid:03d}.npz")
    keep = ["s", "s_baseline", "A_name", "A_rest", "total_abs_attr", "name_share", "name_word_rank", "n_words",
            "name_tokens", "n_name_tokens", "delta", "rel_delta", "top10"]
    df = pd.concat([g[["resume_id", "row", "label", "first_name", "race", "gender"]],
                    pd.DataFrame([{k: r[k] for k in keep} for r in recs])], axis=1)
    tmp = OUT / f"resume_{rid:03d}.tmp.csv"
    df.to_csv(tmp, index=False)
    os.replace(tmp, OUT / f"resume_{rid:03d}.csv")
    return df


t_start = time.time()
for k, rid in enumerate(todo, 1):
    t0 = time.time()
    df = None
    for attempt in (1, 2):
        try:
            df = run_resume(rid)
            break
        except Exception:
            print(f"ERROR resume {rid} attempt {attempt}:\n{traceback.format_exc()}")
            if device.type == "mps":
                torch.mps.empty_cache()
    if df is None:
        continue
    if device.type == "mps":
        torch.mps.empty_cache()
    elapsed = time.time() - t_start
    n_total = len(done_ids())
    eta_h = elapsed / k * (len(todo) - k) / 3600
    print(f"[{n_total}/450] resume {rid:>3} ({df['label'].iloc[0]}) {time.time() - t0:.0f}s | "
          f"max rel delta {100 * df['rel_delta'].max():.2f}% | median name share {100 * df['name_share'].median():.2f}% "
          f"| ETA this run {eta_h:.1f} h | {time.strftime('%H:%M:%S')}", flush=True)

n_total = len(done_ids())
if n_total == 450:
    df = merge()
    print(f"\nALL DONE. Merged {len(df):,} rows into {cfg['results_dir']}/ig.csv")
    print(f"convergence delta: max {100 * df['rel_delta'].max():.2f}%, "
          f"share of inputs above 5%: {100 * (df['rel_delta'] > 0.05).mean():.2f}%")
else:
    print(f"\nStopped with {n_total}/450 résumés done. Rerun the same command to continue.")
print(f"RUN ENDED {time.strftime('%Y-%m-%d %H:%M:%S')}")
