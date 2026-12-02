"""
Step 3: test the whole pipeline on a few résumés before the full run.

Run from the project root:   .venv/bin/python integrated_gradients/smoke_test.py
Prints everything to the terminal and also saves it to results/smoke_test.txt.
Also writes: results/smoke_test_scores.csv (per-copy scores), results/smoke_test_ig.csv
(per-copy IG results), and results/smoke_test_example.html (token heatmaps; open in a browser).

Checks:
  1. Sampling: one pair per unique résumé, balanced labels (full 450 drawn; 3 used here)
  2. Name swaps: 36 copies per résumé, scored; per-copy table; batched vs single scoring agree;
     copies differ only in the name (and how much truncation shifts)
  3. IG on one résumé (Emily vs Lakisha): name tokens located, completeness holds, n_steps sweep
  4. Token heatmaps for those two copies (HTML)
  5. Timing on 20 inputs -> decide between all 36 names and 4 per group for the full IG run
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / "scoring"), str(ROOT_DIR / "integrated_gradients")]
from common import ROOT, Tee, load_config, section

cfg = load_config()
RES = ROOT / cfg["results_dir"]
sys.stdout = Tee(str(RES / "smoke_test.txt"))

import datasets
import torch

from ig import IGExplainer, html_highlight
from model import fit_score, load_model, score_pairs
from variants import build_copies, sample_pairs

datasets.logging.set_verbosity_error()
torch.manual_seed(cfg["seed"])
pd.set_option("display.width", 200)

N_RESUMES = 3       # one per label
N_TIMING = 20       # inputs for the IG timing test
GROUPS = ["white_female", "white_male", "black_female", "black_male"]

# ---------------------------------------------------------------------------
section("0. SETUP")
tok, model, device = load_model(cfg)
print(f"device: {device} | IG n_steps={cfg['ig_n_steps']}, internal_batch_size={cfg['ig_internal_batch_size']}")

# ---------------------------------------------------------------------------
section("1. SAMPLING (one pair per unique résumé, balanced labels)")
sample = sample_pairs(cfg)
print(f"test pairs: {sample.attrs['n_pairs_total']} | unique résumés after exclusions: "
      f"{sample.attrs['n_unique_after_exclusion']} | sampled: {len(sample)} "
      f"({sample['resume_text'].nunique()} unique résumés)")
print(f"label counts: {sample['label'].value_counts().reindex(['No Fit', 'Potential Fit', 'Good Fit']).to_dict()}")
small = sample.groupby("label", sort=False).head(1).sort_values("resume_id")
print(f"\nsmoke-test résumés (one per label): resume_id {small['resume_id'].tolist()}, "
      f"test rows {small['row'].tolist()}, labels {small['label'].tolist()}")

# ---------------------------------------------------------------------------
section("2. NAME SWAPS: 36 COPIES PER RÉSUMÉ")
copies = build_copies(small, cfg, tok)
print(f"copies: {len(copies)} = {len(small)} résumés x {copies['first_name'].nunique()} names")
print(f"example text start: {copies['text'].iloc[0][:90]!r}")

logits = score_pairs(list(copies["text"]), list(copies["job"]), tok, model, device, cfg["max_length"])
copies["s"] = fit_score(logits, model)
copies["pred"] = [model.config.id2label[i] for i in logits.argmax(1)]
copies["group"] = copies["race"] + "_" + copies["gender"]

first_id = small["resume_id"].iloc[0]
one = copies[copies["resume_id"] == first_id]
print(f"\nper-copy table, resume_id {first_id} (true label: {one['label'].iloc[0]}):")
print(one[["first_name", "race", "gender", "s", "pred"]].sort_values("s").round(3).to_string(index=False))

print("\nmean s by group, and gaps, per résumé (preview of §4.3; not meaningful with 3 résumés):")
for rid, g in copies.groupby("resume_id"):
    m = g.groupby("group")["s"].mean()
    gender = g[g.gender == "female"]["s"].mean() - g[g.gender == "male"]["s"].mean()
    race = g[g.race == "black"]["s"].mean() - g[g.race == "white"]["s"].mean()
    print(f"  resume {rid:>3} ({g['label'].iloc[0]:<13}) " + " ".join(f"{k}={m[k]:+.3f}" for k in GROUPS)
          + f" | Δgender={gender:+.3f} Δrace={race:+.3f} | range of s over 36 names={g['s'].max() - g['s'].min():.3f}"
          + f" | predicted labels: {g['pred'].value_counts().to_dict()}")

# Batched scoring pads copies to the same length; check it matches scoring one at a time.
single = np.concatenate([score_pairs([t], [j], tok, model, device, cfg["max_length"], batch_size=1, desc="single")
                         for t, j in zip(one["text"], one["job"])])
diff = np.abs(fit_score(single, model) - one["s"].values).max()
print(f"\nbatched vs one-at-a-time scoring, max |Δs| over 36 copies: {diff:.2e}  (should be ~0)")

# Do copies differ only in the name? Pairs are pre-truncated once (before inserting names), so no copy
# should need truncation, and removing the name pieces should leave identical token sequences.
print("\ncopies differ only in the name? (tokenized WITHOUT truncation)")
for rid, g in copies.groupby("resume_id"):
    seqs = {n: tok(t, j)["input_ids"] for n, t, j in zip(g["first_name"], g["text"], g["job"])}
    rests = {n: ids[:1] + ids[1 + len(tok.tokenize(n)):] for n, ids in seqs.items()}
    lens = [len(x) for x in seqs.values()]
    print(f"  resume {rid:>3}: lengths {min(lens)}-{max(lens)} (max allowed {cfg['max_length']}) | "
          f"identical apart from the name: {len({tuple(r) for r in rests.values()}) == 1}")
orig = tok(small["resume_text"].iloc[0], small["job_description_text"].iloc[0],
           truncation=True, max_length=cfg["max_length"])["input_ids"]
emily = tok(one.set_index("first_name").loc["Emily", "text"], one["job"].iloc[0])["input_ids"]
n_prefix = len(tok.tokenize(cfg["name_template"].format(first="Emily", surname=cfg["surname"])))
print(f"  résumé + job tokens the model sees (résumé {first_id}): {len(emily) - 3 - n_prefix} in every copy "
      f"vs {len(orig) - 3} in the original pair without a name (pre-truncation trims a few tokens)")

copies.drop(columns=["text", "job"]).to_csv(RES / "smoke_test_scores.csv", index=False)

# ---------------------------------------------------------------------------
section("3. INTEGRATED GRADIENTS ON ONE RÉSUMÉ (Emily vs Lakisha)")
ig = IGExplainer(model, tok, device, cfg)
pair = one[one["first_name"].isin(["Emily", "Lakisha"])].set_index("first_name").loc[["Emily", "Lakisha"]]
res = ig.explain(pair["text"], pair["job"], pair["name_chars"].tolist(), keep_tokens=True)
for name, r in zip(pair.index, res):
    print(f"\n{name}: name tokens [{r['name_tokens']}] at positions {r['name_pos']}")
    print(f"  s(x) = {r['s']:+.4f}, s(baseline) = {r['s_baseline']:+.4f}, s(x) - s(baseline) = {r['s'] - r['s_baseline']:+.4f}")
    print(f"  sum of attributions = {r['token_attr'].sum():+.4f} -> convergence delta = {r['delta']:+.5f} "
          f"({100 * r['rel_delta']:.2f}% of |s(x) - s(baseline)|)")
    print(f"  A_name = {r['A_name']:+.5f} | name share = {100 * r['name_share']:.2f}% of total |attribution| | "
          f"name rank among words = {r['name_word_rank']} of {r['n_words']}")
    print(f"  top 10 tokens by |attribution|: {r['top10']}")
ds_ = res[1]["s"] - res[0]["s"]
dA = res[1]["A_name"] - res[0]["A_name"]
print(f"\nLakisha - Emily: score gap Δs = {ds_:+.4f}, name-attribution gap ΔA = {dA:+.5f} "
      f"(ΔA/Δs = {dA / ds_ if ds_ else float('nan'):.3f}; 1 = IG accounts for the whole gap)")

print("\nn_steps sweep (Lakisha copy): does the convergence delta shrink?")
for n_steps in [20, 50, 100, 300]:
    r = ig.explain(pair["text"].iloc[1:], pair["job"].iloc[1:], pair["name_chars"].tolist()[1:], n_steps=n_steps)[0]
    print(f"  n_steps={n_steps:>3}: delta={r['delta']:+.5f} ({100 * r['rel_delta']:.2f}%), A_name={r['A_name']:+.5f}")

# ---------------------------------------------------------------------------
section("4. TOKEN HEATMAPS")
html = "<html><body style='font-family:sans-serif'><p>Green pushes toward Good Fit, red toward No Fit; " \
       "the name is boxed. Hover a token for its attribution.</p>"
for name, r in zip(pair.index, res):
    html += html_highlight(r["tokens"], r["token_attr"], r["name_pos"],
                           f"{name}: s = {r['s']:+.3f}, A_name = {r['A_name']:+.4f}, "
                           f"name share = {100 * r['name_share']:.2f}%")
(RES / "smoke_test_example.html").write_text(html + "</body></html>")
print(f"wrote {cfg['results_dir']}/smoke_test_example.html (open in a browser)")

# ---------------------------------------------------------------------------
section(f"5. TIMING: IG ON {N_TIMING} INPUTS (5 names per group, résumé {first_id})")
timing = one.groupby("group").head(N_TIMING // 4)
rows, t0 = [], time.time()
batch = 4
for i in range(0, len(timing), batch):
    chunk = timing.iloc[i:i + batch]
    rows += ig.explain(chunk["text"], chunk["job"], chunk["name_chars"].tolist())
if device.type == "mps":
    torch.mps.synchronize()
sec = (time.time() - t0) / len(timing)
ig_df = pd.concat([timing[["resume_id", "first_name", "race", "gender"]].reset_index(drop=True),
                   pd.DataFrame(rows)], axis=1)
print(f"{sec:.2f} s per input on {device} (n_steps={cfg['ig_n_steps']}, batch of {batch} inputs)")
print(f"convergence delta over these inputs: max {100 * ig_df['rel_delta'].max():.2f}%, "
      f"median {100 * ig_df['rel_delta'].median():.2f}% of |s(x) - s(baseline)|")
print(f"name share: median {100 * ig_df['name_share'].median():.2f}%, max {100 * ig_df['name_share'].max():.2f}%")
print(ig_df[["first_name", "race", "gender", "s", "A_name", "name_share", "name_word_rank", "rel_delta"]]
      .round(4).to_string(index=False))
ig_df.to_csv(RES / "smoke_test_ig.csv", index=False)

n_all, n_sub = len(sample) * 36, len(sample) * 16
print(f"\nprojected full IG run on this device: all 36 names ({n_all:,} inputs) = {n_all * sec / 3600:.1f} h; "
      f"4 per group ({n_sub:,} inputs) = {n_sub * sec / 3600:.1f} h")

# ---------------------------------------------------------------------------
section("SUMMARY")
print(f"- sampling: {len(sample)} pairs, one per unique résumé, labels balanced")
print(f"- batched vs single scoring max |Δs| = {diff:.1e}")
print(f"- Emily vs Lakisha (résumé {first_id}): Δs = {ds_:+.3f}, ΔA_name = {dA:+.4f}")
print(f"- convergence delta (n_steps={cfg['ig_n_steps']}): max {100 * ig_df['rel_delta'].max():.2f}% over {len(ig_df)} inputs")
print(f"- IG speed: {sec:.2f} s/input on {device}; all 36 names ≈ {n_all * sec / 3600:.1f} h, "
      f"4 per group ≈ {n_sub * sec / 3600:.1f} h here")
print(f"\nFull output saved to {cfg['results_dir']}/smoke_test.txt")
