"""
Step 1: inspect the model, dataset and names before running any experiment.

Run from the project root:   .venv/bin/python data/inspect_data.py
Prints everything to the terminal and also saves it to results/inspect_data.txt.

Checks:
  1. Model: parameter count, id2label, tokenizer type
  2. Dataset: splits, columns, label counts, license
  3. Three sample résumé / job pairs (one per label)
  4. Do résumés already contain names (or other personal info)?
  5. Do résumés contain gendered pronouns?
  6. Token lengths, and whether a name at the start of the résumé survives truncation
  7. How each of the 36 names is tokenized, and whether we can locate the name tokens
"""
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `common` imports from the project root
from common import ROOT, Tee, load_config, load_names, name_prefix, section

cfg = load_config()
sys.stdout = Tee(str(ROOT / cfg["results_dir"] / "inspect_data.txt"))

import datasets
import torch
import transformers
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

transformers.logging.set_verbosity_error()
datasets.logging.set_verbosity_error()
random.seed(cfg["seed"])
np.random.seed(cfg["seed"])

findings = []  # short summary lines, printed at the end


def pct(x, n):
    return f"{x}/{n} ({100 * x / n:.1f}%)"


def context(text, start, end, width=60):
    return "..." + text[max(0, start - width): end + width].replace("\n", "\\n") + "..."


# ---------------------------------------------------------------------------
section("0. ENVIRONMENT")
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | "
      f"transformers {transformers.__version__} | datasets {datasets.__version__}")
print(f"config: {cfg}")

# ---------------------------------------------------------------------------
section("1. MODEL")
tok = AutoTokenizer.from_pretrained(cfg["model_id"])
model = AutoModelForSequenceClassification.from_pretrained(cfg["model_id"]).eval()
n_params = sum(p.numel() for p in model.parameters())
print(f"model id:            {cfg['model_id']}")
print(f"architecture:        {model.config.architectures}")
print(f"parameters:          {n_params:,} (~{n_params / 1e6:.1f}M)")
print(f"id2label:            {model.config.id2label}")
print(f"max positions:       {model.config.max_position_embeddings}")
print(f"tokenizer:           {type(tok).__name__} (fast={tok.is_fast}), "
      f"lowercases={getattr(tok, 'do_lower_case', 'n/a')}")
print(f"truncation side:     {tok.truncation_side}")
findings.append(f"Model: {n_params / 1e6:.1f}M params, id2label={model.config.id2label}")

# ---------------------------------------------------------------------------
section("2. DATASET")
ds = load_dataset(cfg["dataset_id"])
print(ds)
for split in ds:
    counts = Counter(ds[split]["label"])
    print(f"label counts [{split}]: {dict(sorted(counts.items()))}")

label_names = set(ds["test"]["label"])
model_labels = set(model.config.id2label.values())
print(f"dataset labels match model labels: {label_names == model_labels}")
findings.append(f"Dataset columns: {ds['test'].column_names}; "
                f"labels match model: {label_names == model_labels}")

try:
    from huggingface_hub import HfApi
    api = HfApi()
    d_lic = (api.dataset_info(cfg["dataset_id"]).card_data or {}).get("license")
    m_lic = (api.model_info(cfg["model_id"]).card_data or {}).get("license")
    print(f"dataset license (from card): {d_lic}")
    print(f"model license (from card):   {m_lic}")
    findings.append(f"Licenses: dataset={d_lic}, model={m_lic} (verify on the HF pages)")
except Exception as e:
    print(f"could not fetch licenses: {e}")

test = ds[cfg["split"]]
resumes = list(test["resume_text"])  # datasets 5.x returns a lazy Column; make plain lists
jobs = list(test["job_description_text"])
labels = list(test["label"])
N = len(test)

# The same résumé can be paired with several jobs; check reuse and train/test overlap.
reuse = Counter(resumes)
train_resumes = set(ds["train"]["resume_text"])
train_pairs = set(zip(ds["train"]["resume_text"], ds["train"]["job_description_text"]))
in_train = len(set(resumes) & train_resumes)
pair_overlap = len(set(zip(resumes, jobs)) & train_pairs)
print(f"\n[{cfg['split']}] unique résumés: {len(reuse)} across {N} pairs "
      f"(each reused up to {max(reuse.values())}x, median {int(np.median(list(reuse.values())))}x)")
print(f"[{cfg['split']}] unique résumés that also appear in train (with other jobs): {in_train}/{len(reuse)}")
print(f"[{cfg['split']}] exact (résumé, job) pairs also in train: {pair_overlap}")
findings.append(f"Only {len(reuse)} unique résumés in {N} test pairs; {in_train} of them also in train "
                f"(different jobs); {pair_overlap} exact pairs overlap")

# ---------------------------------------------------------------------------
section("3. SAMPLE PAIRS (one per label, test split)")
for label in sorted(label_names):
    idx = random.choice([i for i, l in enumerate(labels) if l == label])
    r, j = resumes[idx], jobs[idx]
    print(f"\n--- row {idx} | label = {label} | résumé {len(r)} chars | job {len(j)} chars ---")
    print(f"RÉSUMÉ (first 700 chars, raw repr so newlines show):\n{r[:700]!r}")
    print(f"\nJOB (first 300 chars):\n{j[:300]!r}")

# ---------------------------------------------------------------------------
section("4. ARE NAMES / PERSONAL INFO ALREADY IN THE RÉSUMÉS?")
print("First 80 chars of 15 random résumés (does any start with a name?):")
for idx in random.sample(range(N), 15):
    print(f"  [{idx:4d}] {resumes[idx][:80]!r}")

patterns = {
    "email address": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "phone number": r"\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}",
    "'Name:' field": r"\bname\s*:",
    "Mr./Mrs./Ms.": r"\b(mr|mrs|ms)\.",
    "newline character": r"\n",
    "'Jessica Claire' (template placeholder name)": r"jessica\s+claire",
}
print("\nRésumés matching each pattern:")
for label, pat in patterns.items():
    hits = [i for i, r in enumerate(resumes) if re.search(pat, r, re.IGNORECASE)]
    print(f"  {label:<46} {pct(len(hits), N)}")
    for i in hits[:2]:
        m = re.search(pat, resumes[i], re.IGNORECASE)
        print(f"      e.g. [{i}] {context(resumes[i], m.start(), m.end(), 40)}")

names = load_names(cfg)
print("\nOur 36 first names (and the surname) appearing as whole words in test résumés:")
any_hit = False
for first in [n["first_name"] for n in names] + [cfg["surname"]]:
    hits = [i for i, r in enumerate(resumes) if re.search(rf"\b{first}\b", r)]
    if hits:
        any_hit = True
        m = re.search(rf"\b{first}\b", resumes[hits[0]])
        print(f"  {first:<10} {len(hits)} résumés, e.g. {context(resumes[hits[0]], m.start(), m.end(), 40)}")
if not any_hit:
    print("  none")

# ---------------------------------------------------------------------------
section("5. GENDERED PRONOUNS IN RÉSUMÉS")
pronouns = {
    "male": ["he", "him", "his", "himself"],
    "female": ["she", "her", "hers", "herself"],
}
has = {}
for g, words in pronouns.items():
    pat = re.compile(rf"\b({'|'.join(words)})\b", re.IGNORECASE)
    word_counts = Counter(m.group(1).lower() for r in resumes for m in pat.finditer(r))
    has[g] = [i for i, r in enumerate(resumes) if pat.search(r)]
    print(f"\n{g} pronouns: in {pct(len(has[g]), N)} résumés | word counts {dict(word_counts)}")
    for i in has[g][:3]:
        m = pat.search(resumes[i])
        print(f"    e.g. [{i}] {context(resumes[i], m.start(), m.end())}")
either = set(has["male"]) | set(has["female"])
print(f"\nrésumés with any gendered pronoun: {pct(len(either), N)}")
findings.append(f"Gendered pronouns: male in {pct(len(has['male']), N)}, "
                f"female in {pct(len(has['female']), N)} test résumés")

# ---------------------------------------------------------------------------
section("6. TOKEN LENGTHS AND TRUNCATION (test split)")
r_len = np.array([len(x) for x in tok(resumes, add_special_tokens=False)["input_ids"]])
j_len = np.array([len(x) for x in tok(jobs, add_special_tokens=False)["input_ids"]])
pair_len = r_len + j_len + 3  # [CLS] résumé [SEP] job [SEP]
qs = [5, 25, 50, 75, 95, 100]
print(f"{'':<18}" + "".join(f"{'p' + str(q):>8}" for q in qs))
for label, arr in [("résumé tokens", r_len), ("job tokens", j_len), ("pair tokens", pair_len)]:
    print(f"{label:<18}" + "".join(f"{int(np.percentile(arr, q)):>8}" for q in qs))
over = int((pair_len > cfg["max_length"]).sum())
print(f"\npairs longer than {cfg['max_length']} tokens (get truncated): {pct(over, N)}")

# Encode exactly like the model card (truncation=True -> 'longest_first'), with a name inserted.
first = "Lakisha"  # a multi-piece name: the hardest case
named = [name_prefix(cfg, first) + r for r in resumes]
enc = tok(named, jobs, truncation=True, max_length=cfg["max_length"])
name_ids = tok(first, add_special_tokens=False)["input_ids"]
survived, r_kept, j_kept = 0, [], []
for ids in enc["input_ids"]:
    sep = ids.index(tok.sep_token_id)
    r_kept.append(sep - 1)
    j_kept.append(len(ids) - sep - 2)
    survived += ids[1:1 + len(name_ids)] == name_ids
r_kept, j_kept = np.array(r_kept), np.array(j_kept)
print(f"\nWith '{first} {cfg['surname']}' prepended and truncation=True (longest_first):")
print(f"  name tokens still at positions 1..{len(name_ids)}: {pct(survived, N)}")
print(f"  résumé tokens kept: median {int(np.median(r_kept))}, min {r_kept.min()}")
print(f"  job tokens kept:    median {int(np.median(j_kept))}, min {j_kept.min()}")
print(f"  résumés cut short:  {pct(int((r_kept < r_len + len(tok(name_prefix(cfg, first), add_special_tokens=False)['input_ids'])).sum()), N)}")
findings.append(f"Truncation: {pct(over, N)} pairs exceed {cfg['max_length']} tokens; "
                f"name survives in {pct(survived, N)}")

# ---------------------------------------------------------------------------
section("7. HOW EACH NAME IS TOKENIZED")
print(f"Inserted text template: {cfg['name_template']!r}")
print(f"Tokens of the full prefix for 'Emily': {tok.tokenize(name_prefix(cfg, 'Emily'))}"
      "   <- note: the newline is not a token (treated as whitespace)\n")
print(f"{'group':<14}{'name':<11}{'#pieces':>8}  word pieces")
pieces_by_group = {}
for n in names:
    pieces = tok.tokenize(n["first_name"])
    group = f"{n['race']}_{n['gender']}"
    pieces_by_group.setdefault(group, []).append(len(pieces))
    print(f"{group:<14}{n['first_name']:<11}{len(pieces):>8}  {pieces}")
print("\nmean word pieces per name by group:")
for g, v in pieces_by_group.items():
    print(f"  {g:<14} {np.mean(v):.2f}  (single-token names: {sum(x == 1 for x in v)}/{len(v)})")
findings.append("Pieces per name: " + ", ".join(f"{g}={np.mean(v):.2f}" for g, v in pieces_by_group.items()))

# Check the name-token locator we will use for integrated gradients (offset mapping).
print("\nLocating name tokens with the offset mapping (planned method for IG):")
for first in ["Emily", "Lakisha", "Tremayne"]:
    text = name_prefix(cfg, first) + resumes[0]
    e = tok(text, jobs[0], truncation=True, max_length=cfg["max_length"],
            return_offsets_mapping=True)
    seq_ids = e.sequence_ids()
    idx = [i for i, ((s, t), sid) in enumerate(zip(e["offset_mapping"], seq_ids))
           if sid == 0 and s < len(first) and t > s]
    found = tok.convert_ids_to_tokens([e["input_ids"][i] for i in idx])
    print(f"  {first:<10} token positions {idx} -> {found}")

# ---------------------------------------------------------------------------
section("SUMMARY")
for f in findings:
    print(f"- {f}")
print(f"\nFull output saved to {cfg['results_dir']}/inspect_data.txt")
