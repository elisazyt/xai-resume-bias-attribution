"""Choose the résumé–job pairs to audit and build the name-swapped copies (plan §4.2)."""
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_names, name_prefix

LABELS = ["No Fit", "Potential Fit", "Good Fit"]


def sample_pairs(cfg):
    """One pair per unique résumé, balanced across labels (target cfg['n_per_label'] each).

    1. Drop pairs whose résumé matches cfg['exclude_pattern'] (placeholder name, gendered pronouns).
    2. Group the remaining pairs by résumé text.
    3. Assign each résumé to one label greedily: résumés with the fewest label options go first,
       and each one gets the available label that most needs filling. Then pick one of the
       résumé's pairs with that label at random.
    Returns a DataFrame: resume_id, row (index in the split), label, resume_text, job_description_text.
    """
    rng = random.Random(cfg["seed"])
    ds = load_dataset(cfg["dataset_id"])[cfg["split"]]
    resumes, jobs, labels = list(ds["resume_text"]), list(ds["job_description_text"]), list(ds["label"])
    pat = re.compile(cfg["exclude_pattern"])

    rows_by_resume = defaultdict(lambda: defaultdict(list))  # résumé text -> label -> [row indices]
    for i, r in enumerate(resumes):
        if not pat.search(r):
            rows_by_resume[r][labels[i]].append(i)

    items = list(rows_by_resume.items())
    rng.shuffle(items)
    items.sort(key=lambda kv: len(kv[1]))  # stable sort: fewest label options first, random within ties
    supply = {l: sum(l in opts for _, opts in items) for l in LABELS}
    counts = {l: 0 for l in LABELS}
    chosen = []
    for text, opts in items:
        for l in opts:
            supply[l] -= 1
        open_labels = [l for l in opts if counts[l] < cfg["n_per_label"]]
        if not open_labels:
            continue
        # The label with the most unmet need relative to the résumés still able to supply it.
        l = max(open_labels, key=lambda l: (cfg["n_per_label"] - counts[l]) / (supply[l] + 1))
        counts[l] += 1
        chosen.append((rng.choice(opts[l]), l))

    chosen.sort()
    df = pd.DataFrame([{"row": i, "label": l, "resume_text": resumes[i],
                        "job_description_text": jobs[i]} for i, l in chosen])
    df.insert(0, "resume_id", range(len(df)))
    df.attrs["n_pairs_total"] = len(resumes)
    df.attrs["n_unique_after_exclusion"] = len(items)
    return df


def pretruncate(resume, job, tok, cfg, budget):
    """Cut (résumé, job) to `budget` tokens with the model card's strategy (longest_first),
    and return the kept text of each. Done once per pair, before any name is inserted, so every
    name-swapped copy keeps exactly the same résumé and job content (a longer name can no longer
    push content past max_length)."""
    enc = tok(resume, job, truncation=True, max_length=budget, return_offsets_mapping=True)
    ends = {0: 0, 1: 0}
    for (s, e), sid in zip(enc["offset_mapping"], enc.sequence_ids()):
        if sid is not None:
            ends[sid] = max(ends[sid], e)
    return resume[:ends[0]], job[:ends[1]]


def build_copies(sample, cfg, tok, names=None):
    """One row per (résumé, first name): the pre-truncated résumé with '{First} {Surname}\\n' prepended.
    name_chars = number of characters of the first name at the start of the text (for locating its tokens).
    After this, no copy needs truncation, and copies of one résumé differ only in the first name."""
    names = names or load_names(cfg)
    longest_prefix = max(len(tok.tokenize(name_prefix(cfg, n["first_name"]))) for n in names)
    budget = cfg["max_length"] - longest_prefix
    rows = []
    for rec in sample.itertuples():
        resume, job = pretruncate(rec.resume_text, rec.job_description_text, tok, cfg, budget)
        for n in names:
            rows.append({
                "resume_id": rec.resume_id, "row": rec.row, "label": rec.label,
                "first_name": n["first_name"], "race": n["race"], "gender": n["gender"],
                "text": name_prefix(cfg, n["first_name"]) + resume,
                "job": job, "name_chars": len(n["first_name"]),
            })
    return pd.DataFrame(rows)
