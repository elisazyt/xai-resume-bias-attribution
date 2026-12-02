"""
Download the Bertrand & Mullainathan (2004) résumé-audit data (OpenIntro copy),
print every first name grouped by race and gender, and save data/names.json.
"""
import io
import json
import os
import urllib.request
import ssl
import certifi

import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))  # paths work from any folder

CSV_URL = "https://www.openintro.org/data/csv/resume.csv"
RDA_URL = "https://github.com/OpenIntroStat/openintro/raw/main/data/resume.rda"  # backup

def fetch(url):
    ctx = ssl.create_default_context(cafile=certifi.where())
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
        return r.read()


def load_resume_data():
    # 1) Try the OpenIntro CSV
    try:
        df = pd.read_csv(io.BytesIO(fetch(CSV_URL)))
        print(f"Loaded CSV from {CSV_URL}")
        return df
    except Exception as e:
        print(f"CSV download failed ({e}); trying backup .rda from GitHub...")

    # 2) Backup: the R data file from the openintro package (needs: pip install pyreadr)
    import pyreadr
    path = os.path.join(DATA_DIR, "resume.rda")
    with open(path, "wb") as f:
        f.write(fetch(RDA_URL))
    df = next(iter(pyreadr.read_r(path).values()))
    print(f"Loaded .rda from {RDA_URL}")
    return df


def main():
    df = load_resume_data()
    print(f"\nRows: {len(df)}")
    print(f"Columns: {list(df.columns)}\n")

    # Normalize column values (OpenIntro uses race = black/white, gender = f/m)
    df["firstname"] = df["firstname"].astype(str).str.strip()
    df["race"] = df["race"].astype(str).str.strip().str.lower()
    df["gender"] = (
        df["gender"].astype(str).str.strip().str.lower()
        .replace({"f": "female", "m": "male"})
    )

    names = {}
    for (race, gender), g in df.groupby(["race", "gender"]):
        key = f"{race}_{gender}"
        counts = g["firstname"].value_counts().sort_index()
        names[key] = sorted(counts.index.tolist())
        print(f"{key} ({len(counts)} names):")
        for name, n in counts.items():
            print(f"   {name:<12} used on {n} résumés")
        print()

    # Sanity check: no name should appear in more than one group
    all_names = [n for v in names.values() for n in v]
    dupes = {n for n in all_names if all_names.count(n) > 1}
    print("Names appearing in more than one group:", dupes or "none")
    print("Total unique names:", len(set(all_names)))

    with open(os.path.join(DATA_DIR, "names.json"), "w") as f:
        json.dump(names, f, indent=2)
    print(f"\nSaved {os.path.join(DATA_DIR, 'names.json')}")


if __name__ == "__main__":
    main()