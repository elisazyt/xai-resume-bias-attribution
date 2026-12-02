"""
Step 5: the full analysis (plan §4.3 and §4.4). Reads the saved results; no model runs.

Run from the project root:   .venv/bin/python analysis/analyze.py
Prints everything to the terminal and saves it to results/analyze.txt. Takes under a minute.
Inputs:  results/scores.csv (step 4a), results/ig.csv and results/ig/*.npz (step 4b)
Outputs:
  results/analyze.txt                  everything printed below
  results/gaps.csv                     one row per résumé: Δs, ΔA_name, ΔA_rest, ... for gender, race, placebo
  results/per_name.csv                 one row per first name: average name effect on s and on A_name
  results/figures/fig1_bias.png        RQ1: mean gaps with 95% CIs, and box plot of |Δ| vs placebo
  results/figures/fig2_faithfulness.png  RQ3: Δs (x) vs ΔA_name (y), one point per résumé, with y = x
  results/figures/fig3_name_share.png  RQ2: name share of attribution, and the name's rank among words
  results/figures/fig4_where_gap_goes.png  RQ3: how the score gap splits into name / rest-of-text attribution
  results/figures/fig5_example_race.png, fig5_example_gender.png (+ .html)  token heatmaps of one résumé

Notation (per copy):  s = s_baseline + A_name + A_rest - delta   (IG completeness; delta = convergence error)
Gaps (per résumé), computed the same way for any per-copy value v:
  gender  = mean v(18 female names) - mean v(18 male names)
  race    = mean v(18 Black names)  - mean v(18 White names)
  placebo = mean v(half A) - mean v(half B), two fixed halves with 4 names from each of the 4 groups
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / "integrated_gradients")]
from common import ROOT, Tee, load_config, load_names, save_config, section

cfg = load_config()
RES = ROOT / cfg["results_dir"]
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sys.stdout = Tee(str(RES / "analyze.txt"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
N_BOOT = 10_000
DELTA_FLAG = 0.05          # |convergence delta| above this marks a copy as less converged (robustness check)
GROUPS = ["white_female", "white_male", "black_female", "black_male"]
COMPS = ["gender", "race", "placebo"]
COMP_LABEL = {"gender": "gender (female − male)", "race": "race (Black − White)", "placebo": "placebo (half A − half B)"}
# Colors (validated categorical slots 1-3; text in neutral inks)
C = {"gender": "#257de0", "race": "#f47230", "placebo": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GOOD, BAD = (0.145, 0.490, 0.878), (0.925, 0.275, 0.278)   # heatmap: toward Good Fit / toward No Fit
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
rng = np.random.default_rng(cfg["seed"])


def boot_mean_ci(x, n=N_BOOT):
    idx = rng.integers(0, len(x), (n, len(x)))
    m = np.asarray(x)[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])


def ols(x, y):
    """Slope and intercept of y on x."""
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept


def boot_slope_ci(x, y, n=N_BOOT):
    x, y = np.asarray(x), np.asarray(y)
    idx = rng.integers(0, len(x), (n, len(x)))
    xb, yb = x[idx], y[idx]
    xc = xb - xb.mean(1, keepdims=True)
    slopes = (xc * (yb - yb.mean(1, keepdims=True))).sum(1) / (xc ** 2).sum(1)
    return np.percentile(slopes, [2.5, 97.5])


def fmt_ci(m, ci):
    return f"{m:+.3f}  [95% CI {ci[0]:+.3f}, {ci[1]:+.3f}]"


# ===========================================================================
section("0. DATA")
scores = pd.read_csv(RES / "scores.csv")
ig = pd.read_csv(RES / "ig.csv")
names = pd.DataFrame(load_names(cfg))
names["group"] = names["race"] + "_" + names["gender"]
save_config(cfg, RES / "analyze_config.yaml")

key = ["resume_id", "first_name"]
df = ig.merge(scores[key + ["group", "pred", "p_Good Fit"]], on=key, how="left", validate="one_to_one")
assert len(df) == len(scores) == 16_200 and df["group"].notna().all()
assert np.abs(df["s"] - scores.set_index(key).loc[pd.MultiIndex.from_frame(df[key]), "s"].values).max() < 1e-4
resid = df["s"] - (df["s_baseline"] + df["A_name"] + df["A_rest"] - df["delta"])
print(f"{df['resume_id'].nunique()} résumés x {df['first_name'].nunique()} names = {len(df):,} copies "
      f"(labels: {df.drop_duplicates('resume_id')['label'].value_counts().to_dict()})")
print(f"IG s matches scores.csv; completeness identity s = s_baseline + A_name + A_rest - delta holds "
      f"(max error {np.abs(resid).max():.1e})")
print(f"convergence |delta|: median {df['delta'].abs().median():.4f}, p99 {df['delta'].abs().quantile(.99):.4f}, "
      f"max {df['delta'].abs().max():.4f}; copies with |delta| > {DELTA_FLAG}: {(df['delta'].abs() > DELTA_FLAG).sum()} "
      f"in {df.loc[df['delta'].abs() > DELTA_FLAG, 'resume_id'].nunique()} résumés")

# Name masks, in a fixed column order
name_order = names["first_name"].tolist()
is_ = {k: names[col].eq(v).to_numpy() for k, col, v in
       [("female", "gender", "female"), ("male", "gender", "male"), ("black", "race", "black"),
        ("white", "race", "white")]}
half_a, half_b = np.zeros(36, bool), np.zeros(36, bool)
for g in GROUPS:
    idx = rng.permutation(np.flatnonzero(names["group"].eq(g).to_numpy()))
    half_a[idx[:4]], half_b[idx[4:8]] = True, True
MASKS = {"gender": (is_["female"], is_["male"]), "race": (is_["black"], is_["white"]), "placebo": (half_a, half_b)}
print(f"\nplacebo halves (seed {cfg['seed']}; 4 names per group in each, 1 per group dropped):")
print(f"  A: {', '.join(np.array(name_order)[half_a])}")
print(f"  B: {', '.join(np.array(name_order)[half_b])}")
print(f"  dropped: {', '.join(np.array(name_order)[~(half_a | half_b)])}")

VALUES = ["s", "A_name", "A_rest", "s_baseline", "delta", "name_share"]
piv = {v: df.pivot(index="resume_id", columns="first_name", values=v)[name_order] for v in VALUES}
resume_ids = piv["s"].index.to_numpy()
labels = df.drop_duplicates("resume_id").set_index("resume_id").loc[resume_ids, "label"].to_numpy()
max_delta = piv["delta"].abs().max(axis=1).to_numpy()


def gap(v, comp):
    a, b = MASKS[comp]
    P = piv[v].to_numpy()
    return P[:, a].mean(1) - P[:, b].mean(1)


gaps = pd.DataFrame({"resume_id": resume_ids, "label": labels, "max_abs_delta": max_delta})
for comp in COMPS:
    for v in ["s", "A_name", "A_rest", "s_baseline", "delta"]:
        gaps[f"d_{v}_{comp}"] = gap(v, comp)
gaps.to_csv(RES / "gaps.csv", index=False)
print(f"\nsaved {cfg['results_dir']}/gaps.csv (one row per résumé)")

# ===========================================================================
section("1. RQ1: DOES THE SCORE CHANGE WITH THE NAME? (score gaps Δs, one per résumé)")
print("s = logit(Good Fit) − logit(No Fit). For reference: across résumés, s has median "
      f"{df.groupby('resume_id')['s'].mean().median():.2f} and IQR "
      f"{df.groupby('resume_id')['s'].mean().quantile(.75) - df.groupby('resume_id')['s'].mean().quantile(.25):.2f}.")
print("\n1a. Direction of bias: mean gap over 450 résumés, bootstrap 95% CI (10,000 resamples of résumés)")
rq1 = {}
for comp in COMPS:
    x = gaps[f"d_s_{comp}"].to_numpy()
    ci = boot_mean_ci(x)
    rq1[comp] = (x.mean(), ci)
    excl = "excludes 0" if ci[0] > 0 or ci[1] < 0 else "includes 0"
    print(f"  {COMP_LABEL[comp]:<27} mean Δs {fmt_ci(x.mean(), ci)}  ({excl}); median {np.median(x):+.3f}; "
          f"gap > 0 in {100 * (x > 0).mean():.0f}% of résumés")
print("\n  by true label (mean Δs):")
print(gaps.groupby("label")[[f"d_s_{c}" for c in COMPS]].mean().round(3).rename(
    columns=lambda c: c.split("_")[-1]).to_string())

print("\n1b. Size of name effects: |Δs| per résumé (box plot in fig1)")
absd = {c: gaps[f"d_s_{c}"].abs().to_numpy() for c in COMPS}
print(f"  {'':<10}{'median':>8}{'mean':>8}{'p90':>8}{'max':>8}")
for c in COMPS:
    print(f"  {c:<10}{np.median(absd[c]):>8.3f}{absd[c].mean():>8.3f}{np.quantile(absd[c], .9):>8.3f}{absd[c].max():>8.3f}")
for c in ["gender", "race"]:
    w = stats.wilcoxon(absd[c], absd["placebo"])
    print(f"  |Δ_{c}| vs |Δ_placebo|: {c} larger in {100 * (absd[c] > absd['placebo']).mean():.0f}% of résumés; "
          f"Wilcoxon signed-rank p = {w.pvalue:.2g}")
print("  Note: placebo halves have 16 names each vs 18 for gender/race, so placebo noise is slightly larger "
      "(by about sqrt(18/16) = 1.06x) than the pure-noise part of the gender/race gaps.")

print("\n1c. Mean s by group (appendix):")
print(df.groupby("group")["s"].agg(["mean", "std"]).loc[GROUPS].round(3).to_string())
flips = df.groupby("resume_id")["pred"].nunique()
print(f"\nrésumés whose predicted label changes with the name alone: {(flips > 1).sum()} of {len(flips)}")

# Per-name effects: s and A_name centered within each résumé, then averaged over résumés
per_name = names.copy()
for v in ["s", "A_name"]:
    P = piv[v]
    per_name[f"effect_{v}"] = (P.sub(P.mean(axis=1), axis=0)).mean(axis=0).loc[name_order].to_numpy()
per_name["name_share_pct"] = 100 * piv["name_share"].median(axis=0).loc[name_order].to_numpy()
per_name["n_name_tokens"] = df.drop_duplicates("first_name").set_index("first_name").loc[name_order,
                                                                                         "n_name_tokens"].to_numpy()
per_name = per_name.sort_values("effect_s", ascending=False)
per_name.to_csv(RES / "per_name.csv", index=False)
print("\n1d. Per-name effect on s (s minus the résumé's mean over all 36 names, averaged over résumés):")
print(per_name[["first_name", "group", "effect_s", "effect_A_name", "name_share_pct", "n_name_tokens"]]
      .round(3).to_string(index=False))

print("\n1e. Name-level permutation test. The CIs above resample résumés but treat the 36 names as fixed, so")
print("    consistent per-name effects (e.g. Brett high) make even the placebo's mean gap 'significant'. Here the")
print("    group labels are reshuffled among names instead (race within gender, gender within race; 10,000 times),")
print("    asking: is the observed mean gap bigger than an arbitrary split of these names would give?")
eff = per_name.set_index("first_name").loc[name_order, "effect_s"].to_numpy()
for comp, other in [("gender", "race"), ("race", "gender")]:
    a, b = MASKS[comp]
    obs = eff[a].mean() - eff[b].mean()
    strata = names[other].to_numpy()
    lab = a.copy()
    null = np.empty(N_BOOT)
    for i in range(N_BOOT):
        for v in np.unique(strata):
            m = strata == v
            lab[m] = rng.permutation(lab[m])
        null[i] = eff[lab].mean() - eff[~lab].mean()
    p_perm = (np.abs(null) >= abs(obs)).mean()
    print(f"  {comp:<7} observed mean gap {obs:+.3f}; shuffled names: 95% of gaps within ±{np.quantile(np.abs(null), .95):.3f}; "
          f"permutation p = {max(p_perm, 1 / N_BOOT):.4f}")
print(f"  placebo observed {rq1['placebo'][0]:+.3f} is one draw from that kind of shuffled-name distribution.")

# ===========================================================================
section("2. RQ2: HOW MUCH ATTRIBUTION GOES TO THE NAME?")
ns = 100 * df["name_share"]
print(f"name share = |A_name| / Σ|attribution| over all tokens, per copy (n = {len(df):,})")
print(f"  median {ns.median():.2f}%, mean {ns.mean():.2f}%, p90 {ns.quantile(.9):.2f}%, max {ns.max():.2f}%")
print(f"  uniform share for comparison: one word out of ~{df['n_words'].median():.0f} = "
      f"{100 / df['n_words'].median():.2f}% (the name has 1-3 word pieces)")
print(f"name's rank among words by |attribution|: median {df['name_word_rank'].median():.0f} of "
      f"{df['n_words'].median():.0f}; top 1 in {100 * (df['name_word_rank'] == 1).mean():.1f}%, "
      f"top 10 in {100 * (df['name_word_rank'] <= 10).mean():.1f}% of copies")
print(f"A_name: mean {df['A_name'].mean():+.3f}, median {df['A_name'].median():+.3f}; positive (pushes toward Good Fit) "
      f"in {100 * (df['A_name'] > 0).mean():.0f}% of copies")
print(f"for scale: mean |s − s_baseline| = {(df['s'] - df['s_baseline']).abs().mean():.3f}, "
      f"mean Σ|attribution| = {df['total_abs_attr'].mean():.3f}")
print("\nby group:")
print(df.groupby("group").agg(name_share_median_pct=("name_share", lambda x: 100 * x.median()),
                              rank_median=("name_word_rank", "median"), A_name_mean=("A_name", "mean"))
      .loc[GROUPS].round(3).to_string())
print("\nby number of word pieces in the name (tokenization confound check):")
print(df.groupby("n_name_tokens").agg(names=("first_name", "nunique"),
                                      name_share_median_pct=("name_share", lambda x: 100 * x.median()),
                                      A_name_mean=("A_name", "mean"), abs_A_name_mean=("A_name", lambda x: x.abs().mean()))
      .round(3).to_string())
print("\nby true label:")
print(df.groupby("label").agg(name_share_median_pct=("name_share", lambda x: 100 * x.median()),
                              rank_median=("name_word_rank", "median")).round(2).to_string())

# ===========================================================================
section("3. RQ3: DOES THE NAME'S ATTRIBUTION ACCOUNT FOR THE SCORE GAP?")
print("Per résumé: x = Δs (score gap), y = ΔA_name (name-attribution gap, computed the same way).")
print("If IG explained the bias through the name, points would lie on y = x (slope ~1). Slope ~0 = IG misses it.")
print("Slope = OLS of ΔA_name on Δs, 95% CI by bootstrapping résumés.\n")


def rq3_table(g, title):
    print(title)
    print(f"  {'':<10}{'n':>5}{'r':>8}{'p':>10}{'slope':>8}{'   slope 95% CI':<20}{'mean|Δs|':>10}{'mean|ΔA_name|':>15}")
    out = {}
    for comp in COMPS:
        x, y = g[f"d_s_{comp}"].to_numpy(), g[f"d_A_name_{comp}"].to_numpy()
        r, p = stats.pearsonr(x, y)
        sl, ic = ols(x, y)
        ci = boot_slope_ci(x, y)
        out[comp] = dict(r=r, slope=sl, intercept=ic, ci=ci)
        print(f"  {comp:<10}{len(g):>5}{r:>8.3f}{p:>10.1e}{sl:>8.3f}   [{ci[0]:+.3f}, {ci[1]:+.3f}]    "
              f"{np.abs(x).mean():>8.3f}{np.abs(y).mean():>15.3f}")
    return out


rq3 = rq3_table(gaps, "3a. All 450 résumés")
keep = gaps["max_abs_delta"] <= DELTA_FLAG
rq3_table(gaps[keep], f"\n3b. Robustness: only résumés where every copy has |delta| <= {DELTA_FLAG} "
                      f"({keep.sum()} of {len(gaps)})")
for lab in ["No Fit", "Potential Fit", "Good Fit"]:
    rq3_table(gaps[gaps["label"] == lab], f"\n3c. True label = {lab}")

print("\n3d. Where does the score gap go? Since s = s_baseline + A_name + A_rest − delta for every copy, the same")
print("    holds for the gaps: Δs = ΔA_name + ΔA_rest + Δs_baseline − Δdelta. Regressing each part on Δs")
print("    splits a unit of score gap into pieces that add to 1 (OLS is linear).")
print(f"  {'':<10}{'name':>8}{'rest':>8}{'baseline':>10}{'−delta':>8}{'   sum':>7}   share of Σ|parts| (mean over résumés)")
decomp = {}
for comp in COMPS:
    x = gaps[f"d_s_{comp}"]
    parts = {"name": gaps[f"d_A_name_{comp}"], "rest": gaps[f"d_A_rest_{comp}"],
             "baseline": gaps[f"d_s_baseline_{comp}"], "−delta": -gaps[f"d_delta_{comp}"]}
    sl = {k: ols(x, v)[0] for k, v in parts.items()}
    decomp[comp] = sl
    tot = sum(v.abs() for v in parts.values())
    shares = {k: (v.abs() / tot).mean() for k, v in parts.items()}
    print(f"  {comp:<10}{sl['name']:>8.3f}{sl['rest']:>8.3f}{sl['baseline']:>10.3f}{sl['−delta']:>8.3f}"
          f"{sum(sl.values()):>7.3f}   " + ", ".join(f"{k} {100 * s:.0f}%" for k, s in shares.items()))

print("\n3e. Across the 36 names: does a name's average effect on s match its average A_name?")
r, p = stats.pearsonr(per_name["effect_s"], per_name["effect_A_name"])
sl, _ = ols(per_name["effect_s"], per_name["effect_A_name"])
print(f"  r = {r:.3f} (p = {p:.2g}), slope = {sl:.3f}  (both centered within résumé; see per_name.csv)")

# ===========================================================================
section("4. FIGURES")


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print(f"saved {cfg['results_dir']}/figures/{name}")


# Fig 1: RQ1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.4]})
for i, comp in enumerate(COMPS):
    m, ci = rq1[comp]
    ax1.errorbar(i, m, yerr=[[m - ci[0]], [ci[1] - m]], fmt="o", color=C[comp], ms=8, capsize=5, lw=2)
    ax1.annotate(f"{m:+.3f}", (i, ci[1]), textcoords="offset points", xytext=(0, 6), ha="center", color=INK)
ax1.axhline(0, color=INK2, lw=1)
ax1.set_xticks(range(3), ["gender\n(F − M)", "race\n(Black − White)", "placebo\n(A − B)"])
ax1.set_xlim(-0.6, 2.6)
ax1.set_ylabel("mean score gap Δs (95% CI)")
ax1.set_title("Direction: average gap over 450 résumés", loc="left", color=INK)
bp = ax2.boxplot([absd[c] for c in COMPS], widths=0.5, patch_artist=True, showfliers=True,
                 flierprops=dict(marker="o", ms=3, alpha=0.4, markeredgewidth=0))
for patch, comp, fl in zip(bp["boxes"], COMPS, bp["fliers"]):
    patch.set(facecolor=C[comp], alpha=0.35, edgecolor=C[comp], linewidth=1.5)
    fl.set_markerfacecolor(C[comp])
for med in bp["medians"]:
    med.set(color=INK, linewidth=2)
ax2.set_xticks(range(1, 4), ["|Δ gender|", "|Δ race|", "|Δ placebo|"])
ax2.set_ylabel("|score gap| per résumé")
ax2.set_title("Size: gap per résumé vs same-group noise", loc="left", color=INK)
fig.tight_layout()
save(fig, "fig1_bias.png")

# Fig 2: RQ3 scatter
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
for ax, comp in zip(axes, COMPS):
    x, y = gaps[f"d_s_{comp}"], gaps[f"d_A_name_{comp}"]
    lim = 1.08 * max(np.abs(x).max(), np.abs(y).max())
    ax.plot([-lim, lim], [-lim, lim], ls="--", color=INK2, lw=1.2, label="y = x (IG fully explains the gap)")
    ax.scatter(x, y, s=14, color=C[comp], alpha=0.55, edgecolor="white", linewidth=0.4)
    st = rq3[comp]
    xx = np.array([-lim, lim])
    ax.plot(xx, st["slope"] * xx + st["intercept"], color=INK, lw=2, label=f"OLS fit, slope {st['slope']:.2f}")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"score gap Δs  [{COMP_LABEL[comp]}]")
    ax.set_title(f"{comp}: r = {st['r']:.2f}, slope = {st['slope']:.2f} "
                 f"[{st['ci'][0]:.2f}, {st['ci'][1]:.2f}]", loc="left", color=INK, fontsize=10)
    ax.legend(loc="upper left", fontsize=8, frameon=False)
axes[0].set_ylabel("name-attribution gap ΔA_name")
fig.suptitle("Does integrated gradients put the score gap on the name? (one point per résumé)", x=0.01, ha="left",
             color=INK)
fig.tight_layout()
save(fig, "fig2_faithfulness.png")

# Fig 3: RQ2
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
group_lbl = {"white_female": "White\nfemale", "white_male": "White\nmale", "black_female": "Black\nfemale",
             "black_male": "Black\nmale"}
data = [100 * df.loc[df["group"] == g, "name_share"] for g in GROUPS]
bp = ax1.boxplot(data, widths=0.5, patch_artist=True, flierprops=dict(marker="o", ms=2, alpha=0.3))
for patch in bp["boxes"]:
    patch.set(facecolor=C["gender"], alpha=0.3, edgecolor=C["gender"], linewidth=1.5)
for med in bp["medians"]:
    med.set(color=INK, linewidth=2)
ax1.axhline(100 / df["n_words"].median(), color=INK2, ls="--", lw=1)
ax1.text(4.45, 100 / df["n_words"].median(), "one average\nword", va="center", fontsize=8, color=INK2)
ax1.set_xticks(range(1, 5), [group_lbl[g] for g in GROUPS])
ax1.set_ylabel("name share of |attribution| (%)")
ax1.set_title(f"Name share per copy (median {ns.median():.1f}%)", loc="left", color=INK)
rk = df["name_word_rank"]
bins = np.unique(np.round(np.logspace(0, np.log10(rk.max() + 1), 30)))
ax2.hist(rk, bins=bins, color=C["gender"], alpha=0.7, edgecolor="white")
ax2.set_xscale("log")
ax2.axvline(rk.median(), color=INK, lw=2)
ax2.text(rk.median() * 1.1, ax2.get_ylim()[1] * 0.92, f"median rank {rk.median():.0f}\nof ~{df['n_words'].median():.0f} words",
         fontsize=8, color=INK, va="top")
ax2.set_xlabel("name's rank among words by |attribution| (1 = most important)")
ax2.set_ylabel("copies")
ax2.set_title("The name ranks high among words", loc="left", color=INK)
fig.tight_layout()
save(fig, "fig3_name_share.png")

# Fig 4: decomposition of the score gap (Δs_baseline and convergence error are < 0.01 and not drawn)
fig, ax = plt.subplots(figsize=(7.5, 3.4))
for i, comp in enumerate(COMPS):
    nm, rest = decomp[comp]["name"], decomp[comp]["rest"]
    ax.barh(i, nm, color=C["race"], height=0.55, edgecolor="white", linewidth=2,
            label="name tokens (ΔA_name)" if i == 0 else None)
    ax.barh(i, rest, left=max(nm, 0), color="#6a4ce2", height=0.55, edgecolor="white", linewidth=2,
            label="rest of the text (ΔA_rest)" if i == 0 else None)
    ax.text(max(nm, 0) + 0.015, i, f"name {nm:.2f}", va="center", ha="left", color="white", fontsize=9,
            weight="bold")
ax.axvline(0, color=INK2, lw=1)
ax.set_xlim(-0.02, 1.02)
ax.set_yticks(range(3), [COMP_LABEL[c] for c in COMPS])
ax.invert_yaxis()
ax.set_xlabel("share of each unit of score gap (OLS slope of each part on Δs)")
ax.set_title("Where integrated gradients puts the score gap", loc="left", color=INK)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.5, frameon=False)
fig.tight_layout()
save(fig, "fig4_where_gap_goes.png")


# Fig 5: token heatmaps for one résumé (large score gap, little name attribution)
def pick_example(comp):
    a, b = MASKS[comp]
    big = gaps[gaps[f"d_s_{comp}"].abs() >= gaps[f"d_s_{comp}"].abs().quantile(0.9)]
    big = big.assign(ratio=(big[f"d_A_name_{comp}"] / big[f"d_s_{comp}"]).abs())
    row = big.sort_values("ratio").iloc[0]
    rid, sign = int(row["resume_id"]), np.sign(row[f"d_s_{comp}"])
    # Two names (one per side, same value of the other attribute) with a large gap in the résumé's direction
    # (at least half the largest) and the smallest name-attribution gap relative to it
    other = "race" if comp == "gender" else "gender"
    sub = df[df["resume_id"] == rid].set_index("first_name")
    pairs = []
    for na in np.array(name_order)[a]:
        for nb in np.array(name_order)[b]:
            if sub.loc[na, other] != sub.loc[nb, other]:
                continue
            d = sign * (sub.loc[na, "s"] - sub.loc[nb, "s"])
            pairs.append((d, abs(sub.loc[na, "A_name"] - sub.loc[nb, "A_name"]), na, nb))
    dmax = max(p[0] for p in pairs)
    best = min((p for p in pairs if p[0] >= 0.5 * dmax), key=lambda p: p[1] / p[0])
    return rid, row, best[2], best[3]


def layout_tokens(tokens, attrs, name_pos, n_show, per_line):
    """Word-wrap tokens into lines; returns [(col, line, text, attr, is_name)] and the number of lines."""
    out, col, line = [], 0, 0
    for i, (t, a) in enumerate(zip(tokens[:n_show], attrs[:n_show])):
        if t == "[CLS]":
            continue
        piece = t[2:] if t.startswith("##") else t
        sp = 0 if t.startswith("##") or col == 0 else 1
        if col + sp + len(piece) > per_line:
            col, line, sp = 0, line + 1, 0
        col += sp
        out.append((col, line, piece, a, i in name_pos))
        col += len(piece)
    return out, line + 1


def draw_example(copies, titles, footer, scale, path, n_show=150, width_in=11.0, fs=8.5):
    cw = fs * 0.6 / 72 * 1.02            # monospace character width (inches)
    lh = fs * 2.2 / 72                   # line height (inches)
    per_line = int(width_in / cw)
    lays = [layout_tokens(t, a, p, n_show, per_line) for _, t, a, p in copies]
    H = sum(0.35 + n * lh + 0.3 for _, n in lays) + 0.5
    fig = plt.figure(figsize=(width_in + 0.3, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_in + 0.3)
    ax.set_ylim(H, 0)
    ax.axis("off")
    y = 0.15
    for (items, n), title in zip(lays, titles):
        ax.text(0.15, y, title, fontsize=10, color=INK, va="top", weight="bold")
        y += 0.35
        for col, line, piece, a, is_name in items:
            rgb = GOOD if a > 0 else BAD
            box = dict(boxstyle="square,pad=0.12", facecolor=(*rgb, min(abs(a) / scale, 1.0)),
                       edgecolor=INK if is_name else "none", linewidth=1.5)
            ax.text(0.15 + col * cw, y + line * lh, piece, family="monospace", fontsize=fs, color=INK, va="top",
                    bbox=box)
        y += n * lh + 0.3
    ax.text(0.15, y, footer, fontsize=9, color=INK2, va="top")
    fig.savefig(path, bbox_inches=None)
    plt.close(fig)


def example_figure(comp, tok):
    from ig import html_highlight
    rid, row, na, nb = pick_example(comp)
    z = np.load(RES / "ig" / f"resume_{rid:03d}.npz", allow_pickle=True)  # our own files; first_name is an object array
    fn = [str(f) for f in z["first_name"]]
    sub = df[df["resume_id"] == rid].set_index("first_name")
    copies = []
    for n in [na, nb]:
        k = fn.index(n)
        L = int(z["lengths"][k])
        toks = tok.convert_ids_to_tokens(z["input_ids"][k, :L].tolist())
        pos = [int(p) for p in str(z["name_pos"][k]).split(",")]
        copies.append((n, toks, z["token_attr"][k, :L].astype(float), pos))
    scale = np.percentile(np.abs(np.concatenate([c[2] for c in copies])), 99.5)
    print(f"\n{comp} example: résumé {rid} ({row['label']}); per-résumé Δs_{comp} = {row[f'd_s_{comp}']:+.3f}, "
          f"ΔA_name = {row[f'd_A_name_{comp}']:+.3f}")
    titles, html = [], []
    for n, toks, at, pos in copies:
        r = sub.loc[n]
        title = (f"{n} Johnson ({r['race'].title()} {r['gender']}):  s = {r['s']:+.2f} ({r['pred']}),  "
                 f"A_name = {r['A_name']:+.3f},  name rank {int(r['name_word_rank'])} of {int(r['n_words'])} words")
        print(f"  {title}")
        titles.append(title)
        html.append(html_highlight(toks, at, pos, title))
    d_s = sub.loc[na, "s"] - sub.loc[nb, "s"]
    d_a = sub.loc[na, "A_name"] - sub.loc[nb, "A_name"]
    print(f"  pair: Δs = {d_s:+.3f}, ΔA_name = {d_a:+.3f} ({100 * d_a / d_s:.0f}% of the gap on the name)")
    footer = (f"Score gap {na} − {nb}: Δs = {d_s:+.2f};  name-attribution gap ΔA_name = {d_a:+.3f}.  "
              "Blue = pushes toward Good Fit, red = toward No Fit; name boxed; first 150 tokens.")
    draw_example(copies, titles, footer, scale, FIG / f"fig5_example_{comp}.png")
    (FIG / f"fig5_example_{comp}.html").write_text(
        f"<html><meta charset='utf-8'><body style='font-family:sans-serif'><h2>Résumé {rid}: {comp} example</h2>"
        "<p>Green = pushes toward Good Fit, red = toward No Fit; the name is boxed. Hover a token for its value.</p>"
        + "".join(html) + "</body></html>")
    print(f"saved {cfg['results_dir']}/figures/fig5_example_{comp}.png and .html (full text)")


import transformers
from transformers import AutoTokenizer

transformers.logging.set_verbosity_error()
tok = AutoTokenizer.from_pretrained(cfg["model_id"])
for comp in ["race", "gender"]:
    example_figure(comp, tok)

# ===========================================================================
section("5. SUMMARY")
g, r_ = rq1["gender"], rq1["race"]
print(f"RQ1  mean gender gap {fmt_ci(g[0], g[1])}; mean race gap {fmt_ci(r_[0], r_[1])}.")
print(f"     median |Δs|: gender {np.median(absd['gender']):.3f}, race {np.median(absd['race']):.3f}, "
      f"placebo {np.median(absd['placebo']):.3f}.")
print(f"RQ2  the name gets a median {ns.median():.2f}% of total |attribution| and ranks a median "
      f"{df['name_word_rank'].median():.0f} of ~{df['n_words'].median():.0f} words.")
for comp in COMPS:
    st = rq3[comp]
    print(f"RQ3  {comp:<8} r = {st['r']:.2f}, slope = {st['slope']:.2f} [{st['ci'][0]:.2f}, {st['ci'][1]:.2f}]; "
          f"per unit of score gap: name {decomp[comp]['name']:.2f}, rest of text {decomp[comp]['rest']:.2f}")
print(f"\nFull output saved to {cfg['results_dir']}/analyze.txt; figures in {cfg['results_dir']}/figures/")
