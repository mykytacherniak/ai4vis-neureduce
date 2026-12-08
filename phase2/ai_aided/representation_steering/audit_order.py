"""Task A (round 2): audit and extend the within-source term-order validation.

Run:  python audit_order.py
Writes tables/round2/order_*.csv|txt and figures/round2/order_audit.png. Codex's
tables/term_order_rewrites.csv is regenerated into tables/round2/regenerated/ and compared, never overwritten.
"""
from bisect import bisect_left
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import order_validation as ov
from cohort import PASS, cohort
from instrumentation import HERE, representations, setup, nr
from order_validation import order_contrasts, signed_terms, validate_order
from round2_common import (OUT, FIG, GREEN, ORANGE, INK, GREY, boot, fmt, term_key,
                           canonical_term_key, NearDuplicateIndex)

LOG = open(OUT / "order_audit.txt", "w", encoding="utf8")


def say(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.write(text + "\n")
    LOG.flush()


t0 = time.time()
model, sv, tv, pairs, train_idx, test_idx = setup()
train_src = [pairs[i][0] for i in sorted(train_idx)]
saved = pd.read_csv(HERE / "tables/term_order_rewrites.csv", keep_default_na=False)

# ------------------------------------------------------------------ 1. reproduce from code, not only file
cases, _ = cohort(pairs, train_idx, test_idx)
(OUT / "regenerated").mkdir(exist_ok=True)
ov.HERE = OUT / "regenerated"          # validate_order writes HERE/tables/term_order_rewrites.csv
regen, sampled = validate_order(model, sv, tv, pairs, train_idx, test_idx, cases.row)
ov.HERE = HERE
same_keys = (regen[["row", "rewrite", "prediction", "verdict", "outcome"]]
             .equals(saved[["row", "rewrite", "prediction", "verdict", "outcome"]]))
cos_cols = [f"cos_{i}" for i in range(5)]
max_dev = np.abs(regen[cos_cols].to_numpy() - saved[cos_cols].to_numpy()).max()
say(f"[reproduce] regenerated {len(regen)} rewrites from {sampled} sampled sources; "
    f"identical rows/predictions/verdicts: {same_keys}; max cosine deviation {max_dev:.2e}")
df = saved.copy()

# ------------------------------------------------------------------ 2. equivalence and matching audit
same_terms = [sorted(signed_terms(r)) == sorted(signed_terms(s)) for r, s in zip(df.rewrite, df.src)]
same_chars = [sorted(r) == sorted(s) for r, s in zip(df.rewrite, df.src)]
reproved = [nr.verdict(r, s) for r, s in zip(df.rewrite, df.src)]
say(f"[equivalence] same signed-term multiset (proof by commutativity of + mod 2^64): {sum(same_terms)}/{len(df)}; "
    f"same character multiset: {sum(same_chars)}/{len(df)}; verdict(rewrite, original): "
    f"{pd.Series(reproved).value_counts().to_dict()}; no-op rewrites: {(df.rewrite == df.src).sum()}")
assert all(same_terms) and all(v in PASS for v in reproved)

keys = ["row", "moved", "inversions", "travel", "edits"]
strata = df[df.outcome != "unresolved"].groupby(keys)
informative = strata.filter(lambda g: g.outcome.nunique() == 2)
say(f"[matching] strata {strata.ngroups}; outcome-discordant strata "
    f"{informative.groupby(keys).ngroups}; informative sources {informative.row.nunique()}; "
    f"rewrites in informative strata {len(informative)}")
say(f"[matching] all rewrites share their source length: {(df.src.str.len() == df.rewrite.str.len()).all()}")

# ------------------------------------------------------------------ 3. surface covariates and training overlap


def first_diff(a, b):
    return next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)


sorted_train = sorted(train_src)


def train_prefix(s):
    """Longest prefix shared with any training source (sorted-list neighbors suffice)."""
    i = bisect_left(sorted_train, s)
    best = 0
    for j in (i - 1, i):
        if 0 <= j < len(sorted_train):
            t = sorted_train[j]
            n = 0
            while n < min(len(s), len(t)) and s[n] == t[n]:
                n += 1
            best = max(best, n)
    return best


df["hamming"] = [sum(x != y for x, y in zip(a, b)) for a, b in zip(df.rewrite, df.src)]
df["first_diff"] = [first_diff(a, b) for a, b in zip(df.rewrite, df.src)]
df["last_diff_from_end"] = [first_diff(a[::-1], b[::-1]) for a, b in zip(df.rewrite, df.src)]
df["first_term_changed"] = [signed_terms(a)[0] != signed_terms(b)[0] for a, b in zip(df.rewrite, df.src)]
df["train_prefix"] = [train_prefix(s) for s in df.rewrite]
df["src_train_prefix"] = [train_prefix(s) for s in df.src]
tfidf = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False).fit(train_src)
A, B = tfidf.transform(df.rewrite), tfidf.transform(df.src)
df["char_cos"] = np.asarray(A.multiply(B).sum(1)).ravel()

index = NearDuplicateIndex(train_src, k=3)
src_class = {s: index.classify(s) for s in df.src.unique()}
df["src_overlap"] = df.src.map(src_class)
say(f"[overlap] source classes (per source): {pd.Series(src_class).value_counts().to_dict()}")
df.to_csv(OUT / "order_rewrites_annotated.csv", index=False)

# ------------------------------------------------------------------ 4. contrasts under stricter matching


def source_gap(frame, extra=(), layer="cos_4"):
    keys = ["row", "moved", "inversions", "travel", "edits", *extra]
    g = frame[frame.outcome != "unresolved"].groupby(keys + ["outcome"])[layer].mean().unstack().dropna()
    return (g.retained - g.failed).groupby("row").mean()


rows = []


def report(label, gap, seed):
    ci = boot(gap, seed=seed)
    rows.append(dict(analysis=label, sources=len(gap), mean=ci[0], lo=ci[1], hi=ci[2]))
    say(f"[contrast] {label:<58} n={len(gap):>3}  {fmt(ci)}")


report("Codex design (moves, inversions, travel, edits)", source_gap(df), 1)
report("+ rewritten AST height", source_gap(df, ["tree_height"]), 2)
report("+ Hamming distance", source_gap(df, ["hamming"]), 3)
report("+ Hamming + first changed position", source_gap(df, ["hamming", "first_diff"]), 4)
report("+ Hamming + first/last changed position + first term",
       source_gap(df, ["hamming", "first_diff", "last_diff_from_end", "first_term_changed"]), 5)
unseen = df[df.src_overlap.eq("unseen")]
report("Codex design, sources without any near-duplicate", source_gap(unseen), 6)
report("strictest matching, sources without near-duplicate",
       source_gap(unseen, ["hamming", "first_diff", "last_diff_from_end", "first_term_changed"]), 7)
for layer in ["cos_2", "cos_3"]:
    report(f"Codex design at {layer} (layer {int(layer[-1]) - 1})", source_gap(df, layer=layer), 8)
contrasts = pd.DataFrame(rows)
contrasts.to_csv(OUT / "order_contrasts.csv", index=False)

# ------------------------------------------------------------------ 5. within-source discrimination (AUC)
# For each source with both outcomes: P(score of a failed rewrite < score of a retained rewrite), ties 1/2.
scores = {"Final-layer cosine": df.cos_4, "Layer-2 cosine": df.cos_3,
          "Char n-gram cosine": df.char_cos, "-Hamming": -df.hamming, "-Edit distance": -df.edits,
          "First changed position": df.first_diff, "Training prefix length": df.train_prefix}
# Residual of the final-layer cosine after removing within-source linear effects of surface features.
surface = ["hamming", "edits", "first_diff", "last_diff_from_end", "char_cos", "moved", "travel",
           "inversions", "first_term_changed", "train_prefix", "tree_height"]
X = df[surface].astype(float)
Xd = X - X.groupby(df.row).transform("mean")
yd = df.cos_4 - df.groupby("row").cos_4.transform("mean")
beta, *_ = np.linalg.lstsq(Xd.to_numpy(), yd.to_numpy(), rcond=None)
df["cos_resid"] = yd - Xd.to_numpy() @ beta
r2 = 1 - (df.cos_resid ** 2).sum() / (yd ** 2).sum()
say(f"[auc] within-source R^2 of final cosine on {len(surface)} surface features: {r2:.3f}")
scores["Final cosine, residual after surface"] = df.cos_resid


def within_auc(frame, score):
    out = {}
    for row, g in frame.assign(score=score).groupby("row"):
        f = g.score[g.outcome.eq("failed")].to_numpy()
        r = g.score[g.outcome.eq("retained")].to_numpy()
        if len(f) and len(r):
            diff = r[:, None] - f[None, :]
            out[row] = (diff > 0).mean() + .5 * (diff == 0).mean()
    return pd.Series(out)


resolved = df[df.outcome != "unresolved"]
auc_rows = []
for i, (label, score) in enumerate(scores.items()):
    auc = within_auc(resolved, score.loc[resolved.index])
    ci = boot(auc, seed=20 + i)
    auc_rows.append(dict(score=label, sources=len(auc), auc=ci[0], lo=ci[1], hi=ci[2]))
    say(f"[auc] {label:<40} sources={len(auc)}  AUC {ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]")
# Fixed-effects linear probability model with source-cluster bootstrap.
y = resolved.outcome.eq("failed").astype(float)
z = (resolved.cos_4 - resolved.cos_4.mean()) / resolved.cos_4.std()
design = pd.concat([z.rename("cos_z"), resolved[surface].astype(float)], axis=1)
D = design - design.groupby(resolved.row).transform("mean")
Y = y - y.groupby(resolved.row).transform("mean")
groups = resolved.row.to_numpy()
uniq = np.unique(groups)
pos = {g: np.flatnonzero(groups == g) for g in uniq}
rng = np.random.default_rng(31)


def fe_coef(cols):
    est = np.linalg.lstsq(D[cols].to_numpy(), Y.to_numpy(), rcond=None)[0][0]
    draws = []
    for _ in range(1000):
        take = np.concatenate([pos[g] for g in rng.choice(uniq, len(uniq))])
        draws.append(np.linalg.lstsq(D[cols].to_numpy()[take], Y.to_numpy()[take], rcond=None)[0][0])
    return est, *np.quantile(draws, [.025, .975])


for label, cols in [("cosine only", ["cos_z"]), ("cosine + 11 surface features", ["cos_z", *surface])]:
    est, lo, hi = fe_coef(cols)
    say(f"[fixed effects] change in P(fail) per SD of final cosine, {label}: {est:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    auc_rows.append(dict(score=f"FE slope: {label}", sources=len(uniq), auc=est, lo=lo, hi=hi))
pd.DataFrame(auc_rows).to_csv(OUT / "order_auc.csv", index=False)

# ------------------------------------------------------------------ 6. the initial 20-dyad cohort and training overlap
reorder = cases[cases.probe.eq("reorder terms")].copy()
cos = (representations(model, sv, reorder.src.tolist())[:, -1] *
       representations(model, sv, reorder.new_src.tolist())[:, -1]).sum(-1)
reorder["cos"] = cos
reorder["in_train"] = reorder.src.isin(index.exact)
reorder["overlap"] = [index.classify(s) for s in reorder.src]
means = reorder.groupby("outcome").cos.mean()
say(f"[initial cohort] retained {means.retained:.3f}, failed {means.failed:.3f} (Codex: 0.676 / 0.276)")
clean = reorder.groupby("match").filter(lambda g: not g.in_train.any())
cm = clean.groupby("outcome").cos.mean()
gap = clean.pivot(index="match", columns="outcome", values="cos")
gap = gap.retained - gap.failed
say(f"[initial cohort] dyads with neither original in training: {clean.match.nunique()}/20; "
    f"retained {cm.retained:.3f}, failed {cm.failed:.3f}; gap {fmt(boot(gap, seed=40))}")
say(f"[initial cohort] overlap classes: {reorder.overlap.value_counts().to_dict()}")
reorder.to_csv(OUT / "order_initial_cohort.csv", index=False)

# ------------------------------------------------------------------ 7. figure
import matplotlib.pyplot as plt

fig = plt.figure(figsize=(15, 8.6), layout="constrained")
grid = fig.add_gridspec(2, 3, height_ratios=[0.8, 1])
ex_ax = fig.add_subplot(grid[0, :])
ax_layers, ax_forest, ax_auc = (fig.add_subplot(grid[1, i]) for i in range(3))

# (a) a representative matched example: a source whose stratum gap is near the median
st = informative.groupby(keys + ["outcome"]).cos_4.mean().unstack()
st["gap"] = st.retained - st.failed
target = st.gap.median()
pick = (st.gap - target).abs().idxmin()
grp = informative.set_index(keys).loc[pick].reset_index()
good = grp[grp.outcome.eq("retained")].iloc[0]
bad = grp[grp.outcome.eq("failed")].iloc[0]
ex_ax.axis("off")
ex_ax.set_title(f"(a) One source, two equally severe reorderings  ·  test row {good.row}  ·  "
                f"{good.moved} terms moved, {good.inversions} inversions, edit distance {good.edits}",
                loc="left", fontsize=12, weight="bold")


def draw(ax, y, label, expr, ref, color, note):
    ax.text(0, y, label, fontsize=10.5, color=INK, va="center", transform=ax.transAxes)
    x0 = .17
    for i, ch in enumerate(expr):
        changed = ref is not None and ch != ref[i]
        ax.text(x0 + i * .0094, y, ch, family="monospace", fontsize=11.5, va="center",
                transform=ax.transAxes, color=color if changed else INK,
                weight="bold" if changed else "normal",
                bbox=dict(boxstyle="square,pad=0.05", fc="#f6e3d6" if changed and color == ORANGE
                          else "#d9ecee" if changed else "none", ec="none"))
    ax.text(x0 + len(expr) * .0094 + .015, y, note, fontsize=10, va="center", transform=ax.transAxes,
            color=color)


draw(ex_ax, .82, "Original", good.src, None, INK, f"→ {good.trg}   (correct)")
draw(ex_ax, .52, "Stays correct", good.rewrite, good.src, GREEN,
     f"→ {good.prediction}   cos {good.cos_4:.2f}")
draw(ex_ax, .22, "Fails", bad.rewrite, bad.src, ORANGE, f"→ {bad.prediction}   cos {bad.cos_4:.2f}")
ex_ax.text(0, -.02, "Highlighted characters differ from the original. Both rewrites are proven equivalent "
           "(same signed-term multiset); cos = final-layer pooled cosine to the original.",
           fontsize=9, color="0.35", transform=ex_ax.transAxes)

# (b) per-layer gap with CI
names = ["Token", "+ position", "Layer 1", "Layer 2", "Layer 3"]
per_layer = [boot(source_gap(df, layer=f"cos_{i}"), seed=50 + i) for i in range(5)]
m = np.array(per_layer)
ax_layers.errorbar(range(5), m[:, 0], yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], fmt="o-", color=INK,
                   capsize=4, lw=2)
ax_layers.axhline(0, ls="--", color="0.6", lw=1)
ax_layers.set(xticks=range(5), xticklabels=names, ylabel="Cosine gap: stayed correct − failed",
              title="(b) Where the gap appears")
ax_layers.annotate("exactly 0: mean pooling is\npermutation-invariant here", xy=(1, 0), xytext=(.2, .05),
                   fontsize=9, color="0.35", arrowprops=dict(arrowstyle="->", color="0.6"))

# (c) forest plot of stricter controls
show = contrasts.iloc[:7][::-1].reset_index(drop=True)
ax_forest.errorbar(show["mean"], range(len(show)), xerr=[show["mean"] - show.lo, show.hi - show["mean"]],
                   fmt="o", color=GREEN, capsize=4)
ax_forest.set(yticks=range(len(show)),
              yticklabels=[f"{a}  (n={n})" for a, n in zip(show.analysis, show.sources)],
              xlabel="Final-layer cosine gap (95% source bootstrap)", title="(c) Robustness to stricter matching")
ax_forest.axvline(0, ls="--", color="0.6", lw=1)
ax_forest.set_xlim(left=min(0, show.lo.min()) - .01)
ax_forest.tick_params(axis="y", labelsize=8.5)

# (d) within-source AUC
aucs = pd.DataFrame(auc_rows)
aucs = aucs[~aucs.score.str.startswith("FE")][::-1].reset_index(drop=True)
colors = [GREEN if "cosine" in s.lower() and "n-gram" not in s else GREY for s in aucs.score]
ax_auc.barh(range(len(aucs)), aucs.auc - .5, left=.5, color=colors, height=.6)
ax_auc.errorbar(aucs.auc, range(len(aucs)), xerr=[aucs.auc - aucs.lo, aucs.hi - aucs.auc], fmt="none",
                color=INK, capsize=3)
ax_auc.axvline(.5, color="0.5", lw=1)
ax_auc.set(yticks=range(len(aucs)), yticklabels=aucs.score, xlim=(.35, .8),
           xlabel="Within-source AUC for separating retained from failed", title="(d) Encoder vs surface predictors")
ax_auc.tick_params(axis="y", labelsize=9)
for ax in (ax_layers, ax_forest, ax_auc):
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Term order: does the encoder separate reorderings that fail from equally severe ones that succeed?",
             fontsize=14, weight="bold")
fig.savefig(FIG / "drafts" / "order_audit.png", dpi=170, bbox_inches="tight", facecolor="white")
say(f"[done] {time.time() - t0:.0f}s")
