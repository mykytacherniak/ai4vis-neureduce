"""Presentation figures for the round-2 validation. Reads only tables/round2/*.csv (no model needed).

Run after audit_order.py, audit_patching.py, audit_neighbors.py, overlap_accuracy.py, decoder_prior.py and
name_direction.py:   python round2_figures.py
Writes figures/round2/{1_order_audit,2_patching_audit,3_name_mechanism,4_overlap_neighbors}.png.
The audit scripts' own quick-look plots live in figures/round2/drafts/.
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from round2_common import OUT, FIG, GREEN, ORANGE, INK, GREY, PURPLE, boot

plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.titlelocation": "left"})
TEAL2, SAND = "#5aa6ad", "#c7b08a"


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.savefig(FIG / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", FIG / name)


# =============================================================================== 1. term order
df = pd.read_csv(OUT / "order_rewrites_annotated.csv", keep_default_na=False)
contrasts = pd.read_csv(OUT / "order_contrasts.csv")
aucs = pd.read_csv(OUT / "order_auc.csv")
KEYS = ["row", "moved", "inversions", "travel", "edits"]


def source_gap(frame, layer="cos_4"):
    g = frame[frame.outcome != "unresolved"].groupby(KEYS + ["outcome"])[layer].mean().unstack().dropna()
    return (g.retained - g.failed).groupby("row").mean()


fig = plt.figure(figsize=(15.5, 8.4), layout="constrained")
grid = fig.add_gridspec(2, 3, height_ratios=[0.52, 1], width_ratios=[0.8, 1.25, 1])
ex = fig.add_subplot(grid[0, :])
informative = df[df.outcome != "unresolved"].groupby(KEYS).filter(lambda g: g.outcome.nunique() == 2)
st = informative.groupby(KEYS + ["outcome"]).cos_4.mean().unstack()
pick = ((st.retained - st.failed) - (st.retained - st.failed).median()).abs().idxmin()
grp = informative.set_index(KEYS).loc[pick].reset_index()
good, bad = grp[grp.outcome.eq("retained")].iloc[0], grp[grp.outcome.eq("failed")].iloc[0]
ex.axis("off")
ex.set_title(f"(a) Same source, two reorderings tied on moved terms ({good.moved}), inversions ({good.inversions}), "
             f"displacement and edit distance ({good.edits})  ·  test row {good.row}", fontsize=12)
STEP = .0083
for y, label, expr, color, note in [
        (.80, "Original", good.src, INK, f"→  {good.trg}   correct"),
        (.47, "Stays correct", good.rewrite, GREEN, f"→  {good.prediction}   cos to original {good.cos_4:.2f}"),
        (.14, "Fails", bad.rewrite, ORANGE, f"→  {bad.prediction}   cos to original {bad.cos_4:.2f}")]:
    ex.text(0, y, label, color=INK, va="center", transform=ex.transAxes, fontsize=11)
    for i, ch in enumerate(expr):
        changed = label != "Original" and ch != good.src[i]
        ex.text(.11 + i * STEP, y, ch, family="monospace", fontsize=12.5, va="center", ha="center",
                transform=ex.transAxes, color=color if changed else INK, weight="bold" if changed else "normal",
                bbox=dict(boxstyle="square,pad=0.12", ec="none",
                          fc=("#f6e3d6" if color == ORANGE else "#d9ecee") if changed else "none"))
    ex.text(.11 + len(expr) * STEP + .012, y, note, color=color, va="center", transform=ex.transAxes, fontsize=11,
            family="monospace")
ex.text(1, -.05, "Shaded characters differ from the original. Every rewrite is proven equivalent "
        "(identical multiset of signed terms). cos = final-layer mean-pooled cosine.", ha="right",
        fontsize=9, color="0.4", transform=ex.transAxes)

ax = fig.add_subplot(grid[1, 0])
m = np.array([boot(source_gap(df, f"cos_{i}"), seed=50 + i) for i in range(5)])
ax.errorbar(range(5), m[:, 0], yerr=[m[:, 0] - m[:, 1], m[:, 2] - m[:, 0]], fmt="o-", color=INK, capsize=4, lw=2)
ax.axhline(0, ls="--", color="0.6", lw=1)
ax.set(xticks=range(5), xticklabels=["Token", "+Pos", "L1", "L2", "L3"], ylabel="Cosine gap (stayed correct − failed)",
       title="(b) The gap grows through layers 1–3", xlabel="Encoder depth")
ax.text(.3, .045, "exactly 0 by construction:\nmean of token+position is\nunchanged by permutation", fontsize=8.5,
        color="0.4")
clean(ax)

ax = fig.add_subplot(grid[1, 1])
show = contrasts.iloc[:7].iloc[::-1].reset_index(drop=True)
labels = ["Codex design: tie moves, inversions,\ndisplacement, edit distance", "+ tie rewritten AST height",
          "+ tie Hamming distance", "+ tie Hamming, first changed position",
          "+ tie Hamming, first/last change, first term", "Codex design, unseen sources only",
          "Strictest ties, unseen sources only"][::-1]
ax.errorbar(show["mean"], range(7), xerr=[show["mean"] - show.lo, show.hi - show["mean"]], fmt="o", color=GREEN,
            capsize=4, ms=7)
for i, r in show.iterrows():
    ax.text(.33, i, f"n = {r.sources} sources", va="center", fontsize=9, color="0.35")
ax.axvline(0, ls="--", color="0.6", lw=1)
ax.set(yticks=range(7), yticklabels=labels, xlim=(-.01, .40), xlabel="Final-layer cosine gap, 95% source bootstrap",
       title="(c) Gap under stricter matching and overlap removal")
ax.tick_params(axis="y", labelsize=9)
clean(ax)

ax = fig.add_subplot(grid[1, 2])
a = aucs[~aucs.score.str.startswith("FE")].iloc[::-1].reset_index(drop=True)
enc = a.score.str.contains("Final|Layer-2")
ax.barh(range(len(a)), a.auc - .5, left=.5, color=np.where(enc, GREEN, GREY), height=.62)
ax.errorbar(a.auc, range(len(a)), xerr=[a.auc - a.lo, a.hi - a.auc], fmt="none", color=INK, capsize=3)
ax.axvline(.5, color="0.5", lw=1)
ax.set(yticks=range(len(a)), yticklabels=a.score.str.replace("Final cosine, residual after surface",
                                                             "Final cosine, residual\nafter 11 surface features"),
       xlim=(.4, .85), xlabel=f"Within-source AUC (n = {a.sources.iloc[0]} sources)",
       title="(d) Encoder vs surface predictors of failure")
ax.tick_params(axis="y", labelsize=9)
clean(ax)
fig.suptitle("Term order: equally severe reorderings of one source — the encoder separates the ones that will fail",
             fontsize=14.5, weight="bold", x=.01, ha="left")
save(fig, "1_order_audit.png")

# =============================================================================== 2. patching
per = pd.read_csv(OUT / "patch_conditions.csv")
dec = pd.read_csv(OUT / "patch_decoding.csv")
base = per[per.condition.eq("Unpatched")].set_index(["cohort", "row"]).log_odds
per["d"] = per.log_odds.to_numpy() - base.loc[list(zip(per.cohort, per.row))].to_numpy()
N = per.row.nunique()
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.9), layout="constrained",
                         gridspec_kw=dict(width_ratios=[1, 1.35, 1.05]))
ax = axes[0]
grid = per[per.family.eq("stage grid")].copy()
grid["site"] = grid.condition.str.extract(r"Donor at (.*) · ")[0]
heat = grid.groupby(["site", "stage"]).top_a.mean().unstack().loc[["a", "b", "nonletter", "not a"]]
ax.imshow(heat.to_numpy(), cmap="BuGn", vmin=0, vmax=1, aspect="auto")
for i in range(4):
    for j in range(4):
        v = heat.iat[i, j]
        note = {(0, 0): "\nidentity", (1, 0): "\n= full donor", (3, 0): "\n= full donor"}.get((i, j), "")
        ax.text(j, i, f"{v:.0%}{note}", ha="center", va="center", color="white" if v > .6 else INK, fontsize=11)
ax.set(xticks=range(4), xticklabels=["Embedding", "After L1", "After L2", "Final"],
       yticks=range(4), yticklabels=["a sites", "b sites\n(donor has y)", "Non-letters", "Everything\nexcept a"],
       xlabel="Encoder stage where donor states are inserted",
       title=f"(a) Where is the information?\nshare of {N} sources whose next token becomes a")

ax = axes[1]
pts = [("Full donor", INK, (6, -4), "full donor"),
       ("Donor at a · final (after layer 3)", GREEN, None, None),
       ("Shared direction at a (same norms)", PURPLE, None, None),
       ("Another case's a-site direction (same norms)", PURPLE, None, None),
       ("Only the shared component of donor at a", PURPLE, None, None),
       ("Donor at a · after layer 2", TEAL2, (6, -3), "donor @a, after L2"),
       ("Donor at a · after layer 1", TEAL2, (6, -3), "donor @a, after L1"),
       ("Donor at a, scaled down to nonletter norm (Codex)", GREY, (6, 2), "donor @a scaled down (Codex control)"),
       ("Donor direction at nonletters, rescaled up to a-site norm", GREY, (6, 3), "donor direction @non-letters, scaled up"),
       ("Donor at nonletter · final (after layer 3)", TEAL2, (-8, 7), "donor @all non-letters"),
       ("Random direction at a (same norms)", GREY, (6, 5), "random direction @a"),
       ("Random direction at nonletters (same norms)", GREY, (-8, -12), "random direction @non-letters"),
       ("Donor at a minus shared component", PURPLE, (6, -3), "donor @a minus shared direction"),
       ("Donor at b · final (after layer 3)", TEAL2, (8, -3), "donor @b (final)"),
       ("Original x states at a", ORANGE, (6, -7), "original x states @a")]
for cond, color, off, label in pts:
    h = per[per.condition.eq(cond)]
    ci = boot(h.d, seed=3)
    xm = h.memory_change.mean()
    ax.errorbar(xm, ci[0], yerr=[[ci[0] - ci[1]], [ci[2] - ci[0]]], fmt="o", color=color, ms=7, capsize=3)
    if label:
        ax.annotate(label, (xm, ci[0]), xytext=off, textcoords="offset points", fontsize=8.5, color=color,
                    ha="right" if off[0] < 0 else "left")
ax.annotate("donor @a (final) · shared direction @a ·\nanother case's direction · shared component only",
            (10.7, 22.6), xytext=(1.2, 18.2), fontsize=8.5, color=PURPLE,
            arrowprops=dict(arrowstyle="->", color=PURPLE, lw=.8))
ax.axhline(0, color="0.6", lw=1, ls="--")
ax.axvline(per[per.condition.eq("Random direction at a (same norms)")].memory_change.mean(), color="0.85", lw=6,
           zorder=0)
ax.set(xlabel="Size of the change to the final encoder memory (Frobenius norm)", xlim=(2, 21.5),
       ylabel="Change in log-odds of a vs x at the fixed prefix",
       title="(b) Content, not size: same-norm changes (grey band) diverge by 20 log-odds")
clean(ax)

ax = axes[2]
order = ["Unpatched", "Unpatched, force 'a' at first error", "Donor at a · final (after layer 3)",
         "Shared direction at a (same norms)", "Donor at a · after layer 2", "Donor at b · after layer 1"]
labels = ["Renamed input", "Force a once, then free", "Donor @a (final)", "Shared direction @a",
          "Donor @a (after L2)", "Donor @b (after L1)"]
t = dec.groupby("condition").agg(first=("first_char_a", "mean"), whole=("correct", "mean"),
                                 n=("row", "size")).loc[order]
y = np.arange(len(order))
ax.barh(y - .19, t["first"], height=.36, color="#9cc9cd", label="Next character is a")
ax.barh(y + .19, t["whole"], height=.36, color=GREEN, label="Whole output proven equivalent")
for i, (f_, w_) in enumerate(zip(t["first"], t["whole"])):
    ax.text(f_ + .01, i - .19, f"{f_:.0%}", va="center", fontsize=8.5)
    ax.text(w_ + .01, i + .19, f"{w_:.0%}", va="center", fontsize=8.5)
ax.set(yticks=y, yticklabels=labels, xlim=(0, 1.12), title=f"(c) One character vs the whole expression\n"
                                                           f"memory patch held for every decoding step, n = {N}")
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.invert_yaxis()
ax.legend(loc="upper center", bbox_to_anchor=(.45, -.07), ncol=2, frameon=False, fontsize=9)
clean(ax)
fig.suptitle(f"Renamed x,y → a,b: patching the encoder memory at the first wrong letter  ·  {N} held-out sources "
             "(64 exploration + 200 replication)", fontsize=14.5, weight="bold", x=.01, ha="left")
save(fig, "2_patching_audit.png")

# =============================================================================== 3. name mechanism
w = pd.read_csv(OUT / "name_direction_projection.csv")
slots = pd.read_csv(OUT / "decoder_prior_slots.csv")
train_proj = pd.read_csv(OUT / "name_direction_training.csv")
iv = pd.read_csv(OUT / "name_direction_intervention.csv")
fig, axes = plt.subplots(2, 2, figsize=(15.5, 10), layout="constrained")
ax = axes[0, 0]
for k, outcome in enumerate(["failure", "success"]):
    g = w[w.outcome.eq(outcome)]
    y0 = 1 - k
    pr, ab, xy = (boot(g[c], seed=20 + k) for c in ("blind", "ab", "xy"))
    ax.annotate("", xy=(ab[0], y0 + .14), xytext=(pr[0], y0 + .14),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.6))
    ax.annotate("", xy=(xy[0], y0 - .14), xytext=(pr[0], y0 - .14),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.6))
    ax.errorbar(pr[0], y0, xerr=[[pr[0] - pr[1]], [pr[2] - pr[0]]], fmt="D", color=INK, ms=8, capsize=4)
    ax.text(pr[0], y0 + .32, f"name-blind decoder prior {pr[0]:+.1f}", ha="center", fontsize=9.5, color=INK)
    ax.text((pr[0] + ab[0]) / 2, y0 + .19, f"+{ab[0] - pr[0]:.1f} from the a,b memory → {ab[0]:+.1f}", ha="center",
            fontsize=9.5, color=GREEN)
    ax.text(xy[0] - .3, y0 - .14, f"x,y memory {xy[0]:+.1f}", ha="right", va="center", fontsize=9.5, color=ORANGE)
ax.axvline(0, color="0.5", lw=1, ls="--")
ax.axvspan(0, 10, color=GREEN, alpha=.06)
ax.text(9.6, -.55, "decoder emits\nthe renamed letter", ha="right", fontsize=9, color=GREEN)
ax.set(yticks=[1, 0], ylim=(-.7, 1.55), xlim=(-19, 10),
       yticklabels=[f"Renaming fails\n(n={(w.outcome == 'failure').sum()})",
                    f"Renaming succeeds\n(n={(w.outcome == 'success').sum()})"],
       xlabel="Log-odds at the first variable: renamed letter vs original letter",
       title="(a) A strong default for x, overcome only when encoder evidence is large")
clean(ax)

ax = axes[0, 1]
tp = train_proj.copy()
rare = ~tp.letter.isin(["x", "y", "z"])
tp["group"] = np.select([rare & tp.variable_set.str.contains("x"), rare & tp.variable_set.str.contains("y"),
                         tp.letter.eq("x"), tp.letter.isin(["y", "z"])],
                        ["rare letter beside x", "rare letter beside y", "x", "y / z"], "other")
colors = {"rare letter beside x": ORANGE, "rare letter beside y": GREEN, "x": GREY, "y / z": "#b8c2cc"}
ypos = {"rare letter beside y": 4, "y / z": 3, "x": 2, "rare letter beside x": 1}
jit = np.random.default_rng(0)
for gname, g in tp.groupby("group"):
    yy = ypos[gname] + jit.uniform(-.18, .18, len(g))
    ax.scatter(g.projection, yy, color=colors[gname], s=46, edgecolor="white", zorder=3)
    if gname.startswith("rare"):
        ax.text(g.projection.mean(), ypos[gname] + .3, "letters " + ", ".join(sorted(g.letter)), ha="center",
                fontsize=8.5, color=colors[gname])
for label, vals, yv, mk in [("renamed a,b: a sites (fail)", w[w.outcome.eq("failure")].proj_a, 0, "o"),
                            ("renamed a,b: a sites (success)", w[w.outcome.eq("success")].proj_a, -.4, "o"),
                            ("renamed a,b: b sites", w.proj_b.dropna(), -.8, "s")]:
    ci = boot(vals, seed=4)
    ax.errorbar(ci[0], yv, xerr=[[ci[0] - ci[1]], [ci[2] - ci[0]]], fmt=mk, color=PURPLE, ms=7, capsize=3)
    ax.text(ci[0] + .25, yv, label, va="center", fontsize=8.5, color=PURPLE)
ax.axvline(0, color="0.6", lw=1, ls="--")
ax.set(yticks=[4, 3, 2, 1], yticklabels=["rare letter\nbeside y", "y, z", "x", "rare letter\nbeside x"],
       ylim=(-1.2, 4.6), xlabel="Projection of the letter's final encoder states on the shared direction u",
       title="(b) What u encodes: which letter stands in for x\ntraining inputs (dots) vs held-out renamed inputs (purple)")
clean(ax)

ax = axes[1, 0]
cols = [("top_base", "Renamed input"), ("top_rand", "+ random direction,\nsame size"),
        ("top_u05", "+ 0.5 × u"), ("top_u10", "+ 1.0 × u"), ("top_u15", "+ 1.5 × u")]
vals = [iv[c].mean() for c, _ in cols]
ax.bar(range(5), vals, color=[GREY, GREY, "#9cc9cd", GREEN, GREEN], width=.62)
for i, v in enumerate(vals):
    ax.text(i, v + .015, f"{v:.0%}", ha="center", fontsize=10)
ax.set(xticks=range(5), xticklabels=[l for _, l in cols], ylim=(0, 1.08),
       ylabel="Next token becomes a", title=f"(c) Out-of-sample intervention: u estimated on 64 cases, added at the a "
                                            f"sites\nof {len(iv)} unseen failures with no donor (fixed prefix)")
ax.yaxis.set_major_formatter(PercentFormatter(1))
clean(ax)

ax = axes[1, 1]
later = slots[slots.slot.ge(1) & slots.memory.isin(["blind", "avg", "ab", "xy"]) & slots.history.isin(["ab", "xy"])]
cell = later.groupby(["row", "memory", "history"])[["lo", "p_new"]].mean().groupby(["memory", "history"]).mean()
mems, hists = ["blind", "avg", "ab", "xy"], ["ab", "xy"]
M = np.array([[cell.loc[(m_, h), "p_new"] for m_ in mems] for h in hists])
im = ax.imshow(M, cmap="BuGn", vmin=0, vmax=1, aspect="auto")
for i in range(2):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.0%}\nlog-odds {cell.loc[(mems[j], hists[i]), 'lo']:+.1f}", ha="center",
                va="center", color="white" if M[i, j] > .6 else INK, fontsize=10.5)
ax.set(xticks=range(4), xticklabels=["Name-blind", "Rename-averaged", "Renamed input\n(a,b)", "Original input\n(x,y)"],
       yticks=range(2), yticklabels=["Earlier output\nnames were a,b", "Earlier output\nnames were x,y"],
       xlabel="Encoder memory", title=f"(d) Later variable slots ({later.row.nunique()} sources): names follow the "
                                      "encoder,\nnot the decoder's own history — mean P(renamed letter)")
fig.colorbar(im, ax=ax, shrink=.75)
fig.suptitle("Why renamed variables become x: a decoder default plus a missing encoder role signal",
             fontsize=15, weight="bold", x=.01, ha="left")
save(fig, "3_name_mechanism.png")

# =============================================================================== 4. overlap and neighbors
acc = pd.read_csv(OUT / "overlap_test_accuracy.csv")
summ = pd.read_csv(OUT / "neighbors_summary.csv")
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.25, 1]))
ax = axes[0]
classes = ["exact", "reordered terms", "renamed/reordered", "edit 1", "edit 2", "edit 3", "unseen"]
for i, c in enumerate(classes):
    g = acc[acc["class"].eq(c)].correct.astype(float)
    ci = boot(g, seed=i)
    color = ORANGE if c == "unseen" else (INK if c == "exact" else TEAL2)
    ax.errorbar(ci[0], i, xerr=[[ci[0] - ci[1]], [ci[2] - ci[0]]], fmt="o", color=color, ms=8, capsize=4)
    ax.text(.995, i, f"n = {len(g):,}", va="center", ha="right", fontsize=9, color="0.4",
            transform=ax.get_yaxis_transform())
ax.set(yticks=range(len(classes)), yticklabels=["exact string", "same terms, reordered", "same up to renaming\n+ reordering",
                                               "1 character edit", "2 edits", "3 edits", "no near-duplicate"],
       xlim=(.79, 1.02), xlabel="Accuracy of the released checkpoint (95% bootstrap)",
       title=f"(a) Held-out accuracy by closest training source\nall {len(acc):,} held-out rows")
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.invert_yaxis()
clean(ax)

ax = axes[1]
methods = ["Encoder layer 3 (Codex)", "Encoder layer 1", "Char n-grams", "Rename-canonical char n-grams",
           "Bag of signed terms", "Chance (random training row)"]
mcol = [GREEN, TEAL2, GREY, "#a9b4c0", SAND, "#d5d5d5"]
groups = [("Codex cohort (240)", "exact"), ("Codex cohort (240)", "near-duplicate"), ("Fresh unseen (900)", "all")]
gl = ["Codex cohort:\nexact overlap", "Codex cohort:\nnear-duplicate", "Fresh cohort:\nno near-duplicate"]
s = summ[summ.metric.eq("hit1")]
bw = .13
for k, (mth, col) in enumerate(zip(methods, mcol)):
    vals = [s[(s.set == g) & (s.overlap == o) & (s.method == mth)].rate.iloc[0] for g, o in groups]
    ax.bar(np.arange(3) + (k - 2.5) * bw, vals, width=bw, color=col, label=mth.replace(" (Codex)", ""))
    if k == 0:
        for i, v in enumerate(vals):
            ax.text(i - 2.5 * bw, v + .004, f"{v:.1%}", ha="center", fontsize=8.5, color=GREEN)
ns = [s[(s.set == g) & (s.overlap == o)].n.iloc[0] for g, o in groups]
ax.set(xticks=range(3), xticklabels=[f"{l}\n(n = {n})" for l, n in zip(gl, ns)],
       ylabel="Top-1 training target equivalent to expected",
       title="(b) Strict retrieval: the encoder's lead shrinks without overlap\n(Codex's cohort had only 5 unseen queries)")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(fontsize=8, frameon=False, ncol=1, loc="upper right")
clean(ax)

ax = axes[2]
s = summ[summ.set.str.startswith("Fresh") & summ.overlap.eq("all") & summ.metric.eq("alpha1")].set_index("method").loc[methods]
y = np.arange(len(methods))
ax.barh(y, s.rate, color=mcol, height=.6)
ax.errorbar(s.rate, y, xerr=[(s.rate - s.lo).fillna(0), (s.hi - s.rate).fillna(0)], fmt="none", color=INK, capsize=3)
for i, (r_, hi, h_, n_) in enumerate(zip(s.rate, s.hi.fillna(s.rate), s.hits, s.n)):
    ax.text(hi + .008, i, f"{r_:.1%}" + ("" if np.isnan(h_) else f" ({int(h_)}/{n_})"), va="center", fontsize=9)
ax.set(yticks=y, yticklabels=[m.replace(" (Codex)", "") for m in methods], xlim=(0, .36),
       xlabel="Top-1 hit rate, 95% bootstrap over queries",
       title="(c) Fresh unseen queries, target equal up to renaming")
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.invert_yaxis()
clean(ax)
fig.suptitle("Training overlap: much of the held-out set has near-duplicates, and it matters for accuracy and retrieval",
             fontsize=14.5, weight="bold", x=.01, ha="left")
save(fig, "4_overlap_neighbors.png")
