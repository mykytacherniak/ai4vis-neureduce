"""Task C (round 2): nearest-neighbor retrieval after separating training overlap.

Run:  python audit_neighbors.py
Writes tables/round2/neighbors_*.csv|txt and figures/round2/neighbors_audit.png.
"""
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from cohort import MAPS, PASS, PROBES, admissible, cohort
from instrumentation import ROOT, SEED, representations, setup, nr
from order_validation import signed_terms
from round2_common import (OUT, FIG, GREEN, ORANGE, INK, GREY, PURPLE, boot, fmt, fingerprint,
                           alpha_fingerprint, canonical_names, NearDuplicateIndex, term_key,
                           canonical_term_key, levenshtein_within)

LOG = open(OUT / "neighbors_audit.txt", "w", encoding="utf8")


def say(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.write(text + "\n")
    LOG.flush()


t0 = time.time()
model, sv, tv, pairs, train_idx, test_idx = setup()
train = pd.DataFrame([(i, *pairs[i]) for i in sorted(train_idx)], columns=["row", "src", "trg"])
index = NearDuplicateIndex(train.src, k=3)
say(f"[bank] {len(train)} training rows; {train.src.nunique()} distinct sources; {train.trg.nunique()} distinct targets")

# ------------------------------------------------------------------ queries
cases, _ = cohort(pairs, train_idx, test_idx)
cases["set"] = "Codex cohort (240)"
archive = pd.read_csv(ROOT / "phase1/ai-aided/probe_results_full.csv", keep_default_na=False)
pool = archive[archive.probe.isin(PROBES) & archive.orig.eq("correct") & archive.new_verdict.isin(
    ["exact", "equivalent", "wrong", "invalid"]) & ~archive.row.isin(cases.row)]
rng = np.random.default_rng(SEED + 77)
fresh, audit = [], {}
for probe in PROBES:
    g = pool[pool.probe.eq(probe)].sample(frac=1, random_state=rng)
    taken = 0
    for r in g.itertuples():
        if taken == 150:
            break
        if index.classify(r.src, r.new_src) != "unseen":
            audit[probe, "near/exact skipped"] = audit.get((probe, "near/exact skipped"), 0) + 1
            continue
        if not admissible(r, Counter()):
            continue
        fresh.append(dict(probe=probe, row=r.row, outcome="retained" if r.new_verdict in PASS else "failed",
                          src=r.src, trg=r.trg, pred=r.orig_pred, new_src=r.new_src, new_trg=r.new_trg,
                          new_pred=r.new_pred, set="Fresh unseen (900)"))
        taken += 1
fresh = pd.DataFrame(fresh)
say(f"[queries] fresh unseen cohort {len(fresh)}; skipped as exact/near-duplicate while sampling: {audit}")
say(f"[queries] fresh outcomes by probe:\n{fresh.groupby(['probe', 'outcome']).size().unstack().to_string()}")
queries = pd.concat([cases.assign(set="Codex cohort (240)"), fresh], ignore_index=True)
queries["overlap"] = [index.classify(s, n) for s, n in zip(queries.src, queries.new_src)]
queries["overlap3"] = queries.overlap.map(lambda c: c if c in ("exact", "unseen") else "near-duplicate")
say(f"[overlap] Codex cohort classes: "
    f"{queries[queries.set.str.startswith('Codex')].overlap.value_counts().to_dict()}")

# ------------------------------------------------------------------ representations and indexes
order = train.src.str.len().sort_values(kind="stable").index.to_numpy()
bank3 = np.empty((len(train), 256), dtype=np.float32)
bank1 = np.empty((len(train), 256), dtype=np.float32)
for block in np.array_split(order, max(1, len(order) // 192)):
    rep = representations(model, sv, train.src.iloc[block].tolist())
    bank3[block], bank1[block] = rep[:, 4], rep[:, 2]
q = representations(model, sv, queries.new_src.tolist())
q3, q1 = q[:, 4], q[:, 2]
say(f"[bank] encoder bank built {time.time() - t0:.0f}s")


def terms_analyzer(s):
    try:
        return signed_terms(s)
    except Exception:
        return [s]


methods = {}
char = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False).fit(train.src)
methods["Char n-grams"] = (char.transform(queries.new_src), char.transform(train.src))
canon = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), lowercase=False).fit(train.src.map(canonical_names))
methods["Rename-canonical char n-grams"] = (canon.transform(queries.new_src.map(canonical_names)),
                                            canon.transform(train.src.map(canonical_names)))
bag = TfidfVectorizer(analyzer=terms_analyzer, lowercase=False).fit(train.src)
methods["Bag of signed terms"] = (bag.transform(queries.new_src), bag.transform(train.src))
methods["Encoder layer 1"] = (q1, bank1)
methods["Encoder layer 3 (Codex)"] = (q3, bank3)

# ------------------------------------------------------------------ semantic fingerprints of targets
fp_train = train.trg.map(fingerprint).to_numpy()
alpha_cache = {t: alpha_fingerprint(t) for t in train.trg.unique()}
afp_train = train.trg.map(alpha_cache).to_numpy()
fp_q = [fingerprint(t) for t in queries.new_trg]
afp_q = [alpha_fingerprint(t) for t in queries.new_trg]
fp_counts = pd.Series(fp_train).value_counts()
afp_counts = pd.Series(afp_train).value_counts()
queries["chance_strict"] = [fp_counts.get(f, 0) / len(train) for f in fp_q]
queries["chance_alpha"] = [afp_counts.get(f, 0) / len(train) for f in afp_q]
say(f"[fingerprints] {time.time() - t0:.0f}s")

strings = train.src.to_numpy()
src_index = {}
for j, s in enumerate(strings):
    src_index.setdefault(s, []).append(j)
records = []
CH = 64
for method, (Q, Bk) in methods.items():
    for start in range(0, len(queries), CH):
        chunk = queries.iloc[start:start + CH]
        S = Q[start:start + CH] @ Bk.T
        S = S.toarray() if hasattr(S, "toarray") else np.asarray(S)
        for off, r in enumerate(chunk.itertuples()):
            scores = S[off].astype(np.float64)
            for s in {r.src, r.new_src}:
                scores[src_index.get(s, [])] = -np.inf
            top = np.argsort(-scores, kind="stable")[:5]
            i = start + off
            strict = [fp_train[j] == fp_q[i] for j in top]
            alpha = [afp_train[j] == afp_q[i] for j in top]
            j0 = top[0]
            nb = train.iloc[j0]
            verified = nr.verdict(nb.trg, r.new_trg) in PASS if strict[0] else False
            near = (term_key(nb.src) in {term_key(r.src), term_key(r.new_src)} or
                    canonical_term_key(nb.src) in {canonical_term_key(r.src), canonical_term_key(r.new_src)} or
                    min(levenshtein_within(nb.src, s, 3) for s in (r.src, r.new_src)) <= 3)
            records.append(dict(query=i, row=r.row, set=r.set, probe=r.probe, outcome=r.outcome,
                                overlap=r.overlap, overlap3=r.overlap3, method=method, top_row=int(nb.row),
                                top_src=nb.src, top_trg=nb.trg, score=scores[j0],
                                hit1=bool(strict[0]), hit1_verified=verified, hit5=any(strict),
                                alpha1=bool(alpha[0]), alpha5=any(alpha), neighbor_near_dup=near,
                                model_agrees=fingerprint(r.new_pred) == fp_train[j0] and fp_train[j0] is not None))
    say(f"[retrieval] {method} done {time.time() - t0:.0f}s")
hits = pd.DataFrame(records)
mismatch = (hits.hit1 != hits.hit1_verified).sum()
say(f"[check] fingerprint top-1 hits not confirmed by nr.verdict: {mismatch}")
hits.to_csv(OUT / "neighbors_hits.csv", index=False)
queries.to_csv(OUT / "neighbors_queries.csv", index=False)

# ------------------------------------------------------------------ summaries
rows = []
for (qset, ov), g in list(hits.groupby(["set", "overlap3"])) + [((s, "all"), g) for s, g in hits.groupby("set")]:
    ref = g[g.method.eq("Encoder layer 3 (Codex)")].set_index("query")
    qq = queries.loc[ref.index]
    for metric, chance in [("hit1", "chance_strict"), ("alpha1", "chance_alpha"), ("hit5", None)]:
        for method, h in g.groupby("method"):
            h = h.set_index("query")
            ci = boot(h[metric].astype(float), seed=11)
            d = boot(ref[metric].astype(float) - h[metric].astype(float), seed=12)
            rows.append(dict(set=qset, overlap=ov, metric=metric, method=method, n=len(h), hits=int(h[metric].sum()),
                             rate=ci[0], lo=ci[1], hi=ci[2], enc3_minus=d[0], d_lo=d[1], d_hi=d[2]))
        if chance:
            rows.append(dict(set=qset, overlap=ov, metric=metric, method="Chance (random training row)",
                             n=len(qq), hits=np.nan, rate=qq[chance].mean(), lo=np.nan, hi=np.nan,
                             enc3_minus=np.nan, d_lo=np.nan, d_hi=np.nan))
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "neighbors_summary.csv", index=False)
pd.set_option("display.width", 220)
for metric in ["hit1", "alpha1", "hit5"]:
    say(f"\n[{metric}] rate [95% CI] and encoder-layer-3 minus method (paired bootstrap over queries)")
    s = summary[summary.metric.eq(metric)]
    for (qset, ov), g in s.groupby(["set", "overlap"], sort=False):
        say(f"  {qset} · {ov} · n={g.n.iloc[0]}")
        for r in g.itertuples():
            extra = "" if np.isnan(r.enc3_minus) or r.method.startswith("Encoder layer 3") else \
                f"   enc3 − this: {r.enc3_minus:+.3f} [{r.d_lo:+.3f}, {r.d_hi:+.3f}]"
            hits_txt = "" if np.isnan(r.hits) else f"{int(r.hits):>4}/{r.n:<4}"
            say(f"    {r.method:<34} {hits_txt:>10} {r.rate:.3f}{extra}")
say("\n[near-duplicate neighbors] share of top-1 neighbors that are near-duplicates of the query (and their hit rate)")
say(hits.groupby(["set", "overlap3", "method"]).agg(n=("query", "size"), near_dup=("neighbor_near_dup", "mean"),
                                                   hit1=("hit1", "mean")).round(3).to_string())
fresh_hits = hits[hits.set.str.startswith("Fresh")]
say("\n[fresh unseen] alpha-equivalent top-1 rate by probe")
say(fresh_hits.groupby(["probe", "method"]).alpha1.mean().unstack().round(3).to_string())
say("\n[fresh unseen] strict top-1 rate by outcome")
say(fresh_hits.groupby(["outcome", "method"]).hit1.mean().unstack().round(3).to_string())

# ------------------------------------------------------------------ figure
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

names = ["Encoder layer 3 (Codex)", "Encoder layer 1", "Char n-grams", "Rename-canonical char n-grams",
         "Bag of signed terms", "Chance (random training row)"]
colors = [GREEN, "#5aa6ad", GREY, "#a9b4c0", "#c7b08a", "#dddddd"]
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), layout="constrained",
                         gridspec_kw=dict(width_ratios=[1.15, 1, 1.25]))
ax = axes[0]
s = summary[summary.set.str.startswith("Codex") & summary.metric.eq("hit1")]
classes = ["exact", "near-duplicate", "unseen"]
w = .13
for k, (m, c) in enumerate(zip(names, colors)):
    vals = [s[(s.overlap == cl) & (s.method == m)].rate.iloc[0] for cl in classes]
    ax.bar(np.arange(3) + (k - 2.5) * w, vals, width=w, color=c, label=m)
ns = [s[(s.overlap == cl)].n.iloc[0] for cl in classes]
ax.set(xticks=range(3), xticklabels=[f"{c}\n(n={n})" for c, n in zip(classes, ns)],
       ylabel="Top-1 training target equivalent to expected",
       title="(a) Codex's 240 queries, split by training overlap\n(source or rewrite vs training sources)")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(fontsize=7.5, frameon=False, loc="upper right")
for k, (metric, title) in enumerate([("hit1", "(b) Fresh unseen queries: strict"),
                                      ("alpha1", "(c) Fresh unseen queries: up to renaming")]):
    ax = axes[k + 1]
    s = summary[summary.set.str.startswith("Fresh") & summary.overlap.eq("all") & summary.metric.eq(metric)]
    s = s.set_index("method").loc[names]
    y = np.arange(len(names))
    ax.barh(y, s.rate, color=colors, height=.6)
    ax.errorbar(s.rate, y, xerr=[(s.rate - s.lo).fillna(0), (s.hi - s.rate).fillna(0)], fmt="none", color=INK, capsize=3)
    for i, (rate, hits_, n) in enumerate(zip(s.rate, s.hits, s.n)):
        ax.text(rate + .005, i, f"{rate:.1%}" + ("" if np.isnan(hits_) else f"  ({int(hits_)}/{n})"),
                va="center", fontsize=8.5)
    ax.set(yticks=y, yticklabels=names if k == 0 else [""] * len(names), title=title,
           xlabel="Top-1 hit rate (95% bootstrap over queries)")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.invert_yaxis()
    ax.set_xlim(0, max(.05, s.hi.max() * 1.35))
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Does learned retrieval still beat surface retrieval once training overlap is removed?",
             fontsize=14, weight="bold")
fig.savefig(FIG / "drafts" / "neighbors_audit.png", dpi=170, bbox_inches="tight", facecolor="white")
say(f"[done] {time.time() - t0:.0f}s")
