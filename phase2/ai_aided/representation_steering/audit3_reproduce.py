"""Round 3: independent reproduction of the round-1/round-2 claims A, B, D, E (C and head maps: audit3_heads.py).

Run:  python audit3_reproduce.py
Everything is recomputed with audit3_common.py (fresh encoder/decoder code, Python's own evaluator for
equivalence, a separate bootstrap). Saved round-1/2 tables are used only as the thing being checked,
and for cohort membership (row ids / strings).
"""
from collections import Counter
import re
import time

import numpy as np
import pandas as pd

from audit3_common import (HERE, ROOT, OUT, Log, boot, ci, encode, greedy, model, next_logits, nr, pairs,
                           same_function, sites, sv, tv, torch, train_idx)

log = Log("audit3_reproduce.txt")
t0 = time.time()
T1, T2 = HERE / "tables", HERE / "tables" / "round2"
train_src = [pairs[i][0] for i in train_idx]
train_set = set(train_src)

# =====================================================================  A. term order
df = pd.read_csv(T1 / "term_order_rewrites.csv", keep_default_na=False)
log(f"[A] saved table: {len(df)} rewrites, {df.row.nunique()} sources")


def pooled(stage):
    v = stage[1:-1].mean(0)
    return v / v.norm()


src_states = {s: encode(s)[0] for s in df.src.unique()}
cos_pool, cos_align0, cos_align3 = [], [], []
for r in df.itertuples():
    a, b = src_states[r.src], encode(r.rewrite)[0]
    cos_pool.append([float(pooled(x) @ pooled(y)) for x, y in zip(a, b)])
    cos_align0.append(float(torch.nn.functional.cosine_similarity(a[0][1:-1].flatten(), b[0][1:-1].flatten(), dim=0)))
    cos_align3.append(float(torch.nn.functional.cosine_similarity(a[3][1:-1].flatten(), b[3][1:-1].flatten(), dim=0)))
cos_pool = np.array(cos_pool)
dev = np.abs(cos_pool - df[["cos_1", "cos_2", "cos_3", "cos_4"]].to_numpy()).max()
log(f"[A1] fresh, unbatched pooled cosines vs saved cos_1..cos_4: max |difference| = {dev:.2e}")
df["my_cos"] = cos_pool[:, 3]
df["align_emb"], df["align_final"] = cos_align0, cos_align3

preds = [p["pred"] for p in nr.predict(model, df.rewrite.tolist(), sv, tv, batch_size=128)]
same_pred = sum(p == q for p, q in zip(preds, df.prediction))
mine = [same_function(p, t) for p, t in zip(preds, df.trg)]
my_outcome = np.where([m is True for m in mine], "retained", "failed")
agree = (my_outcome == df.outcome.to_numpy()).sum()
equiv = sum(same_function(r, s) is True for r, s in zip(df.rewrite, df.src))
log(f"[A2] live predictions identical to saved: {same_pred}/{len(df)}; outcome by an independent evaluator agrees: "
    f"{agree}/{len(df)}; rewrite == source as a function (independent evaluator): {equiv}/{len(df)}")
log(f"[A2] sources or rewrites that are verbatim training strings: "
    f"{df.src.isin(train_set).sum()} / {df.rewrite.isin(train_set).sum()}")


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


sample = df.sample(300, random_state=1)
log(f"[A3] edit distance recomputed on 300 random rewrites equals the saved stratum key: "
    f"{sum(lev(r.rewrite, r.src) == r.edits for r in sample.itertuples())}/300")
df["hamming"] = [sum(x != y for x, y in zip(a, b)) for a, b in zip(df.rewrite, df.src)]
KEYS = ["row", "moved", "inversions", "travel", "edits"]


def gap_per_source(frame, col):
    g = frame.groupby(KEYS + ["outcome"])[col].mean().unstack().dropna()
    return (g.retained - g.failed).groupby("row").mean()


g = gap_per_source(df, "my_cos")
rng = np.random.default_rng(7)
flips = (rng.choice([-1, 1], (20000, len(g))) * g.to_numpy()).mean(1)
log(f"[A4] within-source, within-stratum gap (final layer): {ci(boot(g))}, n={len(g)} sources; "
    f"sign-flip permutation p = {(np.abs(flips) >= abs(g.mean())).mean():.5f}; "
    f"sources with positive gap: {(g > 0).mean():.1%}")
for k, name in enumerate(["embedding", "layer 1", "layer 2", "layer 3"]):
    df[f"c{k}"] = cos_pool[:, k]
    log(f"[A4]   pooled-cosine gap at {name}: {ci(boot(gap_per_source(df, f'c{k}')))}")


def auc_within(frame, col, keys):
    """Mean over sources of P(score_retained > score_failed), pairs restricted to the same `keys` group."""
    per_source = {}
    for key, grp in frame.groupby(keys):
        r_ = grp[col][grp.outcome.eq("retained")].to_numpy()
        f_ = grp[col][grp.outcome.eq("failed")].to_numpy()
        if len(r_) and len(f_):
            d = r_[:, None] - f_[None]
            row = key[0] if isinstance(key, tuple) else key
            per_source.setdefault(row, []).append((d > 0).mean() + .5 * (d == 0).mean())
    return pd.Series({k: np.mean(v) for k, v in per_source.items()})


df["neg_hamming"] = -df.hamming
for col, label in [("my_cos", "pooled final-layer cosine"), ("align_final", "position-aligned final-layer cosine"),
                   ("align_emb", "position-aligned EMBEDDING cosine (surface)"), ("neg_hamming", "-Hamming (surface)")]:
    a_all, a_str = auc_within(df, col, ["row"]), auc_within(df, col, KEYS)
    b1, b2 = boot(a_all), boot(a_str)
    log(f"[A5] AUC {label:<46} any pair in source: {b1[0]:.3f} [{b1[1]:.3f}, {b1[2]:.3f}] (n={len(a_all)})   "
        f"same-severity pairs only: {b2[0]:.3f} [{b2[1]:.3f}, {b2[2]:.3f}] (n={len(a_str)})")
df.to_csv(OUT / "order_recomputed.csv", index=False)
log(f"[A] done {time.time() - t0:.0f}s")

# =====================================================================  B. neighbours
q = pd.read_csv(T2 / "neighbors_queries.csv", keep_default_na=False)
h = pd.read_csv(T2 / "neighbors_hits.csv", keep_default_na=False)
lengths = np.array([len(s) for s in train_src])


def banded(a, b, k=3):
    """Independent banded Levenshtein: True iff distance <= k."""
    if abs(len(a) - len(b)) > k:
        return False
    INF = k + 1
    prev = {j: j for j in range(0, k + 1)}
    for i in range(1, len(a) + 1):
        cur = {}
        for j in range(max(0, i - k), min(len(b), i + k) + 1):
            best = INF
            if j == 0:
                best = i
            else:
                best = min(prev.get(j, INF) + 1, cur.get(j - 1, INF) + 1, prev.get(j - 1, INF) + (a[i - 1] != b[j - 1]))
            cur[j] = min(best, INF)
        if min(cur.values()) > k:
            return False
        prev = cur
    return prev.get(len(b), INF) <= k


def has_close(s):
    return any(banded(s, train_src[j]) for j in np.flatnonzero(np.abs(lengths - len(s)) <= 3))


fresh = q[q.set.str.startswith("Fresh")]
chk = fresh.sample(25, random_state=3)
viol = sum(has_close(r.src) or has_close(r.new_src) for r in chk.itertuples())
near = q[q.overlap.eq("near: edit <= 3")].sample(15, random_state=3)
conf = sum(has_close(r.src) or has_close(r.new_src) for r in near.itertuples())
log(f"[B1] brute-force check of 'unseen' (no training source within 3 edits): violations {viol}/25; "
    f"'near: edit<=3' confirmed {conf}/15")
from round2_common import alpha_fingerprint  # utility only (variable-renaming canonicalisation)

alpha_train = Counter(alpha_fingerprint(pairs[i][1]) for i in train_idx)
modal, modal_n = alpha_train.most_common(1)[0]
fresh_alpha = [alpha_fingerprint(t) for t in fresh.new_trg]
log(f"[B2] 'always answer the most frequent training function' (up to renaming) would hit "
    f"{np.mean([f == modal for f in fresh_alpha]):.1%} of the 900 unseen queries "
    f"(that class is {modal_n / len(train_idx):.1%} of training rows); top-5 classes cover "
    f"{np.mean([f in dict(alpha_train.most_common(5)) for f in fresh_alpha]):.1%}")
e3 = h[h.set.str.startswith("Fresh") & h.method.eq("Encoder layer 3 (Codex)")].set_index("query")
ch = h[h.set.str.startswith("Fresh") & h.method.eq("Char n-grams")].set_index("query")
sub = e3.sample(150, random_state=5)
exp = q.loc[sub.index, "new_trg"]
ok = sum((same_function(t, e) is True) == bool(v) for t, e, v in zip(sub.top_trg, exp, sub.hit1.astype(str).eq("True")))
log(f"[B3] strict hit labels re-derived with the independent evaluator agree on {ok}/150 sampled encoder neighbours")
a_ = e3.hit1.astype(str).eq("True")
b_ = ch.hit1.astype(str).eq("True").reindex(a_.index)
n10, n01 = int((a_ & ~b_).sum()), int((~a_ & b_).sum())
from scipy.stats import binomtest

log(f"[B4] unseen strict hits: encoder {a_.sum()}/900, char n-grams {b_.sum()}/900; discordant pairs {n10} vs {n01}; "
    f"exact McNemar p = {binomtest(n10, n10 + n01, .5).pvalue:.2e}")
by = e3.assign(hit=a_).groupby("outcome").hit.agg(["sum", "count"])
log(f"[B5] encoder strict hits by model outcome on the rewrite: {by.to_dict('index')}")
log(f"[B] done {time.time() - t0:.0f}s")

# =====================================================================  D. decoder naming preference
first = Counter((re.findall("[a-z]", pairs[i][1]) or ["-"])[0] for i in train_idx)
tot = sum(first.values())
log(f"[D1] first variable of TRAINING targets: " + ", ".join(f"{k} {v / tot:.3f}" for k, v in first.most_common(5)))
arch = pd.read_csv(ROOT / "phase1/ai-aided/probe_results_full.csv", keep_default_na=False)
arch = arch[arch.probe.eq("rename x,y -> a,b")].set_index("row")
slot0 = pd.read_csv(T2 / "decoder_prior_slot0.csv")
rows = []
AB = str.maketrans("xy", "ab")
for r in slot0.itertuples():
    src, trg = arch.loc[r.row, "src"], arch.loc[r.row, "trg"]
    new = src.translate(AB)
    i = next(k for k, c in enumerate(trg) if c in "xy")
    old, want = trg[i], trg[i].translate(AB)
    prefix = trg[:i]
    full, m = encode(new)
    blind, mb = encode(new, mask_letters=True)                          # round-2 definition
    cross_only = m & ~torch.isin(torch.tensor([sv.encode(new)]), torch.tensor([sv.stoi[c] for c in "ab"]))[:, None, None, :]
    cond = {"renamed memory": (full[-1], m), "name-blind (encoder + cross-attention masked)": (blind[-1], mb),
            "letters hidden from the decoder only": (full[-1], cross_only)}
    for name, (mem, mk) in cond.items():
        lg = next_logits([mem], mk, prefix)[0]
        p = lg.softmax(-1)
        rows.append(dict(row=r.row, outcome=r.outcome, role=old, condition=name,
                         lo=float(lg[tv.stoi[want]] - lg[tv.stoi[old]]), p_default=float(p[tv.stoi[old]]),
                         p_renamed=float(p[tv.stoi[want]]), p_x=float(p[tv.stoi["x"]]), p_y=float(p[tv.stoi["y"]]),
                         p_a=float(p[tv.stoi["a"]])))
d = pd.DataFrame(rows)
d.to_csv(OUT / "decoder_default_by_role.csv", index=False)
w = d.pivot_table(index=["row", "outcome", "role"], columns="condition", values="lo").reset_index()
dev = np.abs(w.set_index("row")["name-blind (encoder + cross-attention masked)"] - slot0.set_index("row").blind).max()
log(f"[D2] name-blind log-odds recomputed with fresh code vs round 2: max |difference| = {dev:.2e}")
nb = d[d.condition.str.startswith("name-blind")]
log(f"[D2] name-blind next-letter probabilities at the first variable slot (n={len(nb)}): "
    f"x {nb.p_x.mean():.3f}, y {nb.p_y.mean():.3f}, a {nb.p_a.mean():.5f}")
log("[D3] first variable slot split by ROLE of the expected letter (x-role: a expected; y-role: b expected)")
for role, grp in w.groupby("role"):
    n_ok = (grp.outcome == "success").sum()
    blind_, full_, cross_ = (boot(grp[c]) for c in ["name-blind (encoder + cross-attention masked)", "renamed memory",
                                                    "letters hidden from the decoder only"])
    log(f"   {role}-role slots: n={len(grp)} (archived renames correct: {n_ok});  name-blind default {ci(blind_, 2)};  "
        f"hidden from decoder only {ci(cross_, 2)};  with renamed memory {ci(full_, 2)};  "
        f"renamed letter wins in {(grp['renamed memory'] > 0).mean():.1%}")
log(f"[D3] composition of round-2 groups: 'failure' group first-slot roles "
    f"{w[w.outcome.eq('failure')].role.value_counts().to_dict()}, 'success' group "
    f"{w[w.outcome.eq('success')].role.value_counts().to_dict()}")
xr = w[w.role.eq("x")]
ev = xr["renamed memory"] - xr["name-blind (encoder + cross-attention masked)"]
log(f"[D3] within x-role slots only: correct renames n={(xr.outcome == 'success').sum()}, "
    f"evidence (renamed - blind) success {ev[xr.outcome.eq('success')].mean():+.2f} vs failure "
    f"{ev[xr.outcome.eq('failure')].mean():+.2f}; default success "
    f"{xr.loc[xr.outcome.eq('success'), 'name-blind (encoder + cross-attention masked)'].mean():+.2f} vs failure "
    f"{xr.loc[xr.outcome.eq('failure'), 'name-blind (encoder + cross-attention masked)'].mean():+.2f}")
log(f"[D] done {time.time() - t0:.0f}s")

# =====================================================================  E. the direction u
codex = pd.read_csv(T1 / "name_patching.csv", keep_default_na=False).drop_duplicates("row")
pc = pd.read_csv(T2 / "patch_conditions.csv")
repl_rows = sorted(set(pc[pc.cohort.eq("replication")].row))
repl = pd.DataFrame(dict(row=repl_rows, src=[pairs[i][0] for i in repl_rows]))
repl["recipient"] = repl.src.str.translate(AB)
repl["donor"] = repl.src.str.replace("x", "a")


def delta(recipient, donor):
    a = sites(recipient, "a")
    return encode(donor)[0][-1][a] - encode(recipient)[0][-1][a]


def unit(v):
    return v / v.norm()


d_expl = [delta(r.recipient, r.donor) for r in codex.itertuples()]
d_repl = [delta(r.recipient, r.donor) for r in repl.itertuples()]
u_e = unit(torch.stack([unit(x.mean(0)) for x in d_expl]).mean(0))
u_r = unit(torch.stack([unit(x.mean(0)) for x in d_repl]).mean(0))
saved = torch.load(T2 / "name_direction_u.pt")
log(f"[E1] u recomputed from the 64 exploration cases vs the saved vector: cosine {float(u_e @ saved['u']):.6f}; "
    f"u from the 200 replication cases vs u from exploration: cosine {float(u_e @ u_r):.4f}")
dirs = torch.stack([unit(x.mean(0)) for x in d_expl])
rs = np.random.default_rng(11)
halves = []
for _ in range(200):
    perm = rs.permutation(64)
    halves.append(float(unit(dirs[perm[:32]].mean(0)) @ unit(dirs[perm[32:]].mean(0))))
share = [float(((x @ u_e) ** 2).sum() / (x ** 2).sum()) for x in d_repl]
log(f"[E1] split-half stability over 200 random halves of the 64: cosine mean {np.mean(halves):.4f}, min {np.min(halves):.4f}; "
    f"share of each replication case's donor change (squared norm) lying on u: mean {np.mean(share):.3f}, "
    f"min {np.min(share):.3f}")
norms = torch.cat([x.norm(dim=-1) for x in d_expl])
alpha = float(norms.median())
state_norm = float(torch.cat([encode(r.recipient)[0][-1][sites(r.recipient, "a")].norm(dim=-1) for r in codex.itertuples()]).mean())
log(f"[E1] step size alpha (median per-position donor change, exploration) = {alpha:.2f}; saved {saved['alpha']:.2f}; "
    f"typical norm of a final-layer state at an a position = {state_norm:.1f}")
tested = slot0.assign(src=[arch.loc[r, "src"] for r in slot0.row])
sets_ = {"exploration": codex, "replication": repl, "unseen test": tested}
for a_name in sets_:
    for b_name in sets_:
        if a_name < b_name:
            log(f"[E2] overlap {a_name} / {b_name}: rows {len(set(sets_[a_name].row) & set(sets_[b_name].row))}, "
                f"source strings {len(set(sets_[a_name].src) & set(sets_[b_name].src))}")
log(f"[E2] exploration/replication/test sources that are verbatim training strings: "
    f"{codex.src.isin(train_set).sum()}/{repl.src.isin(train_set).sum()}/{tested.src.isin(train_set).sum()}")

# E3: the out-of-sample test, re-run, plus FREE-RUNNING decoding (round 2 only looked at the next token).
g_ = torch.Generator().manual_seed(3)
res = []
for r in tested[tested.outcome.eq("failure")].itertuples():
    trg = arch.loc[r.row, "trg"]
    i = next(k for k, c in enumerate(trg) if c in "xy")
    if trg[i] != "x":
        continue
    new, want = r.src.translate(AB), trg.translate(AB)
    st, m = encode(new)
    a = sites(new, "a")
    mems = {"renamed input": st[-1]}
    x = st[-1].clone()
    x[a] += alpha * u_e
    mems["+ u at a positions"] = x
    x = st[-1].clone()
    x[a] += alpha * torch.nn.functional.normalize(torch.randn(len(a), 256, generator=g_), dim=-1)
    mems["+ random direction, same size"] = x
    lg = next_logits(list(mems.values()), m, want[:i])
    outs = greedy(list(mems.values()), m)
    for (name, _), l_, o in zip(mems.items(), lg, outs):
        res.append(dict(row=r.row, condition=name, next_is_a=int(l_.argmax() == tv.stoi["a"]),
                        lo=float(l_[tv.stoi["a"]] - l_[tv.stoi["x"]]), output=o, expected=want,
                        whole_correct=nr.verdict(o, want) in ("exact", "equivalent"),
                        whole_correct_independent=same_function(o, want) is True,
                        has_absent_x=("x" in o) or ("y" in o)))
res = pd.DataFrame(res)
res.to_csv(OUT / "u_out_of_sample.csv", index=False)
n = res.row.nunique()
log(f"[E3] out-of-sample test re-run on {n} unseen failures (u and alpha from the 64 exploration cases only):")
for name, grp in res.groupby("condition", sort=False):
    log(f"   {name:<32} next token a: {grp.next_is_a.mean():.1%};  FREE-RUNNING whole output correct: "
        f"{grp.whole_correct.mean():.1%} (independent evaluator {grp.whole_correct_independent.mean():.1%});  "
        f"output contains x or y: {grp.has_absent_x.mean():.1%}")
log(f"[done] {time.time() - t0:.0f}s")
