"""Round 3 new experiment, part 2: can NeuReduce carry two renamed variables at once?

Observation from role_steering.py: with two rare letters in the input, one of them is written in both letters' slots.
H-single: the model tracks at most ONE renamed letter (training never shows two); which letter survives depends on
the letters, not on their roles. Competing: H-role (the x-role letter always fails, the y-role letter always works).

Part 1  all 30 ordered pairs (p for x, q for y) of the six rare letters on the 223 unseen x,y sources, no intervention:
        which letter is written in x-role and y-role slots (teacher-forced), and what free-running outputs look like.
Part 2  is the role direction shared across letters? u_L estimated separately for each letter L from the 64
        exploration sources; cosine matrix; letter-averaged direction u_shared.
Part 3  key steering tests repeated with u_shared (does the letter-a leakage of u disappear? do role swaps persist?).
Run:  python binding_tournament.py
"""
from itertools import permutations
import time

import numpy as np
import pandas as pd

from audit3_common import HERE, ROOT, OUT, Log, boot, ci, encode, greedy, model, nr, same_function, sites, tv, torch

log = Log("binding_tournament.txt")
t0 = time.time()
T1, T2 = HERE / "tables", HERE / "tables" / "round2"
RARE = list("abcdet")
arch = pd.read_csv(ROOT / "phase1/ai-aided/probe_results_full.csv", keep_default_na=False)
arch = arch[arch.probe.eq("rename x,y -> a,b")].set_index("row")
cohort = pd.read_csv(T2 / "decoder_prior_slot0.csv")[["row"]]
cohort["src"] = [arch.loc[r, "src"] for r in cohort.row]
cohort["trg"] = [arch.loc[r, "trg"] for r in cohort.row]


def unit(v):
    return v / v.norm()


@torch.inference_mode()
def tops(mem, mask, trg):
    ids = torch.tensor([[nr.SOS] + [tv.stoi[c] for c in trg]])
    return [tv.itos[i] for i in model.decoder(ids, mem[None], model.make_trg_mask(ids), mask)[0][0].argmax(-1).tolist()]


# ------------------------------------------------------------------ Part 1: tournament
REUSE = (OUT / "tournament_slots.csv").exists() and "--recompute" not in __import__("sys").argv
if REUSE:        # Part 1 takes ~6 minutes; reuse its saved tables unless --recompute is given
    slots = pd.read_csv(OUT / "tournament_slots.csv", keep_default_na=False)
    free = pd.read_csv(OUT / "tournament_free.csv", keep_default_na=False)
    for col in ("correct", "has_p", "has_q", "has_default", "needs_both"):
        free[col] = free[col].astype(str).eq("True")
    log("[tournament] reusing saved Part 1 tables (pass --recompute to regenerate)")
else:
    slot_rows, free_rows = [], []
    for n, r in enumerate(cohort.itertuples()):
        for p, q in permutations(RARE, 2):
            tr = str.maketrans("xy", p + q)
            src, trg = r.src.translate(tr), r.trg.translate(tr)
            st, mask = encode(src)
            t = tops(st[-1], mask, trg)
            for i, c in enumerate(r.trg):
                if c in "xy":
                    slot_rows.append(dict(row=r.row, p=p, q=q, role=c, top=t[i]))
            out = greedy([st[-1]], mask)[0]
            used = set(ch for ch in out if ch.isalpha())
            free_rows.append(dict(row=r.row, p=p, q=q, output=out, correct=same_function(out, trg) is True,
                                  has_p=p in used, has_q=q in used, has_default=bool(used & {"x", "y"}),
                                  needs_both={"x", "y"} <= set(r.trg)))
        if n % 50 == 0:
            log(f"  tournament {n}/{len(cohort)}  {time.time() - t0:.0f}s")
    slots, free = pd.DataFrame(slot_rows), pd.DataFrame(free_rows)
    slots.to_csv(OUT / "tournament_slots.csv", index=False)
    free.to_csv(OUT / "tournament_free.csv", index=False)


slots["expected"] = np.where(slots.role.eq("x"), slots.p, slots.q)
slots["partner"] = np.where(slots.role.eq("x"), slots.q, slots.p)
slots["is_expected"] = slots.top == slots.expected
slots["is_partner"] = slots.top == slots.partner
slots["is_default"] = slots.top.isin(["x", "y"])
by = slots.groupby(["p", "q", "role"])[["is_expected", "is_partner", "is_default"]].mean().reset_index()
by.to_csv(OUT / "tournament_summary.csv", index=False)
allp = slots.groupby("role")[["is_expected", "is_partner", "is_default"]].mean()
log("[tournament] over all 30 ordered pairs: what is written in a renamed letter's slot (teacher-forced): "
    "expected letter | the other input letter | absent default x/y")
log(allp.round(3).to_string())
# pairwise dominance: for unordered pair {L,M}, how often is L written in M's slots vs M in L's slots (both arrangements)
dom = []
for L in RARE:
    for M in RARE:
        if L == M:
            continue
        g = slots[((slots.p == L) & (slots.q == M)) | ((slots.p == M) & (slots.q == L))]
        own_slot_of_M = np.where(g.role.eq("x"), g.p, g.q) == M
        dom.append(dict(writer=L, slot_owner=M, takes_over=(g.top[own_slot_of_M] == L).mean(),
                        keeps_own=(g.top[~own_slot_of_M] == L).mean()))
dom = pd.DataFrame(dom)
dom.to_csv(OUT / "tournament_dominance.csv", index=False)
mat = dom.pivot(index="writer", columns="slot_owner", values="takes_over").loc[RARE, RARE]
log("[tournament] share of the OTHER letter's slots in which the row letter is written (both role arrangements pooled)")
log((mat * 100).round(0).to_string())
keep = dom.groupby("writer").keeps_own.mean()
log("[tournament] share of its OWN slots in which a letter is written, averaged over partners: "
    + ", ".join(f"{k} {v:.0%}" for k, v in keep.loc[RARE].items()))
asym = []
for i, L in enumerate(RARE):
    for M in RARE[i + 1:]:
        a_, b_ = mat.loc[L, M], mat.loc[M, L]
        asym.append(max(a_, b_) / max(a_ + b_, 1e-9))
log(f"[tournament] in the 15 letter pairs, the dominant letter accounts for a median {np.median(asym):.0%} of all "
    f"take-overs (min {np.min(asym):.0%}); pairs with a clear winner (>=75%): {sum(a >= .75 for a in asym)}/15")
both = free[free.needs_both]
log(f"[free-running] {both.row.nunique()} sources whose answer needs both variables x 30 pairs = {len(both)} outputs: "
    f"correct {both.correct.mean():.1%}; contain both renamed letters {(both.has_p & both.has_q).mean():.1%}; "
    f"exactly one renamed letter {(both.has_p ^ both.has_q).mean():.1%}; neither {(~both.has_p & ~both.has_q).mean():.1%}; "
    f"contain an absent x or y {both.has_default.mean():.1%}")
sw = free.merge(free, left_on=["row", "p", "q"], right_on=["row", "q", "p"], suffixes=("", "_swapped"))
sw = sw[sw.needs_both]
log(f"[free-running] swapping which letter plays which role leaves the output string IDENTICAL in "
    f"{(sw.output == sw.output_swapped).mean():.1%} of {len(sw)} comparisons "
    f"(a correct model would change it whenever the answer is not symmetric)")
log(f"[tournament] done {time.time() - t0:.0f}s")

# ------------------------------------------------------------------ Part 2: is the role direction shared across letters?
codex = pd.read_csv(T1 / "name_patching.csv", keep_default_na=False).drop_duplicates("row")
u_L, norms = {}, []
for k, L in enumerate(RARE):
    M = RARE[(k + 1) % len(RARE)]
    dirs = []
    for r in codex.itertuples():
        novel = r.src.translate(str.maketrans("xy", L + M))
        familiar = r.src.translate(str.maketrans("x", L))
        pos = sites(novel, L)
        d = encode(familiar)[0][-1][pos] - encode(novel)[0][-1][pos]
        dirs.append(unit(d.mean(0)))
        norms.extend(d.norm(dim=-1).tolist())
    u_L[L] = unit(torch.stack(dirs).mean(0))
C = torch.stack([u_L[L] for L in RARE])
cosm = (C @ C.T).numpy()
pd.DataFrame(cosm, index=RARE, columns=RARE).to_csv(OUT / "role_direction_cosines.csv")
off = cosm[~np.eye(6, dtype=bool)]
log("[direction] cosine between role directions estimated separately for each letter (64 exploration sources)")
log(pd.DataFrame(cosm, index=RARE, columns=RARE).round(2).to_string())
log(f"[direction] off-diagonal cosine: mean {off.mean():.3f}, min {off.min():.3f}")
u_shared = unit(C.mean(0))
u_a = torch.load(OUT / "u_exploration.pt")
alpha = u_a["alpha"]
log(f"[direction] letter-averaged direction vs the a-only direction of round 2: cosine {float(u_shared @ u_a['u']):.3f}; "
    f"median per-position step over all letters {np.median(norms):.2f} (a-only alpha {alpha:.2f})")
torch.save(dict(u=u_shared, alpha=alpha, per_letter={k: v for k, v in u_L.items()}), OUT / "u_shared.pt")

# ------------------------------------------------------------------ Part 3: steering with the letter-averaged direction
TESTS = [("x,b", "xb", "+", "q"), ("x,b", "xb", "+", "p"), ("a,y", "ay", "-", "p"), ("x,y", "xy", "-", "p"),
         ("x,y", "xy", "+", "q"), ("x,d", "xd", "+", "q"), ("t,y", "ty", "-", "p"),
         ("a,b", "ab", "+", "p"), ("a,b", "ab", "+", "q"), ("b,a", "ba", "+", "p"), ("c,d", "cd", "+", "p"),
         ("t,e", "te", "+", "p"), ("e,t", "et", "+", "p"), ("d,c", "dc", "+", "p")]
gen = torch.Generator().manual_seed(8)
rows = []
for n, r in enumerate(cohort.itertuples()):
    for ctx, (p, q), sign, which in TESTS:
        tr = str.maketrans("xy", p + q)
        src, trg = r.src.translate(tr), r.trg.translate(tr)
        st, mask = encode(src)
        pos = sites(src, p if which == "p" else q)
        if not len(pos):
            continue
        variants = {"none": st[-1]}
        for name, vec in [("u_shared", u_shared), ("u_a", u_a["u"])]:
            x = st[-1].clone()
            x[pos] += (alpha if sign == "+" else -alpha) * vec
            variants[name] = x
        x = st[-1].clone()
        x[pos] += alpha * torch.nn.functional.normalize(torch.randn(len(pos), 256, generator=gen), dim=-1)
        variants["random"] = x
        for name, mem in variants.items():
            t = tops(mem, mask, trg)
            for i, c in enumerate(r.trg):
                if c in "xy":
                    rows.append(dict(row=r.row, context=ctx, steer=f"{sign}u @ {p if which == 'p' else q}", direction=name,
                                     role=c, top=t[i], expected=p if c == "x" else q, x_letter=p, y_letter=q))
    if n % 50 == 0:
        log(f"  steering {n}/{len(cohort)}  {time.time() - t0:.0f}s")
st_df = pd.DataFrame(rows)
st_df.to_csv(OUT / "steering_shared_slots.csv", index=False)
log("[steering] top token per slot role (five most frequent), by input names, steered site and direction")
for (ctx, steer), g in st_df.groupby(["context", "steer"], sort=False):
    log(f"  --- input {ctx}, {steer}")
    for name in ["none", "u_shared", "u_a", "random"]:
        h = g[g.direction == name]
        parts = []
        for role in "xy":
            hh = h[h.role == role]
            parts.append(f"{role}-slots(expect {hh.expected.iloc[0]}): " + ", ".join(
                f"{k} {v:.0%}" for k, v in hh.top.value_counts(normalize=True).head(4).items()))
        log(f"    {name:<9} " + "   |   ".join(parts))
log(f"[done] {time.time() - t0:.0f}s")
