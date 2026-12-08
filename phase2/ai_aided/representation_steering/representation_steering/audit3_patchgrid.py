"""Round 3: independent re-run of the activation-patching grid and its magnitude controls (claim E).

Fresh code (audit3_common). Cohort = the 64 exploration + 200 replication cases of round 2 (strings rebuilt from
the dataset). For the controls, u comes from the 64 exploration cases and is evaluated on the 200 replication
cases only, so no case is scored with a direction it helped to estimate.
Run:  python audit3_patchgrid.py
"""
import time

import numpy as np
import pandas as pd

from audit3_common import HERE, OUT, Log, boot, ci, encode, greedy, next_logits, pairs, resume, same_function, sites, tv, torch

log = Log("audit3_patchgrid.txt")
t0 = time.time()
T1, T2 = HERE / "tables", HERE / "tables" / "round2"
AB = str.maketrans("xy", "ab")
codex_rows = set(pd.read_csv(T1 / "name_patching.csv").row)
rows = list(dict.fromkeys(pd.read_csv(T2 / "patch_conditions.csv").row))
A_ID, X_ID = tv.stoi["a"], tv.stoi["x"]


def unit(v):
    return v / v.norm()


prep = []
for row in rows:
    src, trg = pairs[row]
    rec, don, exp = src.translate(AB), src.replace("x", "a"), trg.translate(AB)
    prefix = exp[:next(i for i, c in enumerate(exp) if c.isalpha())]
    sr, mask = encode(rec)
    sd, _ = encode(don)
    a, b = sites(rec, "a"), sites(rec, "b")
    non = torch.tensor([i + 1 for i, c in enumerate(rec) if not c.isalpha()])
    prep.append(dict(row=row, cohort="exploration" if row in codex_rows else "replication", sr=sr, sd=sd, mask=mask,
                     a=a, b=b, non=non, prefix=prefix, expected=exp, delta=sd[-1][a] - sr[-1][a]))
u = unit(torch.stack([unit(p["delta"].mean(0)) for p in prep if p["cohort"] == "exploration"]).mean(0))
gen = torch.Generator().manual_seed(5)
grid, ctrl, whole = [], [], []
STAGES = ["embedding", "after layer 1", "after layer 2", "final"]
for n, p in enumerate(prep):
    sr, sd, mask, a = p["sr"], p["sd"], p["mask"], p["a"]
    mems, labels = [sr[-1]], [("none", "none")]
    for s in range(4):
        for site in ("a", "b", "non"):
            x = sr[s].clone()
            x[p[site]] = sd[s][p[site]]
            mems.append(resume(x, s, mask))
            labels.append((STAGES[s], site))
    lg = next_logits(mems, mask, p["prefix"])
    lo = (lg[:, A_ID] - lg[:, X_ID]).numpy()
    for (stage, site), l_, v in zip(labels, lg, lo):
        grid.append(dict(row=p["row"], cohort=p["cohort"], stage=stage, site=site, top_a=int(l_.argmax() == A_ID),
                         d_lo=v - lo[0]))
    # controls at the final layer, all with the donor change's own per-position norms
    d = p["delta"]
    norms = d.norm(dim=-1, keepdim=True)
    rec = sr[-1]
    c = {"none": rec, "donor states at a": None, "u only (same norms)": None, "donor minus its u component": None}
    x = rec.clone(); x[a] += d; c["donor states at a"] = x
    x = rec.clone(); x[a] += norms * u; c["u only (same norms)"] = x
    x = rec.clone(); x[a] += d - (d @ u)[:, None] * u; c["donor minus its u component"] = x
    rnd_a, rnd_n = [], []
    for _ in range(12):
        x = rec.clone(); x[a] += norms * torch.nn.functional.normalize(torch.randn(len(a), 256, generator=gen), dim=-1)
        rnd_a.append(x)
        pos = p["non"][torch.randperm(len(p["non"]), generator=gen)[:len(a)]]
        x = rec.clone(); x[pos] += norms * torch.nn.functional.normalize(torch.randn(len(a), 256, generator=gen), dim=-1)
        rnd_n.append(x)
    lg = next_logits(list(c.values()) + rnd_a + rnd_n, mask, p["prefix"])
    lo = (lg[:, A_ID] - lg[:, X_ID]).numpy()
    top = (lg.argmax(-1) == A_ID).numpy()
    for k, name in enumerate(c):
        ctrl.append(dict(row=p["row"], cohort=p["cohort"], condition=name, d_lo=lo[k] - lo[0], top_a=float(top[k])))
    ctrl.append(dict(row=p["row"], cohort=p["cohort"], condition="random direction at a (same norms)",
                     d_lo=lo[4:16].mean() - lo[0], top_a=top[4:16].mean()))
    ctrl.append(dict(row=p["row"], cohort=p["cohort"], condition="random direction at non-letters (same norms)",
                     d_lo=lo[16:].mean() - lo[0], top_a=top[16:].mean()))
    outs = greedy([c["none"], c["donor states at a"], c["u only (same norms)"]], mask)
    for name, o in zip(["none", "donor states at a", "u only (same norms)"], outs):
        whole.append(dict(row=p["row"], cohort=p["cohort"], condition=name, correct=same_function(o, p["expected"]) is True,
                          first_a=o[:len(p["prefix"]) + 1] == p["prefix"] + "a"))
    if n % 60 == 0:
        log(f"  {n}/{len(prep)}  {time.time() - t0:.0f}s")
grid, ctrl, whole = pd.DataFrame(grid), pd.DataFrame(ctrl), pd.DataFrame(whole)
grid.to_csv(OUT / "patch_grid.csv", index=False)
ctrl.to_csv(OUT / "patch_controls.csv", index=False)
whole.to_csv(OUT / "patch_whole.csv", index=False)
log(f"[grid] share of {len(prep)} cases whose next token becomes a (fresh code):")
log((grid[grid.stage != "none"].groupby(["site", "stage"]).top_a.mean().unstack()[STAGES].loc[["a", "b", "non"]] * 100).round(1).to_string())
old = pd.read_csv(T2 / "patch_conditions.csv")
old = old[old.family.eq("stage grid")]
old_final = old[old.condition.eq("Donor at a · final (after layer 3)")].set_index("row").top_a
new_final = grid[(grid.stage == "final") & (grid.site == "a")].set_index("row").top_a
log(f"[grid] case-level agreement with round 2 for 'donor at a, final': {(old_final == new_final.reindex(old_final.index)).mean():.3f}")
for cohort, g in ctrl.groupby("cohort"):
    log(f"[controls] {cohort} (n={g.row.nunique()}): change in log-odds a:x [95% CI over cases]; share emitting a")
    for name, h in g.groupby("condition", sort=False):
        if name != "none":
            log(f"   {name:<46} {ci(boot(h.d_lo), 2)}   {h.top_a.mean():.1%}")
log("[whole expression] free-running decoding with the patch held")
log(whole.groupby(["cohort", "condition"])[["first_a", "correct"]].mean().round(3).to_string())
log(f"[done] {time.time() - t0:.0f}s")
