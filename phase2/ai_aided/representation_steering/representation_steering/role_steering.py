"""Round 3 new experiment: is u a ROLE signal ("this letter replaces x") or a patch that only repairs a in {a,b}?

Hypothesis H-role: the encoder writes, at every variable position, a signed scalar along one direction u:
high = "I replace x", low = "I replace y". The decoder writes the letter it reads at the aligned position only
if that role matches the slot it is filling; otherwise it falls back to the default letter of the slot (x or y).
Competing: H-patch (u only undoes whatever is special about a next to b: specific letters, specific pair) and
H-magnitude (any large push works).

Predictions of H-role that the others do not make:
  1. letter-general: +u rescues the x-role letter for pairs never used to estimate u ({c,d}, {t,e}, {b,a});
  2. reversible: -u at the x-role letter of a WORKING input ({a,y}) creates the x hallucination;
  3. symmetric: +u at the y-role letter of a WORKING input ({x,b}) makes the model write an absent y there;
  4. random directions of the same size do none of this.
u and its step size alpha come only from Codex's 64 exploration cases ({a,b} vs {a,y}, final encoder layer).
Test inputs: the 223 unseen x,y sources of round 2 (no near-duplicate in training), rewritten into 7 name contexts.

Run:  python role_steering.py
"""
import time

import numpy as np
import pandas as pd

from audit3_common import HERE, ROOT, OUT, Log, boot, ci, encode, greedy, model, nr, same_function, sites, sv, tv, torch

log = Log("role_steering.txt")
t0 = time.time()
T1, T2 = HERE / "tables", HERE / "tables" / "round2"
AB = str.maketrans("xy", "ab")


def unit(v):
    return v / v.norm()


# ---------------------------------------------------------------- u from the exploration cases only
codex = pd.read_csv(T1 / "name_patching.csv", keep_default_na=False).drop_duplicates("row")
deltas = []
for r in codex.itertuples():
    a = sites(r.recipient, "a")
    deltas.append(encode(r.donor)[0][-1][a] - encode(r.recipient)[0][-1][a])
u = unit(torch.stack([unit(d.mean(0)) for d in deltas]).mean(0))
alpha = float(torch.cat([d.norm(dim=-1) for d in deltas]).median())
torch.save(dict(u=u, alpha=alpha), OUT / "u_exploration.pt")
log(f"[u] from {len(codex)} exploration cases; alpha = {alpha:.2f}")

arch = pd.read_csv(ROOT / "phase1/ai-aided/probe_results_full.csv", keep_default_na=False)
arch = arch[arch.probe.eq("rename x,y -> a,b")].set_index("row")
cohort = pd.read_csv(T2 / "decoder_prior_slot0.csv")[["row"]]
cohort["src"] = [arch.loc[r, "src"] for r in cohort.row]
cohort["trg"] = [arch.loc[r, "trg"] for r in cohort.row]
assert not set(cohort.row) & set(codex.row)
log(f"[cohort] {len(cohort)} unseen x,y sources (disjoint from the exploration cases)")

CONTEXTS = {"a,b": "ab", "b,a": "ba", "c,d": "cd", "t,e": "te", "a,y": "ay", "x,b": "xb", "x,y": "xy"}
FAMILIAR = {"a,y", "x,b", "x,y"}
INTERVENTIONS = ["none", "+u @ x-role letter", "-u @ x-role letter", "+u @ y-role letter", "-u @ y-role letter",
                 "random @ x-role letter", "random @ y-role letter"]
gen = torch.Generator().manual_seed(21)
slot_rows, free_rows, proj_rows, vecs = [], [], [], []
for n, r in enumerate(cohort.itertuples()):
    for ctx, (p, q) in CONTEXTS.items():
        tr = str.maketrans("xy", p + q)
        src, trg = r.src.translate(tr), r.trg.translate(tr)
        st, mask = encode(src)
        mem = st[-1]
        ps, qs = sites(src, p), sites(src, q)
        proj_rows.append(dict(row=r.row, context=ctx, proj_x_role=float((mem[ps] @ u).mean()) if len(ps) else np.nan,
                              proj_y_role=float((mem[qs] @ u).mean()) if len(qs) else np.nan))
        if len(ps):
            vecs.append((r.row, ctx, "x-role", p, mem[ps].mean(0).numpy()))
        if len(qs):
            vecs.append((r.row, ctx, "y-role", q, mem[qs].mean(0).numpy()))
        mems = {}
        for name in INTERVENTIONS:
            x = mem.clone()
            where = ps if "x-role" in name else qs
            if name != "none" and len(where):
                if name.startswith("random"):
                    x[where] += alpha * torch.nn.functional.normalize(torch.randn(len(where), 256, generator=gen), dim=-1)
                else:
                    x[where] += (alpha if name[0] == "+" else -alpha) * u
            mems[name] = x
        # teacher-forced: one decoder pass per intervention gives every slot at the correct prefix
        trg_ids = torch.tensor([[nr.SOS] + [tv.stoi[c] for c in trg]]).expand(len(mems), -1)
        with torch.inference_mode():
            logits = model.decoder(trg_ids, torch.stack(list(mems.values())), model.make_trg_mask(trg_ids),
                                   mask.expand(len(mems), -1, -1, -1))[0]
        prob = logits.softmax(-1)
        for i, c in enumerate(r.trg):
            if c not in "xy":
                continue
            role = c
            for k, name in enumerate(mems):
                pr = prob[k, i]
                slot_rows.append(dict(row=r.row, context=ctx, intervention=name, role=role, first=i == min(
                    j for j, cc in enumerate(r.trg) if cc in "xy"),
                    p_xrole_letter=float(pr[tv.stoi[p]]), p_yrole_letter=float(pr[tv.stoi[q]]),
                    p_x=float(pr[tv.stoi["x"]]), p_y=float(pr[tv.stoi["y"]]), top=tv.itos[int(pr.argmax())],
                    expected=p if role == "x" else q))
        # free-running decoding with the patch held in the memory
        names = ["none", "+u @ x-role letter", "-u @ x-role letter", "+u @ y-role letter", "-u @ y-role letter",
                 "random @ x-role letter"]
        outs = greedy([mems[k] for k in names], mask)
        swapped = r.trg.translate(str.maketrans("xy", q + p))
        for name, o in zip(names, outs):
            free_rows.append(dict(row=r.row, context=ctx, intervention=name, output=o, expected=trg,
                                  correct=same_function(o, trg) is True,
                                  correct_swapped_roles=same_function(o, swapped) is True,
                                  uses_absent_letter=bool(set(c for c in o if c.isalpha()) - {p, q})))
    if n % 50 == 0:
        log(f"  {n}/{len(cohort)}  {time.time() - t0:.0f}s")

slots = pd.DataFrame(slot_rows)
free = pd.DataFrame(free_rows)
proj = pd.DataFrame(proj_rows)
slots.to_csv(OUT / "role_steering_slots.csv", index=False)
free.to_csv(OUT / "role_steering_free.csv", index=False)
proj.to_csv(OUT / "role_steering_projection.csv", index=False)
np.savez_compressed(OUT / "role_steering_states.npz", row=[v[0] for v in vecs], context=[v[1] for v in vecs],
                    role=[v[2] for v in vecs], letter=[v[3] for v in vecs], state=np.stack([v[4] for v in vecs]),
                    u=u.numpy())

log("\n[projection on u] mean over cases of the final-layer states of each letter (95% CI over cases)")
for ctx, g in proj.groupby("context", sort=False):
    log(f"  input names {ctx:<4} x-role letter {ci(boot(g.proj_x_role), 2)}   y-role letter {ci(boot(g.proj_y_role), 2)}")


def what(g):
    """What the model writes at a slot: its own letter, the other input letter, the slot's default, or else."""
    top = g.top
    own = (top == g.expected).mean()
    default = (top == g.role).mean()            # role is 'x' or 'y' = the slot's default letter
    return own, default


log("\n[teacher-forced slots] share of slots where the top token is the EXPECTED letter | the slot's DEFAULT letter (x or y)")
slots["own"] = slots.top == slots.expected
slots["default"] = slots.top == slots.role
slots["other"] = ~slots.own & ~slots.default
case = slots.groupby(["context", "intervention", "role", "row"])[["own", "default", "other"]].mean().reset_index()
case.to_csv(OUT / "role_steering_by_case.csv", index=False)
for ctx in CONTEXTS:
    log(f"  --- input names {ctx}{'  (seen in training)' if ctx in FAMILIAR else '  (pair never seen)'}")
    for role in "xy":
        for name in INTERVENTIONS:
            g = case[(case.context == ctx) & (case.role == role) & (case.intervention == name)]
            if not len(g):
                continue
            o, d_ = boot(g.own), boot(g.default)
            log(f"    {role}-role slots  {name:<24} expected letter {o[0]:.1%} [{o[1]:.1%}, {o[2]:.1%}]   "
                f"default {role}: {d_[0]:.1%}   other: {g.other.mean():.1%}   (cases {len(g)})")

log("\n[free-running] whole output: correct | correct with the two roles swapped only | uses a letter absent from the input")
for ctx in CONTEXTS:
    for name, g in free[free.context == ctx].groupby("intervention", sort=False):
        only_sw = (g.correct_swapped_roles & ~g.correct).mean()
        log(f"  {ctx:<4} {name:<24} correct {g.correct.mean():.1%}   swapped-roles only {only_sw:.1%}   "
            f"absent letter {g.uses_absent_letter.mean():.1%}   (n={len(g)})")
log(f"[done] {time.time() - t0:.0f}s")
