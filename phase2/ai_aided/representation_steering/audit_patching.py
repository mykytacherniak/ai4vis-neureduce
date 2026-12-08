"""Task B (round 2): controlled activation patching for the x-instead-of-a first error.

Run:  python audit_patching.py
Exploration cohort = Codex's 64 sources (tables/name_patching.csv). Replication cohort = fresh sources
selected with Codex's own patch_cohort() rules after excluding every row used earlier.
Writes tables/round2/patch_*.csv|txt and figures/round2/patching_audit.png.
"""
from collections import Counter
import time

import numpy as np
import pandas as pd

from cohort import PASS, FAIL, admissible, cohort, variables
from instrumentation import HERE, ROOT, SEED, setup, nr, torch
from name_patching import patch_cohort
from round2_common import OUT, FIG, GREEN, ORANGE, INK, GREY, PURPLE, boot, fmt

LOG = open(OUT / "patch_audit.txt", "w", encoding="utf8")


def say(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.write(text + "\n")
    LOG.flush()


t0 = time.time()
model, sv, tv, pairs, train_idx, test_idx = setup()
A_ID, X_ID = tv.stoi["a"], tv.stoi["x"]
K = 12

# ------------------------------------------------------------------ cohorts
codex = (pd.read_csv(HERE / "tables/name_patching.csv", keep_default_na=False)
         .drop_duplicates("row")[["row", "src", "recipient", "donor", "expected", "prediction", "prefix"]]
         .reset_index(drop=True))
cases, _ = cohort(pairs, train_idx, test_idx)
archive = pd.read_csv(ROOT / "phase1/ai-aided/probe_results_full.csv", keep_default_na=False)
renames = archive[(archive.probe == "rename x,y -> a,b") & (archive.orig_pred == archive.trg)
                  & (archive.orig == "correct")].copy()


def first_error(r):
    for i, (emitted, expected) in enumerate(zip(r.new_pred, r.new_trg)):
        if emitted != expected:
            return i if emitted in "xy" and expected in "ab" else -1
    return -1


errors = renames[renames.new_verdict.isin(["invalid", "wrong"])].copy()
errors["step"] = [first_error(r) for r in errors.itertuples()]
errors = errors[errors.step >= 0]
# Rebuild the rows of Codex's 60 attention follow-up dyads (selection only; traces were assertions).
taken = set(cases.row)
fresh_rng = np.random.default_rng(SEED + 1)
success = renames[renames.new_pred.eq(renames.new_trg)].sample(frac=1, random_state=fresh_rng)
pools = {key: g for key, g in success.groupby("trg")}
screen, focused = Counter(), []
for bad in errors.sample(frac=1, random_state=fresh_rng).itertuples():
    if len(focused) >= 60:
        break
    if bad.row in taken or bad.trg not in pools:
        continue
    pool = pools[bad.trg]
    gap = (pool.src.str.len() - len(bad.src)).abs()
    for idx in gap[gap <= 4].sort_values(kind="stable").index:
        good = pool.loc[idx]
        if good.row in taken or variables(good.src) != variables(bad.src) or good.src == bad.src:
            continue
        if not all(admissible(r, screen) for r in (bad, good)):
            continue
        focused.append((bad.row, good.row))
        taken.update([bad.row, good.row])
        break
assert len(focused) == 60
excluded = set(cases.row) | {r for pair in focused for r in pair} | set(codex.row)
fresh, screened = patch_cohort(errors, excluded, model, sv, tv, pairs, train_idx, test_idx, n=200)
assert not set(fresh.row) & excluded
say(f"[cohort] exploration (Codex) {len(codex)}; replication {len(fresh)} selected after screening "
    f"{screened} donors; eligible error pool {len(errors)}")
codex["cohort"], fresh["cohort"] = "exploration", "replication"
allcases = pd.concat([codex, fresh[codex.columns[:-1]].assign(cohort="replication")], ignore_index=True)


# ------------------------------------------------------------------ model pieces
@torch.inference_mode()
def stages(ids, mask):
    enc = model.encoder
    pos = torch.arange(ids.shape[1]).unsqueeze(0).expand(ids.shape[0], -1)
    x = enc.dropout(enc.tok_embedding(ids) * enc.scale + enc.pos_embedding(pos))
    out = [x]
    for layer in enc.layers:
        x = layer(x, mask)
        out.append(x)
    return out


@torch.inference_mode()
def finish(x, stage, mask):
    x = x[None]
    for layer in model.encoder.layers[stage:]:
        x = layer(x, mask)
    return x[0]


@torch.inference_mode()
def next_logits(prefix_ids, memories, mask):
    n = len(memories)
    trg = prefix_ids.expand(n, -1)
    return model.decoder(trg, torch.stack(memories), model.make_trg_mask(trg), mask.expand(n, -1, -1, -1))[0][:, -1]


@torch.inference_mode()
def greedy(memories, mask, force=None, max_len=50):
    n = len(memories)
    mem = torch.stack(memories)
    m = mask.expand(n, -1, -1, -1)
    trg = torch.full((n, 1), nr.SOS)
    done = torch.zeros(n, dtype=torch.bool)
    for step in range(max_len):
        nxt = model.decoder(trg, mem, model.make_trg_mask(trg), m)[0][:, -1].argmax(-1)
        for i, (s, tok) in (force or {}).items():
            if step == s:
                nxt[i] = tok
        nxt = torch.where(done, torch.full_like(nxt, nr.PAD), nxt)
        trg = torch.cat([trg, nxt[:, None]], 1)
        done |= nxt == nr.EOS
        if done.all():
            break
    outs = []
    for i in range(n):
        ids = trg[i, 1:].tolist()
        outs.append(tv.decode(ids[:ids.index(nr.EOS)] if nr.EOS in ids else ids))
    return outs


def unit(v):
    return v / torch.linalg.vector_norm(v)


# ------------------------------------------------------------------ pass 1: encoder states and a-site deltas
states = {}
for r in allcases.itertuples():
    assert len(r.recipient) == len(r.donor) == len(r.src)
    diff = [i for i, (p, q) in enumerate(zip(r.recipient, r.donor)) if p != q]
    assert all(r.recipient[i] == "b" and r.donor[i] == "y" for i in diff), "donor must differ only at b->y"
    assert all((p == "a") == (q == "x") for p, q in zip(r.recipient, r.src))
    ids = torch.tensor([sv.encode(s) for s in (r.recipient, r.donor, r.src)])
    assert not (ids == nr.UNK).any()
    mask = model.make_src_mask(ids)
    st = stages(ids, mask)
    torch.testing.assert_close(st[-1], model.encoder(ids, mask))
    letters = np.array(["", *r.recipient, ""])
    sites = dict(a=np.flatnonzero(letters == "a"), b=np.flatnonzero(letters == "b"),
                 nonletter=np.array([i for i, c in enumerate(letters) if c and not c.isalpha()]),
                 boundary=np.array([0, len(letters) - 1]))
    sites["not a"] = np.flatnonzero(letters != "a")
    sites["a+b"] = np.concatenate([sites["a"], sites["b"]])
    sites = {k: torch.as_tensor(v, dtype=torch.long) for k, v in sites.items()}
    delta = st[-1][1, sites["a"]] - st[-1][0, sites["a"]]
    states[r.row] = dict(st=st, mask=mask[:1], sites=sites, delta=delta, mean_dir=unit(delta.mean(0)))

expl_rows = list(codex.row)
expl_dirs = torch.stack([states[r]["mean_dir"] for r in expl_rows])
shared_all = unit(expl_dirs.mean(0))
pair_cos = (expl_dirs @ expl_dirs.T)[~torch.eye(len(expl_rows), dtype=torch.bool)]
say(f"[direction] exploration cohort: mean pairwise cosine between per-case a-site donor deltas "
    f"{pair_cos.mean():.3f} (min {pair_cos.min():.3f}, max {pair_cos.max():.3f})")

# ------------------------------------------------------------------ pass 2: interventions
rng = np.random.default_rng(4096)
records, decodes = [], []
STAGE_NAMES = ["embedding", "after layer 1", "after layer 2", "final (after layer 3)"]
for n_case, r in enumerate(allcases.itertuples()):
    S = states[r.row]
    st, mask, sites, delta = S["st"], S["mask"], S["sites"], S["delta"]
    rec, don, ori = (st[-1][i] for i in range(3))
    a = sites["a"]
    prefix = torch.tensor([tv.encode(r.prefix)[:-1]])
    conds, mems = [], []

    def add(label, memory, family, stage=3):
        conds.append(dict(condition=label, family=family, stage=stage,
                          memory_change=torch.linalg.vector_norm(memory - rec).item()))
        mems.append(memory)

    add("Unpatched", rec.clone(), "reference")
    add("Full donor", don.clone(), "reference")
    add("Original x states at a", torch.where(torch.isin(torch.arange(len(rec)), a)[:, None],
                                              ori, rec), "donor-derived")
    for s in range(4):
        for site in ["a", "b", "nonletter", "not a"]:
            x = st[s][0].clone()
            x[sites[site]] = st[s][1][sites[site]]
            add(f"Donor at {site} · {STAGE_NAMES[s]}", finish(x, s, mask) if s < 3 else x,
                "stage grid", s)
    norms = torch.linalg.vector_norm(delta, dim=-1)
    total = torch.linalg.vector_norm(delta)
    others = [o for o in allcases.row if o != r.row]
    shared = (unit(expl_dirs[[i for i, o in enumerate(expl_rows) if o != r.row]].mean(0))
              if r.cohort == "exploration" else shared_all)
    for k in range(K):
        x = rec.clone()
        x[a] += norms[:, None] * torch.nn.functional.normalize(torch.randn(len(a), 256), dim=-1)
        add("Random direction at a (same norms)", x, "magnitude control")
        pos = torch.as_tensor(rng.choice(sites["nonletter"].numpy(), len(a), replace=False))
        x = rec.clone()
        x[pos] += norms[torch.randperm(len(a))][:, None] * torch.nn.functional.normalize(
            torch.randn(len(a), 256), dim=-1)
        add("Random direction at nonletters (same norms)", x, "magnitude control")
        dn = don[pos] - rec[pos]
        scale = (total / torch.linalg.vector_norm(dn)).item()
        x = rec.clone()
        x[pos] += scale * dn
        add("Donor direction at nonletters, rescaled up to a-site norm", x, "magnitude control")
        conds[-1]["scale"] = scale
        x = rec.clone()
        x[a] += min(1.0, (torch.linalg.vector_norm(dn) / total).item()) * delta
        add("Donor at a, scaled down to nonletter norm (Codex)", x, "magnitude control")
        other = states[others[rng.integers(len(others))]]["mean_dir"]
        x = rec.clone()
        x[a] += norms[:, None] * other
        add("Another case's a-site direction (same norms)", x, "shared direction")
    x = rec.clone()
    x[a] += norms[:, None] * shared
    add("Shared direction at a (same norms)", x, "shared direction")
    proj = (delta @ shared)[:, None] * shared
    x = rec.clone()
    x[a] += delta - proj
    add("Donor at a minus shared component", x, "shared direction")
    x = rec.clone()
    x[a] += proj
    add("Only the shared component of donor at a", x, "shared direction")

    logits = next_logits(prefix, mems, mask)
    torch.testing.assert_close(logits[0], next_logits(prefix, [rec], mask)[0])
    # Sanity: the embedding-stage a patch is the identity; the embedding-stage b patch is the full donor.
    i_a0 = next(i for i, c in enumerate(conds) if c["condition"] == "Donor at a · embedding")
    i_b0 = next(i for i, c in enumerate(conds) if c["condition"] == "Donor at b · embedding")
    torch.testing.assert_close(logits[i_a0], logits[0], atol=2e-4, rtol=1e-4)
    torch.testing.assert_close(logits[i_b0], logits[1], atol=2e-4, rtol=1e-4)
    prob = logits.softmax(-1)
    for i, c in enumerate(conds):
        records.append(dict(row=r.row, cohort=r.cohort, **c, p_a=prob[i, A_ID].item(), p_x=prob[i, X_ID].item(),
                            log_odds=(logits[i, A_ID] - logits[i, X_ID]).item(),
                            top_a=int(logits[i].argmax() == A_ID)))

    # Whole-expression decoding with the patched memory held fixed for every step.
    pick = ["Unpatched", "Full donor", "Donor at a · final (after layer 3)", "Donor at a · after layer 2",
            "Donor at a · after layer 1", "Donor at b · after layer 1", "Donor at b · after layer 2",
            "Donor at b · final (after layer 3)", "Shared direction at a (same norms)"]
    idx = [next(i for i, c in enumerate(conds) if c["condition"] == p) for p in pick]
    memories = [mems[i] for i in idx] + [rec]
    outs = greedy(memories, mask, force={len(memories) - 1: (len(r.prefix), A_ID)})
    for label, out in zip(pick + ["Unpatched, force 'a' at first error"], outs):
        verdict = nr.verdict(out, r.expected)
        decodes.append(dict(row=r.row, cohort=r.cohort, condition=label, output=out, verdict=verdict,
                            correct=verdict in PASS, donor_frame=nr.verdict(out, r.expected.replace("b", "y")) in PASS,
                            absent_names=bool(set("xy") & variables(out)) if "Full donor" not in label
                            else bool(set("xb") & variables(out)),
                            first_char_a=len(out) > len(r.prefix) and out[:len(r.prefix) + 1] == r.prefix + "a"))
    if n_case % 40 == 0:
        say(f"  case {n_case}/{len(allcases)}  {time.time() - t0:.0f}s")

res = pd.DataFrame(records)
per = res.groupby(["cohort", "row", "condition", "family", "stage"], sort=False).mean(numeric_only=True).reset_index()
per.to_csv(OUT / "patch_conditions.csv", index=False)
dec = pd.DataFrame(decodes)
dec.to_csv(OUT / "patch_decoding.csv", index=False)

# ------------------------------------------------------------------ summaries
summary = []
for cohort_name, g in per.groupby("cohort", sort=False):
    base = g[g.condition.eq("Unpatched")].set_index("row").log_odds
    for cond, h in g.groupby("condition", sort=False):
        h = h.set_index("row")
        ci = boot(h.log_odds - base, seed=7)
        summary.append(dict(cohort=cohort_name, condition=cond, family=h.family.iloc[0], stage=h.stage.iloc[0],
                            n=len(h), p_a=h.p_a.mean(), p_x=h.p_x.mean(), top_a=h.top_a.sum(),
                            memory_change=h.memory_change.mean(), d_logodds=ci[0], lo=ci[1], hi=ci[2]))
summary = pd.DataFrame(summary)
summary.to_csv(OUT / "patch_summary.csv", index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 60)
for cohort_name, g in summary.groupby("cohort", sort=False):
    say(f"\n[{cohort_name}] n={g.n.iloc[0]}  mean P(a), P(x), count top-1 a (random sets: mean), "
        "final-memory change norm, change in log-odds(a:x) vs unpatched [95% source bootstrap]")
    say(g[["condition", "p_a", "p_x", "top_a", "memory_change", "d_logodds", "lo", "hi"]].round(3).to_string(index=False))

say("\n[specificity] paired differences in log-odds, same sources")
for cohort_name, g in per.groupby("cohort", sort=False):
    w = g.pivot(index="row", columns="condition", values="log_odds")
    for left, right in [("Donor at a · final (after layer 3)", "Random direction at a (same norms)"),
                        ("Random direction at a (same norms)", "Random direction at nonletters (same norms)"),
                        ("Donor at a · final (after layer 3)", "Donor direction at nonletters, rescaled up to a-site norm"),
                        ("Donor at a, scaled down to nonletter norm (Codex)", "Random direction at a (same norms)"),
                        ("Shared direction at a (same norms)", "Random direction at a (same norms)"),
                        ("Donor at a · final (after layer 3)", "Donor at a minus shared component")]:
        say(f"  [{cohort_name}] {left}  minus  {right}: {fmt(boot(w[left] - w[right], seed=9), 2)}")
scales = res[res.condition.str.startswith("Donor direction at nonletters")].scale
say(f"[magnitude] rescaling factor for nonletter donor deltas: median {scales.median():.2f}, "
    f"IQR {scales.quantile(.25):.2f}-{scales.quantile(.75):.2f}")

say("\n[whole expression] counts per cohort: first variable a | whole output proven correct | absent x/y in output")
tab = dec.groupby(["cohort", "condition"], sort=False).agg(n=("row", "size"), first_a=("first_char_a", "sum"),
                                                           correct=("correct", "sum"),
                                                           donor_frame=("donor_frame", "sum"),
                                                           absent=("absent_names", "sum"))
say(tab.to_string())
tab.reset_index().to_csv(OUT / "patch_decoding_summary.csv", index=False)

# ------------------------------------------------------------------ figure
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), layout="constrained",
                         gridspec_kw=dict(width_ratios=[1.05, 1.25, 1.1]))
# (a) stage x site heatmap, both cohorts pooled, fraction where a becomes top-1
grid = per[per.family.eq("stage grid")].copy()
grid["site"] = grid.condition.str.extract(r"Donor at (.*) · ")[0]
heat = grid.groupby(["site", "stage"]).top_a.mean().unstack().loc[["a", "b", "nonletter", "not a"]]
ax = axes[0]
im = ax.imshow(heat.to_numpy(), cmap="BuGn", vmin=0, vmax=1, aspect="auto")
for i in range(heat.shape[0]):
    for j in range(heat.shape[1]):
        v = heat.iat[i, j]
        note = {(0, 0): "\n(identity)", (1, 0): "\n(= full donor)"}.get((i, j), "")
        ax.text(j, i, f"{v:.0%}{note}", ha="center", va="center", color="white" if v > .6 else INK, fontsize=11)
ax.set(xticks=range(4), xticklabels=["Embedding", "After L1", "After L2", "Final (L3)"],
       yticks=range(4), yticklabels=["a sites", "b sites (donor: y)", "Non-letters", "Everything but a"],
       xlabel="Encoder stage where donor states are inserted",
       title=f"(a) Where must the donor change be inserted?\nshare of {per.row.nunique()} sources whose next token becomes a")

# (b) dose-response: final-memory change vs change in log-odds
ax = axes[1]
sm = summary[summary.cohort.eq("replication")] if (summary.cohort == "replication").any() else summary
palette = {"donor-derived": GREEN, "stage grid": "#5aa6ad", "magnitude control": GREY,
           "shared direction": PURPLE, "reference": INK}
pts = per.groupby(["condition", "family"]).agg(x=("memory_change", "mean")).reset_index()
base = per[per.condition.eq("Unpatched")].set_index(["cohort", "row"]).log_odds
per["d"] = per.log_odds.to_numpy() - base.loc[list(zip(per.cohort, per.row))].to_numpy()
show = ["Full donor", "Donor at a · final (after layer 3)", "Donor at a · after layer 2", "Donor at a · after layer 1",
        "Donor at b · final (after layer 3)", "Donor at nonletter · final (after layer 3)",
        "Random direction at a (same norms)", "Random direction at nonletters (same norms)",
        "Donor direction at nonletters, rescaled up to a-site norm",
        "Donor at a, scaled down to nonletter norm (Codex)", "Another case's a-site direction (same norms)",
        "Shared direction at a (same norms)", "Donor at a minus shared component",
        "Only the shared component of donor at a", "Original x states at a"]
short = {"Full donor": "full donor", "Donor at a · final (after layer 3)": "donor @a (final)",
         "Donor at a · after layer 2": "donor @a (after L2)", "Donor at a · after layer 1": "donor @a (after L1)",
         "Donor at b · final (after layer 3)": "donor @b (final)",
         "Donor at nonletter · final (after layer 3)": "donor @all non-letters",
         "Random direction at a (same norms)": "random dir @a",
         "Random direction at nonletters (same norms)": "random dir @non-letters",
         "Donor direction at nonletters, rescaled up to a-site norm": "donor dir @non-letters, upscaled",
         "Donor at a, scaled down to nonletter norm (Codex)": "donor @a, downscaled (Codex)",
         "Another case's a-site direction (same norms)": "other case's direction @a",
         "Shared direction at a (same norms)": "shared direction @a",
         "Donor at a minus shared component": "donor @a minus shared dir",
         "Only the shared component of donor at a": "shared component only",
         "Original x states at a": "original x states @a"}
for cond in show:
    h = per[per.condition.eq(cond)]
    fam = h.family.iloc[0]
    color = ORANGE if cond == "Original x states at a" else palette[fam]
    ci = boot(h.d, seed=3)
    xm = h.memory_change.mean()
    ax.errorbar(xm, ci[0], yerr=[[ci[0] - ci[1]], [ci[2] - ci[0]]], fmt="o", color=color, ms=7, capsize=3)
    ax.annotate(short[cond], (xm, ci[0]), xytext=(5, 3), textcoords="offset points", fontsize=8, color=color)
ax.axhline(0, color="0.6", lw=1, ls="--")
ax.set(xlabel="Size of the change to the final encoder memory (Frobenius norm)",
       ylabel="Change in log-odds of a vs x at the fixed prefix",
       title="(b) Is it the size or the content of the change?")

# (c) next token vs whole expression
ax = axes[2]
order = ["Unpatched", "Unpatched, force 'a' at first error", "Donor at a · final (after layer 3)",
         "Donor at a · after layer 2", "Donor at b · after layer 1", "Shared direction at a (same norms)", "Full donor"]
labels = ["Renamed input", "Force a once, then free", "Donor @a (final)", "Donor @a (after L2)",
          "Donor @b (after L1)", "Shared direction @a", "Full donor (a,y frame)"]
t = dec.groupby("condition").agg(first=("first_char_a", "mean"), whole=("correct", "mean"),
                                 donor=("donor_frame", "mean")).loc[order]
t.loc["Full donor", "whole"] = t.loc["Full donor", "donor"]
y = np.arange(len(order))
ax.barh(y - .19, t["first"], height=.36, color="#9cc9cd", label="Next character is a")
ax.barh(y + .19, t["whole"], height=.36, color=GREEN, label="Whole output proven correct")
for i, (f, w) in enumerate(zip(t["first"], t["whole"])):
    ax.text(f + .01, i - .19, f"{f:.0%}", va="center", fontsize=8)
    ax.text(w + .01, i + .19, f"{w:.0%}", va="center", fontsize=8)
ax.set(yticks=y, yticklabels=labels, xlim=(0, 1.12), title="(c) One character vs the whole expression")
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False, fontsize=8.5)
for a_ in axes[1:]:
    a_.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Patching the renamed input's encoder memory  ·  {per.row.nunique()} sources "
             f"({(allcases.cohort == 'exploration').sum()} exploration + {(allcases.cohort == 'replication').sum()} replication)",
             fontsize=14, weight="bold")
fig.savefig(FIG / "drafts" / "patching_audit.png", dpi=170, bbox_inches="tight", facecolor="white")
say(f"[done] {time.time() - t0:.0f}s")
