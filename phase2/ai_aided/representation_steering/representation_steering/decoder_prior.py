"""New experiment (round 2): decoder name prior vs encoder name evidence.

Hypothesis H-dec: at a variable slot the decoder carries a learned preference for familiar names (x, y) that can
override encoder evidence for the renamed letter. Competing: E1 (encoder supplies weaker evidence for a/b than for
x/y) and E2 (decoder mostly copies names from its own earlier output).

Design (teacher forcing, no retraining, original tokenization):
  memory  in {name-blind, renamed a,b, original x,y, swapped y,x, rename-averaged}
  history in {a,b names, x,y names}
Name-blind memory: letter keys masked in encoder self-attention and in decoder cross-attention, so no position the
decoder can read carries variable identity. Rename-averaged memory: mean final encoder states over the 12 ordered
assignments of two distinct letters from {x,y,a,b}. LO = logit(renamed letter) - logit(original letter) at a slot.

Run:  python decoder_prior.py
"""
from contextlib import ExitStack
from itertools import permutations
import time

import numpy as np
import pandas as pd

from cohort import PASS, cohort, variables
from instrumentation import HERE, ROOT, SEED, setup, nr, torch
from round2_common import OUT, FIG, GREEN, ORANGE, INK, GREY, PURPLE, boot, fmt, NearDuplicateIndex

LOG = open(OUT / "decoder_prior.txt", "w", encoding="utf8")


def say(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.write(text + "\n")
    LOG.flush()


t0 = time.time()
model, sv, tv, pairs, train_idx, test_idx = setup()
train_src = [pairs[i][0] for i in sorted(train_idx)]
exact_train = set(train_src)
index = NearDuplicateIndex(train_src, k=3)
LETTER_IDS = torch.tensor([sv.stoi[c] for c in sv.itos if len(c) == 1 and c.isalpha()])
OUT_LETTERS = [c for c in "xyzabc" if c in tv.stoi]

# ------------------------------------------------------------------ cohort: unseen x,y sources renamed to a,b
cases, _ = cohort(pairs, train_idx, test_idx)
used = set(cases.row) | set(pd.read_csv(HERE / "tables/name_patching.csv").row)
try:
    used |= set(pd.read_csv(OUT / "patch_conditions.csv").row)
except FileNotFoundError:
    pass
archive = pd.read_csv(ROOT / "phase1/ai-aided/probe_results_full.csv", keep_default_na=False)
pool = archive[(archive.probe == "rename x,y -> a,b") & archive.orig.eq("correct") &
               (archive.orig_pred == archive.trg) & ~archive.row.isin(used)].copy()
pool = pool[pool.src.map(variables).map(lambda v: v == {"x", "y"}) &
            pool.trg.map(variables).map(lambda v: bool(v) and v <= {"x", "y"})]
pool["outcome"] = np.where(pool.new_verdict.isin(PASS), "success", "failure")
rng = np.random.default_rng(SEED + 202)
chosen = []
for outcome, g in pool.groupby("outcome"):
    k = 0
    for r in g.sample(frac=1, random_state=rng).itertuples():
        if k == 500:
            break
        if r.src in exact_train or index.classify(r.src) != "unseen":
            continue
        assert r.new_src == r.src.translate(str.maketrans("xy", "ab"))
        assert r.new_trg == r.trg.translate(str.maketrans("xy", "ab"))
        chosen.append(r)
        k += 1
data = pd.DataFrame(chosen).drop(columns="Index")
say(f"[cohort] {len(data)} unseen sources: {data.outcome.value_counts().to_dict()} "
    f"(pool {len(pool)}; outcome from archived greedy decoding)")
# Live check of archived predictions on a subsample.
chk = data.sample(60, random_state=1)
live = nr.predict(model, chk.new_src.tolist(), sv, tv)
assert all(p["pred"] == a for p, a in zip(live, chk.new_pred)), "archive does not match live model"

# ------------------------------------------------------------------ capture decoder layer outputs (logit lens)
captured = []


def hook(module, args, out):
    captured.append(out[0])


@torch.inference_mode()
def run(src_ids, memory, src_mask, trg_text):
    """Teacher-forced logits [n_layers, T, V] for target text under the given memory."""
    trg = torch.tensor([tv.encode(trg_text)[:-1]])
    captured.clear()
    with ExitStack() as stack:
        for layer in model.decoder.layers:
            stack.callback(layer.register_forward_hook(hook).remove)
        final, _ = model.decoder(trg, memory[None], model.make_trg_mask(trg), src_mask)
    lens = torch.stack([model.decoder.fc_out(h[0]) for h in captured])
    torch.testing.assert_close(lens[-1], final[0])
    return lens


@torch.inference_mode()
def encode(text, blind=False):
    ids = torch.tensor([sv.encode(text)])
    mask = model.make_src_mask(ids)
    if blind:
        mask = mask & ~torch.isin(ids, LETTER_IDS)[:, None, None, :]
    return model.encoder(ids, mask)[0], mask


MAPS = {"ab": str.maketrans("xy", "ab"), "xy": str.maketrans("", ""), "yx": str.maketrans("xy", "yx")}
records, letters_blind, examples = [], [], {}
for n, r in enumerate(data.itertuples()):
    mems = {}
    for frame in ("ab", "xy", "yx"):
        mems[frame] = encode(r.src.translate(MAPS[frame]))
    blind_ab, mask_b = encode(r.src.translate(MAPS["ab"]), blind=True)
    blind_xy, _ = encode(r.src, blind=True)
    keep = ~torch.isin(torch.tensor(sv.encode(r.src)), LETTER_IDS)
    torch.testing.assert_close(blind_ab[keep], blind_xy[keep])     # name-blind memory is name independent
    mems["blind"] = (blind_ab, mask_b)
    avg = []
    for p, q in permutations("xyab", 2):
        avg.append(encode(r.src.translate(str.maketrans("xy", p + q)))[0])
    mems["avg"] = (torch.stack(avg).mean(0), mems["xy"][1])
    slots = [i for i, c in enumerate(r.trg) if c in "xy"]
    conditions = [(m, h) for m in ("blind", "ab", "xy", "avg") for h in ("ab", "xy")] + [("yx", "yx"), ("blind", "yx")]
    for mem_name, hist in conditions:
        memory, mask = mems[mem_name]
        target = r.trg.translate(MAPS[hist])
        lens = run(None, memory, mask, target)
        for j, i in enumerate(slots):
            old = r.trg[i]                       # letter in the original frame
            new = old.translate(MAPS["yx"] if hist == "yx" else MAPS["ab"])
            lo = (lens[:, i, tv.stoi[new]] - lens[:, i, tv.stoi[old]]).tolist()
            p = lens[-1, i].softmax(-1)
            records.append(dict(row=r.row, outcome=r.outcome, slot=j, pos=i, old=old, memory=mem_name,
                                history=hist, lo_L1=lo[0], lo_L2=lo[1], lo=lo[2],
                                p_new=p[tv.stoi[new]].item(), p_old=p[tv.stoi[old]].item(),
                                top=tv.itos[p.argmax().item()]))
            if mem_name == "blind" and hist == "ab" and j == 0:
                letters_blind.append({c: p[tv.stoi[c]].item() for c in OUT_LETTERS} | dict(row=r.row))
    if n % 100 == 0:
        say(f"  {n}/{len(data)}  {time.time() - t0:.0f}s")

df = pd.DataFrame(records)
df.to_csv(OUT / "decoder_prior_slots.csv", index=False)
first = df[df.slot.eq(0)]
# Greedy consistency check: at slot 0 the renamed memory's top token should reproduce archived first variables
# for failures whose first error is the first variable.
say(f"[slots] {len(df)} slot-condition records; cases with >=2 variable slots: "
    f"{df[df.slot.ge(1)].row.nunique()}")

# ------------------------------------------------------------------ analysis 1: first variable slot
w = first[first.history.eq("ab") & first.memory.isin(["blind", "ab", "xy", "avg"])].pivot_table(index=["row", "outcome"], columns="memory", values="lo").reset_index()
w["yx"] = first[first.memory.eq("yx") & first.history.eq("yx")].set_index("row").loc[w.row, "lo"].to_numpy()
w["evid_ab"] = w["ab"] - w["blind"]
w["evid_xy"] = w["blind"] - w["xy"]
say("\n[slot 0] log-odds renamed:original letter. prior = name-blind memory; evidence = shift from prior")
for outcome, g in list(w.groupby("outcome")) + [("all", w)]:
    say(f"  {outcome:<8} n={len(g)}  prior {fmt(boot(g.blind, seed=1), 2)}  avg-memory prior {fmt(boot(g.avg, seed=2), 2)}"
        f"  renamed {fmt(boot(g['ab'], seed=3), 2)}  original {fmt(boot(g.xy, seed=4), 2)}")
    say(f"           evidence toward a {fmt(boot(g.evid_ab, seed=5), 2)}   evidence toward x {fmt(boot(g.evid_xy, seed=6), 2)}"
        f"   asymmetry (x minus a) {fmt(boot(g.evid_xy - g.evid_ab, seed=7), 2)}")
say(f"  prior favors the original letter (blind LO<0) in {(w.blind < 0).mean():.1%} of cases; "
    f"renamed memory wins (LO>0) in {(w['ab'] > 0).mean():.1%}")
# Which component separates failures from successes?
from scipy.stats import mannwhitneyu


def auc(a, b):
    return mannwhitneyu(a, b).statistic / (len(a) * len(b))


f, s = w[w.outcome.eq("failure")], w[w.outcome.eq("success")]
say(f"  AUC success>failure: prior {auc(s.blind, f.blind):.3f}, encoder evidence toward a {auc(s.evid_ab, f.evid_ab):.3f}, "
    f"evidence toward x {auc(f.evid_xy, s.evid_xy):.3f} (failure>success), final LO {auc(s['ab'], f['ab']):.3f}")
cov = np.cov(w.blind, w.evid_ab)
say(f"  variance of renamed LO: prior {cov[0, 0]:.2f}, evidence {cov[1, 1]:.2f}, 2*cov {2 * cov[0, 1]:.2f}; "
    f"corr(prior, evidence) {np.corrcoef(w.blind, w.evid_ab)[0, 1]:.2f}")
w["blind_yx"] = first[first.memory.eq("blind") & first.history.eq("yx")].set_index("row").loc[w.row, "lo"].to_numpy()
w["evid_yx"] = w.yx - w.blind_yx
say(f"  swapped y,x input: prior LO(swapped:original) {fmt(boot(w.blind_yx, seed=8), 2)}; with swapped memory "
    f"{fmt(boot(w.yx, seed=9), 2)}; encoder evidence toward swapped name {fmt(boot(w.evid_yx, seed=10), 2)}")
pb = pd.DataFrame(letters_blind)
say(f"  name-blind next-letter distribution at slot 0 (mean prob): "
    f"{pb[OUT_LETTERS].mean().round(4).to_dict()}")
w.to_csv(OUT / "decoder_prior_slot0.csv", index=False)

# ------------------------------------------------------------------ analysis 2: later slots, memory x history
later = df[df.slot.ge(1) & df.memory.isin(["blind", "ab", "xy", "avg"]) & df.history.isin(["ab", "xy"])]
cell = later.groupby(["row", "outcome", "memory", "history"])[["lo", "p_new"]].mean().reset_index()
say("\n[slots >= 1] mean over cases of within-case mean LO (renamed:original) [95% case bootstrap]")
mat = {}
for (mem, hist), g in cell.groupby(["memory", "history"]):
    ci = boot(g.lo, seed=13)
    mat[mem, hist] = (ci, g.p_new.mean())
    say(f"  memory {mem:<5} history {hist}:  LO {fmt(ci, 2)}   mean P(renamed letter) {g.p_new.mean():.3f}   n={len(g)}")
pv = cell.pivot_table(index="row", columns=["memory", "history"], values="lo")
say(f"  history effect with renamed memory (ab hist - xy hist): {fmt(boot(pv['ab', 'ab'] - pv['ab', 'xy'], seed=14), 2)}")
say(f"  memory effect with renamed history (ab mem - xy mem):   {fmt(boot(pv['ab', 'ab'] - pv['xy', 'ab'], seed=15), 2)}")
say(f"  history effect with blind memory:                         {fmt(boot(pv['blind', 'ab'] - pv['blind', 'xy'], seed=16), 2)}")
say(f"  conflict (xy memory, ab history) follows history in "
    f"{(pv['xy', 'ab'] > 0).mean():.1%} of cases; (ab memory, xy history) follows memory in {(pv['ab', 'xy'] > 0).mean():.1%}")

# ------------------------------------------------------------------ analysis 3: logit lens at slot 0
lens = first[first.history.eq("ab") & first.memory.isin(["blind", "ab", "xy"])]
say("\n[logit lens, slot 0] mean LO by decoder layer")
say(lens.groupby(["outcome", "memory"])[["lo_L1", "lo_L2", "lo"]].mean().round(2).to_string())

# ------------------------------------------------------------------ figure
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), layout="constrained", gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
ax = axes[0]
for k, (outcome, g) in enumerate([("failure", f), ("success", s)]):
    y0 = 1 - k
    pr, ab, xy = (boot(g[c], seed=20 + k) for c in ("blind", "ab", "xy"))
    ax.annotate("", xy=(ab[0], y0 + .12), xytext=(pr[0], y0 + .12),
                arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=2.4))
    ax.annotate("", xy=(xy[0], y0 - .12), xytext=(pr[0], y0 - .12),
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.4))
    ax.errorbar(pr[0], y0, xerr=[[pr[0] - pr[1]], [pr[2] - pr[0]]], fmt="o", color=INK, ms=9, capsize=4)
    ax.text(pr[0], y0 + .3, f"decoder prior\n{pr[0]:+.1f}", ha="center", fontsize=9, color=INK)
    ax.text(ab[0], y0 + .2, f"a,b memory {ab[0]:+.1f}", ha="center", fontsize=9, color=GREEN)
    ax.text(xy[0], y0 - .3, f"x,y memory {xy[0]:+.1f}", ha="center", fontsize=9, color=ORANGE)
ax.axvline(0, color="0.5", lw=1, ls="--")
ax.set(yticks=[1, 0], yticklabels=[f"Renaming fails\n(n={len(f)})", f"Renaming succeeds\n(n={len(s)})"],
       ylim=(-.6, 1.6), xlabel="Log-odds at the first variable: renamed letter (a/b) vs original (x/y)",
       title="(a) Tug of war at the first variable slot\nname-blind prior, then what each encoder memory adds")
ax.text(.99, .02, "right of 0: decoder emits the renamed letter", transform=ax.transAxes, ha="right", fontsize=8.5,
        color="0.4")
ax = axes[1]
mems, hists = ["blind", "avg", "ab", "xy"], ["ab", "xy"]
M = np.array([[mat[m, h][1] for m in mems] for h in hists])
im = ax.imshow(M, cmap="BuGn", vmin=0, vmax=1, aspect="auto")
for i in range(2):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.0%}\nLO {mat[mems[j], hists[i]][0][0]:+.1f}", ha="center", va="center",
                color="white" if M[i, j] > .6 else INK, fontsize=10)
ax.set(xticks=range(4), xticklabels=["Name-blind", "Rename-\naveraged", "Renamed\n(a,b input)", "Original\n(x,y input)"],
       yticks=range(2), yticklabels=["Earlier names\nwere a,b", "Earlier names\nwere x,y"],
       xlabel="Encoder memory", title="(b) Later variable slots: who decides the name?\nmean P(renamed letter)")
fig.colorbar(im, ax=ax, shrink=.8)
ax = axes[2]
for (outcome, mem), g in lens.groupby(["outcome", "memory"]):
    color = {"blind": INK, "ab": GREEN, "xy": ORANGE}[mem]
    ax.plot([1, 2, 3], g[["lo_L1", "lo_L2", "lo"]].mean(), marker="o", color=color,
            ls="-" if outcome == "failure" else ":", label=f"{ {'blind': 'name-blind', 'ab': 'a,b memory', 'xy': 'x,y memory'}[mem]} · {outcome}")
ax.axhline(0, color="0.5", lw=1, ls="--")
ax.set(xticks=[1, 2, 3], xticklabels=["Decoder L1", "Decoder L2", "Decoder L3 (output)"],
       ylabel="Logit-lens log-odds a vs x at slot 0", title="(c) Where in the decoder does the preference form?")
ax.legend(fontsize=7.5, frameon=False)
for a_ in (axes[0], axes[2]):
    a_.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"Decoder name prior versus encoder name evidence  ·  {len(data)} unseen sources renamed x,y → a,b",
             fontsize=14, weight="bold")
fig.savefig(FIG / "drafts" / "decoder_prior.png", dpi=170, bbox_inches="tight", facecolor="white")
say(f"[done] {time.time() - t0:.0f}s")
