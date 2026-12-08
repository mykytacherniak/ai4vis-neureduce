"""Round 3: attention audit (claim C) and head-level maps for the x-instead-of-a error.

  C1  re-run Codex's head ablation (decoder L1 H1 and its comparison head) with an independently written hook
  C2  exhaustive zero-ablation of every decoder cross-attention head and every encoder self-attention head on the
      264 failing renamed inputs (rescue?) and on their working a,y donors (which heads are needed?)
  C3  controlled attention comparison at the error step: failing a,b input vs working a,y input vs original x,y
      (same expression, same decoder prefix, same positions)
  E5  which encoder heads write the rescuing signal? donor -> recipient patching of single head outputs at the
      a positions
Run:  python audit3_heads.py
"""
from contextlib import contextmanager
import time

import numpy as np
import pandas as pd

from audit3_common import HERE, OUT, Log, boot, ci, encode, model, next_logits, nr, pairs, same_function, sites, sv, tv, torch

log = Log("audit3_heads.txt")
t0 = time.time()
T1, T2 = HERE / "tables", HERE / "tables" / "round2"
AB = str.maketrans("xy", "ab")
HD = 32


@contextmanager
def zero_head(module, head):
    """Zero one head's output channels just before the attention module's output projection."""
    def pre(mod, args):
        x = args[0].clone()
        x[..., head * HD:(head + 1) * HD] = 0
        return (x,)
    handle = module.fc_o.register_forward_pre_hook(pre)
    try:
        yield
    finally:
        handle.remove()


# ---------------------------------------------------------------- cohort: 64 exploration + 200 replication
codex = pd.read_csv(T1 / "name_patching.csv", keep_default_na=False).drop_duplicates("row")
pc = pd.read_csv(T2 / "patch_conditions.csv")
rows = list(dict.fromkeys(pc.row))
cases = pd.DataFrame(dict(row=rows, src=[pairs[i][0] for i in rows], trg=[pairs[i][1] for i in rows]))
cases["recipient"] = cases.src.str.translate(AB)
cases["donor"] = cases.src.str.replace("x", "a")
cases["expected"] = cases.trg.str.translate(AB)
cases["donor_expected"] = cases.trg.str.replace("x", "a")
cases["prefix"] = [t[:next(i for i, c in enumerate(t) if c.isalpha())] for t in cases.expected]
chk = cases.merge(codex[["row", "prefix", "recipient", "donor"]], on="row", suffixes=("", "_codex"))
assert (chk.prefix == chk.prefix_codex).all() and (chk.recipient == chk.recipient_codex).all() and len(chk) == 64
log(f"[cohort] {len(cases)} cases; prefixes and strings rebuilt from the dataset match Codex's table for the 64")
base = [p["pred"] for p in nr.predict(model, cases.recipient.tolist(), sv, tv)]
base_d = [p["pred"] for p in nr.predict(model, cases.donor.tolist(), sv, tv)]
log(f"[cohort] unmodified model: renamed inputs correct {sum(same_function(o, e) is True for o, e in zip(base, cases.expected))}"
    f"/{len(cases)}; first variable written as x: {sum(o[len(p):len(p) + 1] == 'x' for o, p in zip(base, cases.prefix))}; "
    f"a,y donors correct {sum(same_function(o, e) is True for o, e in zip(base_d, cases.donor_expected))}/{len(cases)}")

# ---------------------------------------------------------------- C1: Codex's ablation, re-run
from cohort import cohort as codex_cohort  # selection of the 240-row cohort only

c240, _ = codex_cohort(pairs, *nr.notebook_split(len(pairs)))
hold = c240[c240.fold.eq("check")].reset_index(drop=True)
for label, head in [("selected head L1 H1", 0), ("comparison head L1 H4", 3)]:
    with zero_head(model.decoder.layers[0].encoder_attention, head):
        out = [p["pred"] for p in nr.predict(model, hold.new_src.tolist(), sv, tv, batch_size=64)]
    ok = np.array([nr.verdict(o, t) in ("exact", "equivalent") for o, t in zip(out, hold.new_trg)])
    failed = hold.outcome.eq("failed").to_numpy()
    log(f"[C1] {label}: failures rescued {ok[failed].sum()}/{failed.sum()}, successes spoiled "
        f"{(~ok[~failed]).sum()}/{(~failed).sum()}, predictions changed {sum(o != p for o, p in zip(out, hold.new_pred))}/120")

# ---------------------------------------------------------------- C2: every head, both attention types
abl = []
mods = [("decoder cross-attention", l, model.decoder.layers[l].encoder_attention) for l in range(3)] + \
       [("encoder self-attention", l, model.encoder.layers[l].self_attention) for l in range(3)]
for kind, l, mod in mods:
    for hd in range(8):
        with zero_head(mod, hd):
            out_r = [p["pred"] for p in nr.predict(model, cases.recipient.tolist(), sv, tv)]
            out_d = [p["pred"] for p in nr.predict(model, cases.donor.tolist(), sv, tv)]
        abl.append(dict(kind=kind, layer=l + 1, head=hd + 1,
                        rescued=np.mean([same_function(o, e) is True for o, e in zip(out_r, cases.expected)]),
                        recipient_first_a=np.mean([o[:len(p) + 1] == p + "a" for o, p in zip(out_r, cases.prefix)]),
                        donor_still_correct=np.mean([same_function(o, e) is True for o, e in zip(out_d, cases.donor_expected)]),
                        donor_first_x=np.mean([o[:len(p) + 1] == p + "x" for o, p in zip(out_d, cases.prefix)]),
                        donor_first_a=np.mean([o[:len(p) + 1] == p + "a" for o, p in zip(out_d, cases.prefix)])))
abl = pd.DataFrame(abl)
abl.to_csv(OUT / "head_ablation.csv", index=False)
log(f"[C2] zero-ablating any ONE of 48 heads: best rescue of failing inputs = {abl.rescued.max():.1%} "
    f"({abl.loc[abl.rescued.idxmax(), ['kind', 'layer', 'head']].tolist()}); "
    f"heads rescuing more than 5% of cases: {(abl.rescued > .05).sum()}")
log("[C2] working a,y donors: share whose first variable turns into x when one head is removed (top 8 heads)")
log(abl.sort_values("donor_first_x", ascending=False).head(8)[["kind", "layer", "head", "donor_first_x", "donor_first_a",
                                                               "donor_still_correct"]].round(3).to_string(index=False))
log(f"[C2] done {time.time() - t0:.0f}s")

# ---------------------------------------------------------------- C3: attention at the error step
captured = []


def grab(mod, args, out):
    captured.append(out[1][0, :, -1])        # [heads, source] for the last query position


@torch.inference_mode()
def attention_at(text, prefix):
    st, mask = encode(text)
    trg = torch.tensor([[nr.SOS] + [tv.stoi[c] for c in prefix]])
    captured.clear()
    handles = [l.encoder_attention.register_forward_hook(grab) for l in model.decoder.layers]
    model.decoder(trg, st[-1][None], model.make_trg_mask(trg), mask)
    for h_ in handles:
        h_.remove()
    return torch.stack(captured)             # [3, 8, source]


att = []
for r in cases.itertuples():
    a = sites(r.recipient, "a")
    b = sites(r.recipient, "b")
    A = {k: attention_at(t, r.prefix) for k, t in [("recipient", r.recipient), ("donor", r.donor), ("original", r.src)]}
    att.append(dict(row=r.row, **{f"{k}_name": v[:, :, a].sum(-1).numpy() for k, v in A.items()},
                    **{f"{k}_partner": v[:, :, b].sum(-1).numpy() for k, v in A.items()}))
name = {k: np.stack([x[f"{k}_name"] for x in att]) for k in ("recipient", "donor", "original")}   # [cases, 3, 8]
partner = {k: np.stack([x[f"{k}_partner"] for x in att]) for k in ("recipient", "donor", "original")}
np.savez_compressed(OUT / "attention_at_error.npz", rows=cases.row.to_numpy(), **{f"name_{k}": v for k, v in name.items()},
                    **{f"partner_{k}": v for k, v in partner.items()})
from instrumentation import trace as codex_trace  # cross-check of the extraction on 5 cases

dev = 0
for r in cases.head(5).itertuples():
    t = codex_trace(model, sv, tv, r.recipient)
    mine = attention_at(r.recipient, r.prefix).numpy()
    dev = max(dev, np.abs(t.cross[:, :, len(r.prefix)] - mine).max())
log(f"[C3] attention extraction vs Codex's trace on 5 cases: max |difference| = {dev:.1e}")
tot = {k: v.mean((1, 2)) for k, v in name.items()}
log(f"[C3] attention mass on the first-variable name positions at the error step, mean over the 24 heads: "
    f"failing a,b input {tot['recipient'].mean():.3f}, working a,y input {tot['donor'].mean():.3f}, "
    f"original x,y {tot['original'].mean():.3f}; failing - working {ci(boot(tot['recipient'] - tot['donor']))}")
diff = name["recipient"] - name["donor"]
recs = []
for l in range(3):
    for hd in range(8):
        b_ = boot(diff[:, l, hd], n=4000)
        recs.append(dict(layer=l + 1, head=hd + 1, failing=name["recipient"][:, l, hd].mean(),
                         working=name["donor"][:, l, hd].mean(), original=name["original"][:, l, hd].mean(),
                         diff=b_[0], lo=b_[1], hi=b_[2]))
heads = pd.DataFrame(recs)
heads.to_csv(OUT / "attention_heads.csv", index=False)
big = heads[(heads.lo > 0) | (heads.hi < 0)]
log(f"[C3] heads whose attention to the name differs between failing and working input (95% CI excludes 0): {len(big)}/24; "
    f"largest |difference| {heads['diff'].abs().max():.3f} at L{int(heads.loc[heads['diff'].abs().idxmax(), 'layer'])} "
    f"H{int(heads.loc[heads['diff'].abs().idxmax(), 'head'])}; correlation of per-head means failing vs working "
    f"{np.corrcoef(heads.failing, heads.working)[0, 1]:.3f}")
log(heads.sort_values("working", ascending=False).head(6).round(3).to_string(index=False))

# ---------------------------------------------------------------- E5: which encoder heads write the signal?
store = {}


def keep(layer):
    def pre(mod, args):
        store[layer] = args[0].detach().clone()
    return pre


@torch.inference_mode()
def run_with(text, patch=None):
    """Final encoder memory; patch = (layer, positions, channel slice, donor tensor) applied before fc_o."""
    ids = torch.tensor([sv.encode(text)])
    mask = (ids != nr.PAD)[:, None, None, :]
    handles = []
    if patch is None:
        handles = [l.self_attention.fc_o.register_forward_pre_hook(keep(i)) for i, l in enumerate(model.encoder.layers)]
    else:
        layer, pos, sl, donor = patch

        def pre(mod, args):
            x = args[0].clone()
            x[0, pos, sl] = donor[0, pos, sl]
            return (x,)
        handles = [model.encoder.layers[layer].self_attention.fc_o.register_forward_pre_hook(pre)]
    out = model.encoder(ids, mask)[0]
    for h_ in handles:
        h_.remove()
    return out, mask


A_ID, X_ID = tv.stoi["a"], tv.stoi["x"]
hp = []
for n, r in enumerate(cases.itertuples()):
    _, _ = run_with(r.donor)
    donor_act = dict(store)
    rec, mask = run_with(r.recipient)
    rec_act = dict(store)
    a = sites(r.recipient, "a")
    everything = torch.arange(rec.shape[0])
    mems, labels = [rec], [("none", 0, 0, "-")]
    for layer in range(3):
        for hd in range(8):
            for where, pos in [("a positions", a), ("all positions", everything)]:
                mems.append(run_with(r.recipient, (layer, pos, slice(hd * HD, (hd + 1) * HD), donor_act[layer]))[0])
                labels.append(("head", layer + 1, hd + 1, where))
        for where, pos in [("a positions", a), ("all positions", everything)]:
            mems.append(run_with(r.recipient, (layer, pos, slice(0, 256), donor_act[layer]))[0])
            labels.append(("whole attention layer", layer + 1, 0, where))
    lg = next_logits(mems, mask, r.prefix)
    lo = (lg[:, A_ID] - lg[:, X_ID]).numpy()
    top = (lg.argmax(-1) == A_ID).numpy()
    for (kind, layer, hd, where), v, t in zip(labels, lo, top):
        hp.append(dict(row=r.row, kind=kind, layer=layer, head=hd, where=where, d_lo=v - lo[0], top_a=int(t)))
    if n % 60 == 0:
        log(f"  head patching {n}/{len(cases)}  {time.time() - t0:.0f}s")
hp = pd.DataFrame(hp)
summary = hp.groupby(["kind", "where", "layer", "head"]).agg(d_lo=("d_lo", "mean"), top_a=("top_a", "mean")).reset_index()
summary.to_csv(OUT / "head_patching.csv", index=False)
log("[E5] donor -> recipient patching of encoder attention outputs (mean change in log-odds a:x; share emitting a)")
log(summary[summary.kind.eq("whole attention layer")].round(3).to_string(index=False))
hs = summary[summary.kind.eq("head") & summary["where"].eq("a positions")]
total = hs.groupby("layer").d_lo.sum()
log(f"[E5] single heads, patched at the a positions: largest effect {hs.d_lo.max():+.2f} log-odds "
    f"(L{int(hs.loc[hs.d_lo.idxmax(), 'layer'])} H{int(hs.loc[hs.d_lo.idxmax(), 'head'])}), share emitting a "
    f"{hs.top_a.max():.1%}; sum of single-head effects per layer {total.round(2).to_dict()}")
log(hs.sort_values("d_lo", ascending=False).head(8).round(3).to_string(index=False))
log(f"[done] {time.time() - t0:.0f}s")
