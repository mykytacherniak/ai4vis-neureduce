"""Round 3 new experiment, part 3: does u control WHERE the decoder looks?

audit3_heads.py showed that decoder layer-3 heads 4/5/6/8 attend to the renamed letter when the model writes it
correctly ({a,y}) and not when it fails ({a,b}). H-route: the direction u at a letter's position is what those heads
look for when they fill an x slot; adding u restores their attention, subtracting it removes it.
Competing: H-value (u only changes what is read; attention stays where it was).

Unseen cohort of 223 sources; u = letter-averaged direction from the 64 exploration sources (tables/round3/u_shared.pt;
--a-only uses the round-2 direction estimated from the letter a alone; that log is kept as attention_routing_u_a_only.txt).
At the first x-role slot (correct prefix), record cross-attention of every decoder head on the positions of the
x-role letter and of the y-role letter, for several inputs and interventions. Also: where does encoder head L3 H1
(the head whose output carries most of the rescue, see audit3_heads.py) look from the name positions?
Run:  python attention_routing.py
"""
import time

import numpy as np
import pandas as pd

from audit3_common import HERE, ROOT, OUT, Log, boot, ci, encode, model, nr, sites, sv, tv, torch

log = Log("attention_routing.txt")

t0 = time.time()
T2 = HERE / "tables" / "round2"
import sys
WHICH = "u_exploration" if "--a-only" in sys.argv else "u_shared"     # default: letter-averaged direction
saved = torch.load(OUT / f"{WHICH}.pt")
u, alpha = saved["u"], saved["alpha"]
arch = pd.read_csv(ROOT / "phase1/ai-aided/probe_results_full.csv", keep_default_na=False)
arch = arch[arch.probe.eq("rename x,y -> a,b")].set_index("row")
cohort = pd.read_csv(T2 / "decoder_prior_slot0.csv")[["row"]]
cohort["src"] = [arch.loc[r, "src"] for r in cohort.row]
cohort["trg"] = [arch.loc[r, "trg"] for r in cohort.row]
cohort = cohort[[next(c for c in t if c in "xy") == "x" for t in cohort.trg]].reset_index(drop=True)
log(f"[cohort] {len(cohort)} unseen sources whose first output variable is the x-role variable; direction: {WHICH}")

grabbed = []


def grab(mod, args, out):
    grabbed.append(out[1][0, :, -1])


@torch.inference_mode()
def cross_attention(mem, mask, prefix):
    trg = torch.tensor([[nr.SOS] + [tv.stoi[c] for c in prefix]])
    grabbed.clear()
    hs = [l.encoder_attention.register_forward_hook(grab) for l in model.decoder.layers]
    logits = model.decoder(trg, mem[None], model.make_trg_mask(trg), mask)[0][0, -1]
    for h_ in hs:
        h_.remove()
    return torch.stack(grabbed), tv.itos[int(logits.argmax())]          # [3, 8, S]


enc_grab = {}


def enc_hook(mod, args, out):
    enc_grab["a"] = out[1][0]                                             # [8, S, S]


@torch.inference_mode()
def encoder_l3_attention(text):
    ids = torch.tensor([sv.encode(text)])
    h_ = model.encoder.layers[2].self_attention.register_forward_hook(enc_hook)
    model.encoder(ids, (ids != nr.PAD)[:, None, None, :])
    h_.remove()
    return enc_grab["a"]


gen = torch.Generator().manual_seed(4)
CONDS = [("a,y  works", "ay", None), ("a,b  fails", "ab", None), ("a,b  + u at a", "ab", ("+", "p")),
         ("a,b  + random at a", "ab", ("r", "p")), ("a,y  - u at a", "ay", ("-", "p")),
         ("x,b  works", "xb", None), ("x,b  + u at b", "xb", ("+", "q")), ("x,y  original", "xy", None)]
att = np.zeros((len(cohort), len(CONDS), 3, 8, 2), dtype=np.float32)      # [..., 0]=x-role letter, 1=y-role letter
tops, enc_rows = [], []
examples = {}                       # per case: layer-3 attention for every condition (for the example figure)
for n, r in enumerate(cohort.itertuples()):
    i = next(k for k, c in enumerate(r.trg) if c in "xy")
    for k, (name, (p, q), iv) in enumerate(CONDS):
        tr = str.maketrans("xy", p + q)
        src, trg = r.src.translate(tr), r.trg.translate(tr)
        st, mask = encode(src)
        mem = st[-1].clone()
        ps, qs = sites(src, p), sites(src, q)
        if iv:
            pos = ps if iv[1] == "p" else qs
            if iv[0] == "r":
                mem[pos] += alpha * torch.nn.functional.normalize(torch.randn(len(pos), 256, generator=gen), dim=-1)
            else:
                mem[pos] += (alpha if iv[0] == "+" else -alpha) * u
        A, top = cross_attention(mem, mask, trg[:i])
        att[n, k, :, :, 0] = A[:, :, ps].sum(-1).numpy()
        att[n, k, :, :, 1] = A[:, :, qs].sum(-1).numpy() if len(qs) else 0
        tops.append(dict(row=r.row, condition=name, top=top, expected=p))
        examples.setdefault(r.row, {})[name] = dict(src=src, attention=A.numpy(), prefix=trg[:i], top=top)
    for ctx, (p, q) in [("a,y", "ay"), ("a,b", "ab"), ("x,b", "xb")]:
        src = r.src.translate(str.maketrans("xy", p + q))
        E = encoder_l3_attention(src)
        rare, partner = (p, q) if ctx != "x,b" else (q, p)
        rs, pt = sites(src, rare), sites(src, partner)
        if len(rs) and len(pt):
            m = E[:, rs][:, :, pt].sum(-1).mean(-1).numpy()               # per head: mass from name queries on partner keys
            enc_rows.append(dict(row=r.row, context=ctx, **{f"h{h + 1}": float(m[h]) for h in range(8)},
                                 partner_share_of_positions=len(pt) / E.shape[-1]))
    if n % 50 == 0:
        log(f"  {n}/{len(cohort)}  {time.time() - t0:.0f}s")
names = [c[0] for c in CONDS]
np.savez_compressed(OUT / "attention_routing.npz", att=att, conditions=names, rows=cohort.row.to_numpy())
tops = pd.DataFrame(tops)
tops.to_csv(OUT / "attention_routing_tops.csv", index=False)
# Example for the figure, chosen by rule: among inputs of at most 34 characters, the case whose attention on the
# renamed letter (layer-3 heads 4/5/6/8) is closest to the cohort means in the three displayed conditions.
show = [names.index(k) for k in ("a,y  works", "a,b  fails", "a,b  + u at a")]
vals = att[:, show, 2][:, :, [3, 4, 5, 7]].mean(2)[:, :, 0]               # [cases, 3]
dist = np.abs(vals - vals.mean(0)).sum(1)
dist[cohort.src.str.len().to_numpy() > 34] = np.inf
pick = int(np.argmin(dist))
np.save(OUT / "attention_routing_example.npy", examples[cohort.row.iloc[pick]], allow_pickle=True)
log(f"[example] test row {cohort.row.iloc[pick]}: attention on the renamed letter {vals[pick].round(2).tolist()} "
    f"(cohort means {vals.mean(0).round(2).tolist()})")
enc = pd.DataFrame(enc_rows)
enc.to_csv(OUT / "encoder_l3_attention.csv", index=False)

COPY = [3, 4, 5, 7]                       # decoder layer-3 heads 4, 5, 6, 8 (zero-based), named in audit3_heads.py
log("[routing] decoder layer 3, mean over heads 4/5/6/8: attention at the first x slot on the x-role letter | y-role letter;"
    " what gets written")
rec = []
for k, name in enumerate(names):
    m = att[:, k, 2][:, COPY].mean(1)                                     # [cases, 2]
    b0, b1 = boot(m[:, 0]), boot(m[:, 1])
    g = tops[tops.condition.eq(name)]
    wrote = g.top.value_counts(normalize=True).head(3)
    rec.append(dict(condition=name, on_x_role_letter=b0[0], lo=b0[1], hi=b0[2], on_y_role_letter=b1[0],
                    all_heads_x_role=float(att[:, k, :, :, 0].mean())))
    log(f"  {name:<20} {b0[0]:.3f} [{b0[1]:.3f}, {b0[2]:.3f}] | {b1[0]:.3f}   writes: "
        + ", ".join(f"{t} {v:.0%}" for t, v in wrote.items()))
pd.DataFrame(rec).to_csv(OUT / "attention_routing_summary.csv", index=False)
d = att[:, names.index("a,b  + u at a"), 2][:, COPY].mean(1)[:, 0] - att[:, names.index("a,b  fails"), 2][:, COPY].mean(1)[:, 0]
dr = att[:, names.index("a,b  + random at a"), 2][:, COPY].mean(1)[:, 0] - att[:, names.index("a,b  fails"), 2][:, COPY].mean(1)[:, 0]
log(f"[routing] change in that attention when u is added to the failing input: {ci(boot(d))}; random push: {ci(boot(dr))}")
per_head = pd.DataFrame([dict(layer=l + 1, head=h + 1, **{names[k]: float(att[:, k, l, h, 0].mean()) for k in range(len(names))})
                         for l in range(3) for h in range(8)])
per_head.to_csv(OUT / "attention_routing_heads.csv", index=False)
log("[routing] per head, attention on the x-role letter (decoder layer 3 only)")
log(per_head[per_head.layer.eq(3)].round(2).to_string(index=False))
log("[encoder L3] attention from the renamed letter's positions to its partner letter, per head (mean over cases)")
log(enc.groupby("context")[[f"h{h}" for h in range(1, 9)] + ["partner_share_of_positions"]].mean().round(3).to_string())
log(f"[done] {time.time() - t0:.0f}s")
