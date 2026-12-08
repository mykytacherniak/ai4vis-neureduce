"""Round 3 new experiment, part 4: free-running test of the role-swap prediction.

If u is a role signal, steering does not just break or fix an answer: it should produce one SPECIFIC answer, the
original target with the letters re-assigned as the swap predicts. Uses the letter-averaged direction u_shared
(tables/round3/u_shared.pt, estimated on the 64 exploration sources) on the 223 unseen sources, greedy decoding with
the pushed memory held for every step. Equivalence by the independent evaluator.
Run:  python steering_free.py
"""
import time

import pandas as pd

from audit3_common import HERE, ROOT, OUT, Log, encode, greedy, same_function, sites, torch

log = Log("steering_free.txt")
t0 = time.time()
sh = torch.load(OUT / "u_shared.pt")
u, alpha = sh["u"], sh["alpha"]
arch = pd.read_csv(ROOT / "phase1/ai-aided/probe_results_full.csv", keep_default_na=False)
arch = arch[arch.probe.eq("rename x,y -> a,b")].set_index("row")
rows = pd.read_csv(HERE / "tables/round2/decoder_prior_slot0.csv").row
# (label, letters for x and y, sign, steered letter, predicted letters for the x slots and the y slots)
TESTS = [("{a,y}: - u at a", "ay", "-", "a", "xa"), ("{t,y}: - u at t", "ty", "-", "t", "xt"),
         ("{x,b}: + u at b", "xb", "+", "b", "by"), ("{x,d}: + u at d", "xd", "+", "d", "dy"),
         ("{x,y}: - u at x", "xy", "-", "x", "xx"), ("{a,b}: + u at a", "ab", "+", "a", "ab"),
         ("{a,b}: + u at b", "ab", "+", "b", "bb")]
gen = torch.Generator().manual_seed(9)
out = []
for row in rows:
    src0, trg0 = arch.loc[row, "src"], arch.loc[row, "trg"]
    both = {"x", "y"} <= set(trg0)
    for label, (p, q), sign, letter, (px, py) in TESTS:
        src, trg = src0.translate(str.maketrans("xy", p + q)), trg0.translate(str.maketrans("xy", p + q))
        predicted = trg0.translate(str.maketrans("xy", px + py))
        st, mask = encode(src)
        pos = sites(src, letter)
        if not len(pos):
            continue
        pushed = st[-1].clone()
        pushed[pos] += (alpha if sign == "+" else -alpha) * u
        rnd = st[-1].clone()
        rnd[pos] += alpha * torch.nn.functional.normalize(torch.randn(len(pos), 256, generator=gen), dim=-1)
        for name, o in zip(["unchanged", "push along u", "random push"], greedy([st[-1], pushed, rnd], mask)):
            out.append(dict(row=row, test=label, condition=name, output=o, expected=trg, predicted=predicted,
                            needs_both=both, correct=same_function(o, trg) is True,
                            as_predicted=same_function(o, predicted) is True,
                            distinguishable=same_function(predicted, trg) is not True))
df = pd.DataFrame(out)
df.to_csv(OUT / "steering_free.csv", index=False)
log("Free-running outputs. 'as predicted' = equals the target with letters re-assigned as a role swap predicts;")
log("counted only on inputs where that predicted answer differs from the correct one.")
for test, g in df.groupby("test", sort=False):
    d = g[g.distinguishable]
    log(f"--- {test}   (predicted: x slots -> {g.predicted.iloc[0] and ''}{dict((t[0], t[4]) for t in TESTS)[test][0]}, "
        f"y slots -> {dict((t[0], t[4]) for t in TESTS)[test][1]};  n={g.row.nunique()}, distinguishable n={d.row.nunique()})")
    for cond, h in g.groupby("condition", sort=False):
        hd = h[h.distinguishable]
        log(f"    {cond:<14} correct {h.correct.mean():.1%}   as predicted by the swap "
            f"{hd.as_predicted.mean() if len(hd) else float('nan'):.1%}")
log(f"[done] {time.time() - t0:.0f}s")
