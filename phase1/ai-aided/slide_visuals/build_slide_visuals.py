"""Data + page for the two AI-led result visuals (slides 5 and 6).

Fig. A  "Rewrite fingerprint": every input the model solved, its outcome under each rewrite (one column per input).
Fig. B  "Name map": which (left, right) variable pairs occur in training, where each rewrite lands on that map,
        and where the model's answers go when given the unseen pair a, b.

Usage: python build_slide_visuals.py PROBES.csv TRAIN.csv OUT.html   (or import build_data / render, see 10_slide_visuals.ipynb)
  PROBES = probe_results_full.csv (or probe_results.csv), TRAIN = csv with src,trg of the training split
"""
import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

REWRITES = [  # probe name, slide label, example
    ("rename x -> c", "Familiar rename", "x → c"),
    ("swap operands", "Swap commutative operands", "x&~y → ~y&x"),
    ("swap x and y", "Exchange x and y throughout", "every x ↔ y"),
    ("add cancelling terms", "Insert cancelling terms", "… +(x&y) −(x&y)"),
    ("reorder terms", "Reorder terms", "a − b + c → c + a − b"),
    ("rename x,y -> a,b", "Rename pair", "x, y → a, b"),
]
NAMES = [r[0] for r in REWRITES]


def corners(expr, names=("a", "b")):
    from lin import parse, ev
    n = parse(expr)
    return tuple(ev(n, dict(zip(names, v))) for v in itertools.product((0, -1), repeat=2))



def build_data(probes_path, train_path):
    """Both figures' data. probes_path: probe results csv; train_path: csv with src (and trg) of the training split."""

    p = pd.read_csv(probes_path)
    p["ok"] = p.new_verdict.isin(["exact", "equivalent"])
    c = p[(p.orig == "correct") & p.probe.isin(NAMES)]

    # ------------------------------------------------------------------ A: fingerprint
    ok = c.pivot_table(index="row", columns="probe", values="ok", aggfunc="first")[NAMES].dropna().astype(int)
    pred = c.pivot_table(index="row", columns="probe", values="new_pred", aggfunc="first")[NAMES].reindex(ok.index)
    nsrc = c.pivot_table(index="row", columns="probe", values="new_src", aggfunc="first")[NAMES].reindex(ok.index)
    base = c.drop_duplicates("row").set_index("row").reindex(ok.index)
    pattern = ok.astype(str).agg("".join, axis=1)
    order = sorted(ok.index, key=lambda r: (pattern[r], -len(base.src[r])), reverse=True)  # icicle: 1s first, row by row
    cols = [{"row": int(r), "p": pattern[r], "src": base.src[r], "trg": base.trg[r],
             "new": [str(nsrc.at[r, n]) for n in NAMES], "out": ["" if pd.isna(pred.at[r, n]) else str(pred.at[r, n]) for n in NAMES]}
            for r in order]
    survived = ok.sum(axis=1)
    fig_a = {"rewrites": [{"label": l, "ex": e, "rate": float(ok[n].mean())} for n, l, e in REWRITES],
             "cols": cols, "n": len(ok),
             "dist": {int(k): int(v) for k, v in survived.value_counts().sort_index().items()},
             "all": int((survived == len(NAMES)).sum())}

    # pinned example for the screenshot: most common pattern, short input
    common = pattern.value_counts().index[0]
    cand = [i for i, col in enumerate(cols) if col["p"] == common]
    fig_a["pin"] = min(cand, key=lambda i: len(cols[i]["src"]))

    # ------------------------------------------------------------------ B: name map
    train = pd.read_csv(train_path)
    pairs, example = Counter(), {}
    for s in train.src:
        for a, b in re.findall(r"~?\(?~?([a-z])[&|^]\(?~?([a-z])", s):
            if a != b:
                pairs[a, b] += 1
                if (a, b) not in example or len(s) < len(example[a, b]):
                    example[a, b] = s
    letters = ["x", "y", "a", "b", "c", "d", "e", "t", "z"]
    rate = ok.mean()  # same 802 inputs as figure A

    ab = c[c.probe == "rename x,y -> a,b"].copy()
    ab["vars"] = ab.new_pred.fillna("").map(lambda s: "".join(sorted(set(re.findall(r"[a-z]", s)))))


    with_x = ab[ab.vars.str.contains("x")]
    fixed = 0
    for pr, t in zip(with_x.new_pred, with_x.new_trg):
        try:
            fixed += corners(pr.replace("x", "a")) == corners(t)
        except Exception:
            pass
    fig_b = {"letters": letters,
             "cells": [{"l": a, "r": b, "n": pairs.get((a, b), 0), "ex": example.get((a, b), "")}
                       for a in letters for b in letters if a != b],
             "rename_c": float(rate["rename x -> c"]), "swap_ops": float(rate["swap operands"]),
             "swap_xy": float(rate["swap x and y"]), "rename_ab": float(rate["rename x,y -> a,b"]),
             "ab_n": len(ab), "ab_x": float(len(with_x) / len(ab)), "ab_xb": float((ab.vars == "bx").mean()),
             "ab_fixed": float(fixed / len(with_x)), "x_left": pairs["x", "y"] + sum(pairs["x", k] for k in letters[2:]),
             "x_right": sum(pairs[k, "x"] for k in letters)}

    return {"a": fig_a, "b": fig_b, "probes": Path(probes_path).name}


def render(data):
    """The interactive page (both figures) as one HTML string."""
    page = (HERE / "slide_visuals_template.html").read_text()
    return page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    probes_path, train_path, out_path = sys.argv[1:4]
    d = build_data(probes_path, train_path)
    Path(out_path).write_text(render(d))
    print(f"A: {d['a']['n']} inputs · B: a,b→x {d['b']['ab_x']:.0%}, fixed {d['b']['ab_fixed']:.0%} · {out_path}")
