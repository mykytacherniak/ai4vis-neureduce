"""Outcome-balanced held-out dyads shared by both investigations."""
from collections import Counter
import re

import numpy as np
import pandas as pd

from instrumentation import ROOT, SEED, nr

PROBES = ["swap operands", "reorder terms", "add cancelling terms", "swap x and y",
          "rename x -> c", "rename x,y -> a,b"]
MAPS = {"swap x and y": {"x": "y", "y": "x"}, "rename x -> c": {"x": "c"},
        "rename x,y -> a,b": {"x": "a", "y": "b"}}
PASS = {"exact", "equivalent"}
FAIL = {"invalid", "wrong"}


def variables(expr):
    return set(re.findall("[a-z]", expr))


def admissible(r, audit):
    mapping = str.maketrans(MAPS.get(r.probe, {}))
    if r.src == r.new_src:
        audit["no-op"] += 1
        return False
    # Compare in the new variable frame, including independent input-to-input proof.
    checks = [(r.src, r.trg), (r.src.translate(mapping), r.new_src),
              (r.trg.translate(mapping), r.new_trg), (r.new_src, r.new_trg)]
    if any(nr.verdict(a, b) not in PASS for a, b in checks):
        audit["unproved or changed semantics"] += 1
        return False
    return True


def cohort(pairs, train_idx, test_idx, n_matches=20):
    probes = pd.read_csv(ROOT / "phase1/ai-aided/probe_results_full.csv", keep_default_na=False)
    test = pd.read_csv(ROOT / "data/predictions_test.csv", keep_default_na=False).set_index("row")
    assert set(test.index) == set(test_idx) and set(test_idx).isdisjoint(train_idx)
    eligible = probes[probes.orig.eq("correct") & probes.new_verdict.isin(PASS | FAIL)].copy()
    eligible["names"] = eligible.src.map(lambda s: "".join(sorted(variables(s))))
    rng = np.random.default_rng(SEED)
    selected, used, audit = [], set(), Counter()
    for probe in PROBES:
        group = eligible[eligible.probe.eq(probe)].sample(frac=1, random_state=rng)
        successes = group[group.new_verdict.isin(PASS)]
        pools = {k: g for k, g in successes.groupby(["trg", "names"])}
        matched = 0
        for failure in group[group.new_verdict.isin(FAIL)].itertuples():
            if matched == n_matches:
                break
            key = (failure.trg, failure.names)
            if failure.row in used or key not in pools:
                continue
            if not admissible(failure, audit):
                continue
            controls = pools[key]
            gaps = (controls.src.str.len() - len(failure.src)).abs()
            for idx in gaps[gaps <= 4].sort_values(kind="stable").index:
                control = controls.loc[idx]
                if control.row in used or control.src == failure.src or not admissible(control, audit):
                    continue
                for r, outcome in [(failure, "failed"), (control, "retained")]:
                    assert r.row in test.index and test.at[r.row, "correct"]
                    assert (r.src, r.trg) == pairs[r.row]
                    assert r.orig_pred == test.at[r.row, "pred"]
                    selected.append(dict(probe=probe, match=f"{probe}/{matched:02d}", row=r.row,
                                         outcome=outcome, fold="discovery" if matched % 2 == 0 else "check",
                                         src=r.src, trg=r.trg, pred=r.orig_pred, new_src=r.new_src,
                                         new_trg=r.new_trg, new_pred=r.new_pred))
                    used.add(r.row)
                matched += 1
                break
        if matched < n_matches:
            raise ValueError(f"Only {matched} matched dyads for {probe}")
    return pd.DataFrame(selected), dict(audit)


def foil(expr, rng):
    """Prefer transposing two distinct binary bitwise signs (same character bag).

    When impossible, substitute one bitwise sign. Require an actual counterexample.
    """
    pos = [i for i, ch in enumerate(expr) if ch in "&|^"]
    swaps = [(i, j) for i in pos for j in pos if i < j and expr[i] != expr[j]]
    rng.shuffle(swaps)
    for i, j in swaps:
        s = list(expr)
        s[i], s[j] = s[j], s[i]
        candidate = "".join(s)
        if nr.verdict(candidate, expr) == "wrong":
            return candidate, "transposition"
    alternatives = [(i, op) for i in pos for op in "&|^" if op != expr[i]]
    rng.shuffle(alternatives)
    for i, op in alternatives:
        candidate = expr[:i] + op + expr[i+1:]
        if nr.verdict(candidate, expr) == "wrong":
            return candidate, "substitution"
    return None, "unavailable"
