"""Shared helpers for the round-2 validation (Claude Code, 2026-12-02).

Outputs go to tables/round2 and figures/round2 so Codex's round-1 files keep their provenance.
"""
from itertools import permutations
import re

import numpy as np

from instrumentation import HERE, nr
from order_validation import signed_terms

OUT = HERE / "tables" / "round2"
FIG = HERE / "figures" / "round2"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
(FIG / "drafts").mkdir(exist_ok=True)

GREEN, ORANGE, INK, GREY, PURPLE = "#006d77", "#ae451e", "#223547", "#8391a1", "#6843a0"
LETTERS = re.compile("[a-z]")


def boot(values, n=4000, seed=0):
    """Mean and percentile 95% interval, resampling the given units (sources) with replacement."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    draws = np.random.default_rng(seed).choice(values, (n, len(values))).mean(axis=1)
    return np.array([values.mean(), *np.quantile(draws, [.025, .975])])


def fmt(ci, digits=3):
    return f"{ci[0]:+.{digits}f} [{ci[1]:+.{digits}f}, {ci[2]:+.{digits}f}]"


def term_key(expr):
    """Order-free key: multiset of signed top-level terms (exact variable names)."""
    try:
        return tuple(sorted(signed_terms(expr)))
    except Exception:
        return None


def canonical_term_key(expr):
    """Rename- and order-free key: minimum term multiset over all bijections of variable names."""
    names = sorted(set(LETTERS.findall(expr)))
    if len(names) > 4:
        return term_key(expr)
    best = None
    for perm in permutations(names):
        mapping = str.maketrans(dict(zip(perm, "PQRS"[:len(names)])))
        key = term_key(expr.translate(mapping))
        if key is not None and (best is None or key < best):
            best = key
    return best


def canonical_names(expr):
    """Rename variables by order of first appearance (surface canonicalization for n-gram baselines)."""
    order = []
    for ch in LETTERS.findall(expr):
        if ch not in order:
            order.append(ch)
    return expr.translate(str.maketrans(dict(zip(order, "PQRSTU"[:len(order)]))))


# ----------------------------------------------------------------------------- semantic fingerprints
_RNG = np.random.default_rng(99)
_ENVS = [{c: int(v) for c, v in zip("abcdefghijklmnopqrstuvwxyz", _RNG.integers(0, 2**63, 26))}
         for _ in range(12)]
_MASK = (1 << 64) - 1


def fingerprint(expr):
    """Values on 12 random 64-bit environments. Equivalent => equal; equal => equivalent w.h.p."""
    try:
        tree = nr.parse(expr)
    except Exception:
        return None
    return tuple(nr.evaluate(tree, env) & _MASK for env in _ENVS)


def alpha_fingerprint(expr):
    """Fingerprint up to a bijective renaming of the expression's own variables."""
    names = sorted(set(LETTERS.findall(expr)))
    if len(names) > 4:
        return fingerprint(expr)
    best = None
    for perm in permutations(names):
        fp = fingerprint(expr.translate(str.maketrans(dict(zip(perm, "pqrs"[:len(names)])))))
        if fp is not None and (best is None or fp < best):
            best = fp
    return best


def levenshtein_within(a, b, k):
    """Banded Levenshtein; returns distance if <= k else k+1."""
    if abs(len(a) - len(b)) > k:
        return k + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [k + 1] * len(b)
        lo, hi = max(1, i - k), min(len(b), i + k)
        for j in range(lo, hi + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != b[j - 1]))
        if min(cur) > k:
            return k + 1
        prev = cur
    return min(prev[-1], k + 1)


class NearDuplicateIndex:
    """Exact, order-free, rename/order-free and small-edit-distance lookups against training sources."""

    def __init__(self, sources, k=3):
        self.k = k
        self.sources = list(sources)
        self.exact = set(self.sources)
        self.terms = {term_key(s) for s in self.sources}
        self.canon = {canonical_term_key(s) for s in self.sources}
        alphabet = sorted(set("".join(self.sources)))
        self.col = {c: i for i, c in enumerate(alphabet)}
        self.hist = np.stack([self._hist(s) for s in self.sources])
        self.lengths = np.array([len(s) for s in self.sources])

    def _hist(self, s):
        h = np.zeros(len(self.col) + 1, dtype=np.int16)
        for c in s:
            h[self.col.get(c, len(self.col))] += 1
        return h

    def min_edit(self, s):
        """Smallest Levenshtein distance (capped at k+1) to any training source other than s itself."""
        l1 = np.abs(self.hist - self._hist(s)).sum(1)
        cand = np.flatnonzero((l1 <= 2 * self.k) & (np.abs(self.lengths - len(s)) <= self.k))
        best = self.k + 1
        for j in cand:
            if self.sources[j] == s:
                continue
            best = min(best, levenshtein_within(s, self.sources[j], best - 1 if best <= self.k else self.k))
            if best <= 1:
                break
        return best

    def classify(self, *strings):
        if any(s in self.exact for s in strings):
            return "exact"
        if any(term_key(s) in self.terms for s in strings):
            return "near: reordered terms"
        if any(canonical_term_key(s) in self.canon for s in strings):
            return "near: renamed/reordered"
        if any(self.min_edit(s) <= self.k for s in strings):
            return f"near: edit <= {self.k}"
        return "unseen"
