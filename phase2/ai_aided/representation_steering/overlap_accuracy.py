"""Split audit (round 2): held-out accuracy by training overlap of the source expression.

Uses the archived checkpoint predictions in data/predictions_test.csv (no inference needed).
Run:  python overlap_accuracy.py
"""
import numpy as np
import pandas as pd

from instrumentation import ROOT, nr
from round2_common import OUT, NearDuplicateIndex, boot, term_key, canonical_term_key

pairs = nr.read_pairs(ROOT / "NeuReduce-original/PyTorch/dataset.csv")
train_idx, test_idx = nr.notebook_split(len(pairs))
train_src = [pairs[i][0] for i in train_idx]
index = NearDuplicateIndex(train_src, k=3)
test = pd.read_csv(ROOT / "data/predictions_test.csv", keep_default_na=False)
assert set(test.row) == set(test_idx)
rows = []
for r in test.itertuples():
    s = r.src
    exact = s in index.exact
    rows.append(dict(row=r.row, correct=r.correct, exact=exact, terms=term_key(s) in index.terms,
                     canon=canonical_term_key(s) in index.canon, edit=0 if exact else index.min_edit(s),
                     length=len(s)))
d = pd.DataFrame(rows)
d["class"] = np.select([d.exact, d.terms, d.canon, d.edit <= 1, d.edit <= 2, d.edit <= 3],
                       ["exact", "reordered terms", "renamed/reordered", "edit 1", "edit 2", "edit 3"], "unseen")
d.to_csv(OUT / "overlap_test_accuracy.csv", index=False)
lines = [f"Held-out rows {len(d)}; overall accuracy {d.correct.mean():.3f}"]
for cls in ["exact", "reordered terms", "renamed/reordered", "edit 1", "edit 2", "edit 3", "unseen"]:
    g = d[d["class"].eq(cls)]
    ci = boot(g.correct.astype(float), seed=1)
    lines.append(f"  {cls:<18} n={len(g):>5} ({len(g) / len(d):.1%})  accuracy {ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}]"
                 f"  mean length {g.length.mean():.1f}")
# Length-matched comparison: unseen vs any-overlap within length deciles.
d["any_overlap"] = ~d["class"].eq("unseen")
d["len_bin"] = pd.qcut(d.length, 10, duplicates="drop")
by = d.groupby(["len_bin", "any_overlap"], observed=True).correct.mean().unstack()
counts = d.groupby(["len_bin", "any_overlap"], observed=True).size().unstack()
w = counts[False] / counts[False].sum()
lines.append(f"Length-decile-standardized accuracy (weights = unseen length distribution): overlap "
             f"{(by[True] * w).sum():.3f} vs unseen {(by[False] * w).sum():.3f}")
lines.append(by.round(3).assign(n_unseen=counts[False], n_overlap=counts[True]).to_string())
text = "\n".join(lines)
print(text)
(OUT / "overlap_test_accuracy.txt").write_text(text, encoding="utf8")
