"""Within-source comparison of new, equally severe permutations of signed terms."""
import ast
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd

from cohort import PASS, FAIL
from instrumentation import HERE, ROOT, SEED, nr, representations


def signed_terms(expr):
    """Phase I top-level additive boundaries. Normalize an implicit leading plus."""
    start = depth = 0
    terms = []
    for i, char in enumerate(expr):
        if char in "+-" and not depth and i and expr[i-1] not in "+-*&|^~(":
            terms.append(expr[start:i])
            start = i
        depth += (char == "(") - (char == ")")
    terms.append(expr[start:])
    return [term if term[0] in "+-" else "+" + term for term in terms]


def edit_distance(a, b):
    previous = list(range(len(b)+1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(previous[j]+1, current[-1]+1, previous[j-1]+(left != right)))
        previous = current
    return previous[-1]


def tree_height(node):
    if isinstance(node,ast.BinOp):
        return 1+max(tree_height(node.left),tree_height(node.right))
    if isinstance(node,ast.UnaryOp):
        return 1+tree_height(node.operand)
    return 0


def candidates(terms):
    """Two-term exchanges at all gaps and both rotations of consecutive 3- or 4-term blocks."""
    base = list(range(len(terms)))
    orders = []
    for i,j in combinations(base, 2):
        order = base.copy()
        order[i],order[j] = order[j],order[i]
        orders.append(order)
    for width in (3,4):
        for i in range(len(terms)-width+1):
            block = base[i:i+width]
            for rotated in (block[1:]+block[:1], block[-1:]+block[:-1]):
                orders.append(base[:i]+rotated+base[i+width:])
    for order in orders:
        moved = sum(i != j for i,j in enumerate(order))
        travel = sum(abs(i-j) for i,j in enumerate(order))
        inversions = sum(left > right for left,right in combinations(order,2))
        yield "".join(terms[i] for i in order).removeprefix("+"), moved, inversions, travel


def interval(values, seed=SEED+30):
    values = np.asarray(values,dtype=float)
    draws = np.random.default_rng(seed).choice(values,(4000,len(values))).mean(axis=1)
    return np.array([values.mean(), *np.quantile(draws,[.025,.975])])


def validate_order(model, sv, tv, pairs, train_idx, test_idx, excluded, n=600):
    train_src = {pairs[i][0] for i in train_idx}
    old = pd.read_csv(ROOT/"phase1/ai-aided/probe_results_full.csv",keep_default_na=False)
    archived = old.query("probe == 'reorder terms'").set_index("row").new_src.to_dict()
    test = pd.read_csv(ROOT/"data/predictions_test.csv",keep_default_na=False)
    assert set(test.row)==set(test_idx) and not set(train_idx).intersection(test_idx)
    prior_src = {pairs[i][0] for i in excluded}
    pool = test[test.correct & ~test.row.isin(excluded) & ~test.src.isin(train_src)]
    pool = pool.drop_duplicates("src").sample(frac=1,random_state=SEED+10)
    originals, rows = [], []
    for r in pool.itertuples():
        terms = signed_terms(r.src)
        if r.src in prior_src or not 3 <= len(terms) <= 7 or len(set(terms)) != len(terms):
            continue
        assert "".join(terms).removeprefix("+") == r.src and pairs[r.row] == (r.src,r.trg)
        if nr.verdict(r.src,r.trg) not in PASS:
            continue
        groups = defaultdict(list)
        for expr,moved,inv,travel in candidates(terms):
            if len(expr)!=len(r.src) or expr in train_src or expr==archived.get(r.row):
                continue
            key = (moved,inv,travel,edit_distance(expr,r.src))
            groups[key].append(expr)
        for key, group in groups.items():
            if len(group)<2:
                continue
            valid = [expr for expr in group if nr.verdict(expr,r.src) in PASS]
            if len(valid)<2:
                continue
            for expr in valid:
                rows.append(dict(row=r.row,src=r.src,trg=r.trg,rewrite=expr,terms=len(terms),
                                 moved=key[0],inversions=key[1],travel=key[2],edits=key[3]))
        originals.append((r.row,r.src,r.pred))
        if len(originals)==n:
            break
    current = nr.predict(model,[s for _,s,_ in originals],sv,tv,batch_size=48)
    assert all(p["pred"]==archived_pred for p,(_,_,archived_pred) in zip(current,originals))
    df = pd.DataFrame(rows)
    df["tree_height"] = [tree_height(nr.parse(expr)) for expr in df.rewrite]
    assert not df.duplicated(["row","rewrite"]).any()
    predictions = nr.predict(model,df.rewrite.tolist(),sv,tv,batch_size=48)
    df["prediction"] = [p["pred"] for p in predictions]
    df["verdict"] = [nr.verdict(p,t) for p,t in zip(df.prediction,df.trg)]
    unique = df[["row","src"]].drop_duplicates().set_index("row")
    enc = representations(model,sv,unique.src.tolist())
    variants = representations(model,sv,df.rewrite.tolist())
    sims = (enc[unique.index.get_indexer(df.row)]*variants).sum(-1).clip(-1,1)
    for i in range(sims.shape[1]):
        df[f"cos_{i}"] = sims[:,i]
    df["outcome"] = np.select([df.verdict.isin(PASS),df.verdict.isin(FAIL)],
                              ["retained","failed"],default="unresolved")
    folder = HERE/"tables"
    folder.mkdir(exist_ok=True)
    df.to_csv(folder/"term_order_rewrites.csv",index=False)
    return df,len(originals)


def order_contrasts(df, match_height=False):
    keys = ["row","moved","inversions","travel","edits"]
    if match_height:
        keys.append("tree_height")
    layers = [f"cos_{i}" for i in range(5)]
    grouped = df[df.outcome!="unresolved"].groupby(keys+["outcome"])[layers].mean().unstack()
    kept = grouped.dropna()
    retained = kept.xs("retained",axis=1,level="outcome")
    failed = kept.xs("failed",axis=1,level="outcome")
    # Equal weight per stratum within a source, then equal weight per source.
    return retained,failed,(retained-failed)
