"""Model-side experiments behind analysis.ipynb (CPU, original checkpoint).

    python recompute.py representations
    python recompute.py renaming
    python recompute.py ordering [path/to/cohort.csv]

Writes new measurements to outputs/, never overwrites the saved slide evidence.
The original 512-case ordering cohort is unavailable; without a CSV, the last
command reruns the displayed example only. See README.md.
"""
from pathlib import Path
import sys
import itertools
import random
import re
import json
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
import neureduce as nr


def letters(s):
    return sorted(set(re.findall(r"[a-z]", s)))


def normalize(expression, source):
    """Use the original x/y naming convention for two-variable targets."""
    names = letters(source)
    if len(names) != 2:
        return expression
    if "y" in names and "x" not in names:
        names = sorted(names, key=lambda c: c == "y")
    elif "x" in names:
        names = sorted(names, key=lambda c: c != "x")
    return expression.translate(str.maketrans(dict(zip(names, "xy"))))


def ids(sequences):
    return torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in sequences], batch_first=True, padding_value=nr.PAD)


@torch.inference_mode()
def encode(model, source, block=None):
    """Initial embeddings and final contextual states; optional encoder attention mask."""
    enc = model.encoder
    mask = model.make_src_mask(source)
    initial = enc.tok_embedding(source) * enc.scale + enc.pos_embedding(torch.arange(source.shape[1])[None])
    h = initial
    for layer in enc.layers:
        h = layer(h, mask if block is None else mask & ~block[:, None])
    return initial, h, mask


@torch.inference_mode()
def next_scores(model, memory, mask, prefix, vocab):
    target = ids([[nr.SOS] + [vocab.stoi[c] for c in s] for s in prefix])
    scores, _ = model.decoder(target, memory, model.make_trg_mask(target), mask)
    return scores[torch.arange(len(prefix)), [len(s) for s in prefix]]


@torch.inference_mode()
def generate(model, memory, mask, vocab, max_len=50):
    """Greedy free-running decoder; no reference output is supplied."""
    tokens = torch.full((len(memory), 1), nr.SOS, dtype=torch.long)
    done = torch.zeros(len(memory), dtype=torch.bool)
    for _ in range(max_len):
        logits, _ = model.decoder(tokens, memory, model.make_trg_mask(tokens), mask)
        nxt = logits[:, -1].argmax(-1)
        nxt = torch.where(done, nr.PAD, nxt)
        tokens = torch.cat((tokens, nxt[:, None]), dim=1)
        done |= nxt == nr.EOS
        if done.all():
            break
    return [vocab.decode(row[:row.index(nr.EOS)] if nr.EOS in row else row)
            for row in tokens[:, 1:].tolist()]


def same_function(pred, target):
    """Original rename checker: Boolean corners + seeded 64-bit evaluations."""
    if pred == target:
        return True
    try:
        p, t = nr.parse(pred), nr.parse(target)
    except (ValueError, SyntaxError):
        return False
    names = letters(pred + target)
    rng = random.Random(0)
    envs = [dict(zip(names, c)) for c in itertools.product((0, -1), repeat=len(names))]
    envs += [{v: rng.getrandbits(64) for v in names} for _ in range(32)]
    return all((nr.evaluate(p, e)-nr.evaluate(t, e)) & nr._MASK == 0 for e in envs)


@torch.inference_mode()
def representations(model, sv, train, test):
    from sklearn.neighbors import NearestNeighbors
    import umap

    snapshots = []
    for frame in (train, test):
        batches = []
        for start in range(0, len(frame), 128):
            source = ids([sv.encode(s) for s in frame.src.iloc[start:start+128]])
            initial, memory, mask = encode(model, source)
            chars = (source > nr.EOS)[..., None]
            target = torch.full((len(source), 1), nr.SOS, dtype=torch.long)
            dec = model.decoder
            h = dec.tok_embedding(target) * dec.scale + dec.pos_embedding(torch.zeros_like(target))
            for layer in dec.layers[:2]:
                h, _ = layer(h, memory, model.make_trg_mask(target), mask)
            batches.append(torch.stack([(initial*chars).sum(1)/chars.sum(1),
                                        (memory*chars).sum(1)/chars.sum(1), h[:,0]], dim=1).numpy())
        # Original analysis cached hidden states in float16.
        snapshots.append(np.concatenate(batches).astype(np.float16).astype(np.float32))
    a, b = snapshots
    centre = a.mean(0)
    tr = train.src_n_vars.to_numpy() == 2
    te = test.src_n_vars.to_numpy() == 2
    known = {normalize(s,s) for s in train.src}
    unseen = np.array([normalize(s,s) not in known for s in test.src]) & te
    train_answers = np.array([normalize(t,s) for t,s in zip(train.trg,train.src)])
    test_answers = np.array([normalize(t,s) for t,s in zip(test.trg,test.src)])
    maps, rates = [], []
    for j in range(3):
        nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(a[tr,j]-centre[j])
        neighbour = nn.kneighbors(b[unseen,j]-centre[j], return_distance=False).ravel()
        rates.append(float((train_answers[tr][neighbour] == test_answers[unseen]).mean()))
        xy = umap.UMAP(n_neighbors=30,min_dist=.15,metric="cosine",random_state=0,n_jobs=1).fit_transform(b[:,j]-centre[j])
        mid, span = (xy.max(0)+xy.min(0))/2, xy.max(0)-xy.min(0)
        maps.append(np.round((xy-mid)/max(span[0],span[1]/.8)*1000+[500,400]).astype(int))
    np.savez(OUT/"representations.npz", row=test.row.to_numpy(), xy=np.stack(maps,axis=1), nearest=rates)
    print("Same-answer nearest-neighbour rates:", rates, "n =", int(unseen.sum()))


@torch.inference_mode()
def renaming(model, sv, tv, train, test):
    known = {normalize(s,s) for s in train.src}
    cohort = test[test.correct & test.src.map(lambda s: letters(s)==["x","y"]) &
                  ~test.src.map(lambda s: normalize(s,s) in known) &
                  test.trg.map(lambda t: bool(re.search("[a-z]",t)) and re.search("[a-z]",t).group()=="x")].reset_index(drop=True)
    sample = set(cohort.sample(1000,random_state=0).index)
    counts = np.zeros((4,4),int)
    rows = []
    for start in range(0,len(cohort),128):
        batch = cohort.iloc[start:start+128]
        ay = [s.translate(str.maketrans({"x":"a"})) for s in batch.src]
        ab = [s.translate(str.maketrans({"x":"a","y":"b"})) for s in batch.src]
        prefix = [t[:t.index("x")] for t in batch.trg]
        src_ay, src_ab = ids([sv.encode(s) for s in ay]), ids([sv.encode(s) for s in ab])
        _, good, mask = encode(model,src_ay)
        _, bad, _ = encode(model,src_ab)
        at_a, at_y = src_ay==sv.stoi["a"], src_ay==sv.stoi["y"]
        repaired = torch.where(at_a[...,None],good,bad)
        blocked = ((src_ay!=nr.PAD)&~at_y)[:,:,None] & at_y[:,None,:]
        _, hidden, _ = encode(model,src_ay,blocked)
        selected = [i for i in range(len(batch)) if start+i in sample]
        for j,(memory,partner) in enumerate(zip((good,bad,repaired,hidden),"ybby")):
            logits = next_scores(model,memory,mask,prefix,tv)
            winner = logits.argmax(-1)
            named = [tv.stoi[c] for c in ("a","x",partner)]
            count = [int((winner==c).sum()) for c in named]
            counts[j] += count+[len(batch)-sum(count)]
            outputs = generate(model,memory[selected],mask[selected],tv) if selected else []
            for i,pred in zip(selected,outputs):
                target = batch.iloc[i].trg.translate(str.maketrans({"x":"a","y":partner}))
                rows.append(dict(row=int(batch.iloc[i].row),condition=j,dx=float(logits[i,named[0]]-logits[i,named[1]]),
                                 dy=float(logits[i,named[0]]-logits[i,named[2]]),winner=tv.itos[int(winner[i])],
                                 output=pred,target=target,correct=same_function(pred,target)))
    pd.DataFrame(rows).to_csv(OUT/"renaming.csv",index=False)
    print("First-variable counts [a, x, partner, other]:\n",counts)
    print("Whole-answer rates:\n",pd.DataFrame(rows).groupby("condition").correct.mean())


def term_alignment(original, reordered):
    """Return original token indices in rewritten order for a signed-term permutation.

    Match complete term bodies, not just letters. A displaced leading '+' is
    matched to the remaining plus sign. Reject non-permutations.
    """
    def terms(s):
        starts=[0];depth=0
        for i,c in enumerate(s):
            if i and depth==0 and c in "+-" and s[i-1] not in "+-*&|^~(":
                starts.append(i)
            depth += (c=="(")-(c==")")
        for a,b in zip(starts,starts[1:]+[len(s)]):
            sign=s[a] if s[a] in "+-" else "+"
            body=a+int(s[a] in "+-")
            yield (sign,s[body:b]),a,body,b
    pool=defaultdict(deque)
    for key,a,body,b in terms(original):
        pool[key].append((a,body,b))
    mapping=np.full(len(reordered)+2,-1,int)
    mapping[0],mapping[-1]=0,len(original)+1
    for key,a,body,b in terms(reordered):
        if not pool[key]:
            raise ValueError("Not a signed-term permutation")
        oa,ob,oe=pool[key].popleft()
        mapping[body+1:b+1]=np.arange(ob+1,oe+1)
        if a!=body and oa!=ob:
            mapping[a+1]=oa+1
    missing=set(range(len(original)+2))-set(mapping)
    gaps=np.flatnonzero(mapping<0)
    if len(gaps)!=len(missing):
        raise ValueError("Different token count")
    for i,j in zip(gaps,sorted(missing)):
        mapping[i]=j
    assert sorted(mapping)==list(range(len(original)+2))
    assert all(original[j-1]==reordered[i-1] for i,j in enumerate(mapping[1:-1],1))
    return mapping


@torch.inference_mode()
def ordering(model, sv, tv, cases):
    rows=[]
    for record in cases:
        original, reordered, target = (record[k] for k in ("original","reordered","target"))
        prefix=record["reference_prefix"]
        token=record["reference_token"]
        src=ids([sv.encode(original)]); rew=ids([sv.encode(reordered)])
        _, good, mask=encode(model,src)
        _, bad, _=encode(model,rew)
        donor=good[:,term_alignment(original,reordered)]
        for condition, memory, replacement in [("full_donor",donor,None),("unpatched",bad,None),
                                               ("all_decoder_keys",bad,1),("all_decoder_values",bad,2)]:
            # Cross-attention projects key/value inputs with fc_k/fc_v; swapping
            # the corresponding argument is exactly a projected K/V substitution.
            hooks=[]
            if replacement is not None:
                def replace(_module,args):
                    args=list(args);args[replacement]=donor;return tuple(args)
                hooks=[layer.encoder_attention.register_forward_pre_hook(replace) for layer in model.decoder.layers]
            try:
                logits=next_scores(model,memory,mask,[prefix],tv)[0]
                k=nr.EOS if token=="<eos>" else tv.stoi[token]
                alternatives=logits.clone();alternatives[k]=-torch.inf
                pred=generate(model,memory,mask,tv)[0]
                rows.append(dict(original=original,reordered=reordered,target=target,condition=condition,
                                 reference_prefix=prefix,reference_token=token,margin=float(logits[k]-alternatives.max()),
                                 output=pred,correct=same_function(pred,target)))
            finally:
                for hook in hooks:
                    hook.remove()
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"ordering.csv",index=False)
    print(result[["condition","margin","output","correct"]].to_string(index=False))


if __name__ == "__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else ""
    if mode not in ("representations","renaming","ordering"):
        raise SystemExit(__doc__)
    OUT=HERE/"outputs";OUT.mkdir(exist_ok=True)
    model,sv,tv,*_=nr.load(ROOT/"NeuReduce-original",device="cpu")
    if mode=="ordering":
        data=json.loads((HERE/"evidence.js").read_text(encoding="utf-8").removeprefix("const DATA = ").removesuffix(";\n"))
        cases=pd.read_csv(sys.argv[2],keep_default_na=False).to_dict("records") if len(sys.argv)>2 else [data["ordering"]["example"]]
        ordering(model,sv,tv,cases)
    else:
        train=pd.read_csv(ROOT/"data/predictions_train.csv")
        test=pd.read_csv(ROOT/"data/predictions_test.csv")
        if mode=="representations":
            representations(model,sv,train,test)
        else:
            renaming(model,sv,tv,train,test)
