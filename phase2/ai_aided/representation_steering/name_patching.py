"""Fixed-prefix final-encoder memory substitutions for a specific x-in-place-of-a error."""
import numpy as np
import pandas as pd

from cohort import PASS, FAIL
from instrumentation import HERE, nr, torch


def patch_cohort(errors, excluded, model, sv, tv, pairs, train_idx, test_idx, n=64):
    rng = np.random.default_rng(2048)
    pool = errors[~errors.row.isin(excluded)].drop_duplicates("src").sample(frac=1,random_state=rng)
    test_ids = set(test_idx)
    training = {pairs[i][0] for i in train_idx}
    previous = {pairs[i][0] for i in excluded}
    selected = []
    screened = 0
    for r in pool.itertuples():
        prefix = r.new_trg[:r.step]
        if (r.new_pred[r.step],r.new_trg[r.step])!=("x","a") or any(ch.isalpha() for ch in prefix):
            continue
        assert r.row in test_ids and pairs[r.row]==(r.src,r.trg)
        assert r.new_src==r.src.translate(str.maketrans("xy","ab"))
        assert r.new_trg==r.trg.translate(str.maketrans("xy","ab"))
        donor = r.src.replace("x","a")
        if r.src in training or donor in training or r.src in previous:
            continue
        donor_target = r.trg.replace("x","a")
        assert donor!=r.new_src and r.trg[r.step]=="x"
        screened += 1
        donor_pred, = nr.predict(model,[donor],sv,tv)
        if donor_pred["pred"]!=donor_target or donor_target[:r.step+1]!=prefix+"a":
            continue
        assert nr.verdict(donor,donor_target) in PASS
        assert nr.verdict(r.src,r.trg) in PASS and nr.verdict(r.new_src,r.new_trg) in PASS
        original,recipient = nr.predict(model,[r.src,r.new_src],sv,tv)
        assert original["pred"]==r.trg and recipient["pred"]==r.new_pred
        assert nr.verdict(r.new_pred,r.new_trg) in FAIL and r.new_pred[:r.step]==prefix
        selected.append(dict(row=r.row,src=r.src,recipient=r.new_src,donor=donor,
                             expected=r.new_trg,prediction=r.new_pred,prefix=prefix))
        if len(selected)==n:
            break
    if not selected:
        raise ValueError("No eligible positive donors")
    return pd.DataFrame(selected),screened


@torch.inference_mode()
def patch_names(cases, model, sv, tv):
    rng = np.random.default_rng(2049)
    records = []
    for r in cases.itertuples():
        texts = [r.recipient,r.donor,r.src]
        ids = torch.tensor([sv.encode(s) for s in texts],device=model.device)
        assert not (ids==nr.UNK).any()
        masks = model.make_src_mask(ids)
        recipient,donor,original = model.encoder(ids,masks).unbind(0)
        prefix = torch.tensor([tv.encode(r.prefix)[:-1]],device=model.device)
        letters = np.array(["",*r.recipient,""])
        at_a = np.flatnonzero(letters=="a")
        other = [i for i,ch in enumerate(letters) if ch and not ch.isalpha()]
        conditions, memories, norms = [], [], []

        def replace(label, bank, positions, fraction=1.0):
            memory = recipient.clone()
            if fraction==1.0:
                memory[positions] = bank[positions]
            else:
                memory[positions] += fraction*(bank[positions]-recipient[positions])
            conditions.append(label)
            memories.append(memory)
            norms.append(torch.linalg.vector_norm(memory-recipient).item())

        all_pos = list(range(len(letters)))
        replace("Unpatched",recipient,[])
        replace("Identity at a",recipient,at_a)
        replace("Original x states at a",original,at_a)
        replace("Donor at a",donor,at_a)
        name_norm = norms[-1]
        for _ in range(12):
            positions = rng.choice(other,len(at_a),replace=False)
            replace("Donor at other characters",donor,positions)
            other_norm = norms[-1]
            dose = min(name_norm,other_norm)
            replace("Equal norm at a",donor,at_a,dose/name_norm if name_norm else 0.)
            replace("Equal norm at nonletters",donor,positions,dose/other_norm if other_norm else 0.)
            np.testing.assert_allclose(norms[-2:],dose,atol=2e-5,rtol=1e-5)
        replace("Donor outside a",donor,np.flatnonzero(letters!="a"))
        replace("Full donor",donor,all_pos)
        inputs = prefix.expand(len(memories),-1)
        logits = model.decoder(inputs,torch.stack(memories),model.make_trg_mask(inputs),
                               masks[:1].expand(len(memories),-1,-1,-1))[0][:,-1]
        prob = logits.softmax(-1)
        a,x = tv.stoi["a"],tv.stoi["x"]
        assert logits[0].argmax()==x and logits[-1].argmax()==a
        assert torch.equal(logits[0],logits[1])
        direct = model.decoder(prefix,donor[None],model.make_trg_mask(prefix),masks[1:2])[0][0,-1]
        torch.testing.assert_close(logits[-1],direct,atol=3e-5,rtol=1e-5)
        for i,label in enumerate(conditions):
            records.append(dict(row=r.row,condition=label,p_a=prob[i,a].item(),p_x=prob[i,x].item(),
                                log_odds=(logits[i,a]-logits[i,x]).item(),
                                emits_a=int(logits[i].argmax()==a),update_norm=norms[i]))
    # Random controls are technical repeats. Reduce them before any source-level CI.
    result = pd.DataFrame(records).groupby(["row","condition"],sort=False).mean().reset_index()
    folder = HERE/"tables"
    folder.mkdir(exist_ok=True)
    cases.merge(result,on="row").to_csv(folder/"name_patching.csv",index=False)
    return result
