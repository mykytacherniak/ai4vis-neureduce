"""Round 2 follow-up: does the shared a-site direction found by patching carry the encoder's name evidence?

u = mean unit donor-minus-recipient change at a sites (final encoder layer), estimated ONLY on Codex's 64
exploration cases. Tested on the independent unseen cohort of decoder_prior.py (no donor requirement):
  (1) association: projection of renamed a-site states on u vs measured encoder evidence and outcome;
  (2) intervention: add u (fixed per-site norm) at a sites of failures, fixed teacher-forced prefix, vs random dirs;
  (3) description: projection of letter sites in training inputs, grouped by letter and variable set.
Run:  python name_direction.py
"""
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from cohort import variables
from instrumentation import HERE, ROOT, setup, nr, torch
from round2_common import OUT, FIG, GREEN, ORANGE, INK, GREY, PURPLE, boot, fmt

LOG = open(OUT / "name_direction.txt", "w", encoding="utf8")


def say(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.write(text + "\n")
    LOG.flush()


model, sv, tv, pairs, train_idx, test_idx = setup()
A, X = tv.stoi["a"], tv.stoi["x"]


@torch.inference_mode()
def memory(text):
    ids = torch.tensor([sv.encode(text)])
    mask = model.make_src_mask(ids)
    return model.encoder(ids, mask)[0], mask


def sites(text, ch):
    return torch.tensor([i + 1 for i, c in enumerate(text) if c == ch])


codex = pd.read_csv(HERE / "tables/name_patching.csv", keep_default_na=False).drop_duplicates("row")
dirs, norms = [], []
for r in codex.itertuples():
    rec, _ = memory(r.recipient)
    don, _ = memory(r.donor)
    a = sites(r.recipient, "a")
    delta = don[a] - rec[a]
    dirs.append(torch.nn.functional.normalize(delta.mean(0), dim=0))
    norms.extend(torch.linalg.vector_norm(delta, dim=-1).tolist())
u = torch.nn.functional.normalize(torch.stack(dirs).mean(0), dim=0)
alpha = float(np.median(norms))
torch.save(dict(u=u, alpha=alpha), OUT / "name_direction_u.pt")
say(f"[u] estimated from {len(codex)} exploration cases; median per-site donor change norm {alpha:.2f}")

# ------------------------------------------------------------------ (1) association on the unseen cohort
w = pd.read_csv(OUT / "decoder_prior_slot0.csv")
arch = pd.read_csv(ROOT / "phase1/ai-aided/probe_results_full.csv", keep_default_na=False)
arch = arch[arch.probe.eq("rename x,y -> a,b")].set_index("row")
proj_a, proj_x, proj_b = [], [], []
for r in w.itertuples():
    src, new = arch.loc[r.row, "src"], arch.loc[r.row, "new_src"]
    m_new, _ = memory(new)
    m_src, _ = memory(src)
    proj_a.append((m_new[sites(new, "a")] @ u).mean().item())
    proj_b.append((m_new[sites(new, "b")] @ u).mean().item() if "b" in new else np.nan)
    proj_x.append((m_src[sites(src, "x")] @ u).mean().item())
w["proj_a"], w["proj_b"], w["proj_x"] = proj_a, proj_b, proj_x
w.to_csv(OUT / "name_direction_projection.csv", index=False)
rho = spearmanr(w.proj_a, w.evid_ab)
f, s = w[w.outcome.eq("failure")], w[w.outcome.eq("success")]
auc = mannwhitneyu(s.proj_a, f.proj_a).statistic / (len(s) * len(f))
say(f"[association] n={len(w)} ({len(s)} successes). Spearman(projection of a sites on u, encoder evidence toward a) "
    f"= {rho.statistic:.2f}; AUC(success > failure) of projection = {auc:.3f}")
say(f"  mean projection: renamed a sites failure {f.proj_a.mean():.2f}, success {s.proj_a.mean():.2f}; "
    f"x sites in the original x,y input {w.proj_x.mean():.2f}; b sites {np.nanmean(w.proj_b):.2f}")

# ------------------------------------------------------------------ (2) intervention on failures without donors
rows = []
g = torch.Generator().manual_seed(7)
for r in f.itertuples():
    src, new, trg = (arch.loc[r.row, k] for k in ("src", "new_src", "new_trg"))
    slot = next(i for i, c in enumerate(trg) if c in "ab")
    if trg[slot] != "a":
        continue
    m, mask = memory(new)
    a = sites(new, "a")
    prefix = torch.tensor([tv.encode(trg[:slot])[:-1]])
    mems = [m]
    for scale in (0.5, 1.0, 1.5):
        x = m.clone()
        x[a] += scale * alpha * u
        mems.append(x)
    for _ in range(8):
        x = m.clone()
        x[a] += alpha * torch.nn.functional.normalize(torch.randn(len(a), 256, generator=g), dim=-1)
        mems.append(x)
    n = len(mems)
    with torch.inference_mode():
        logits = model.decoder(prefix.expand(n, -1), torch.stack(mems), model.make_trg_mask(prefix.expand(n, -1)),
                               mask.expand(n, -1, -1, -1))[0][:, -1]
    lo = (logits[:, A] - logits[:, X]).numpy()
    top = (logits.argmax(-1) == A).numpy()
    rows.append(dict(row=r.row, base=lo[0], u05=lo[1], u10=lo[2], u15=lo[3], rand=lo[4:].mean(),
                     top_u05=top[1], top_u10=top[2], top_u15=top[3], top_rand=top[4:].mean(), top_base=top[0]))
iv = pd.DataFrame(rows)
iv.to_csv(OUT / "name_direction_intervention.csv", index=False)
say(f"[intervention] {len(iv)} unseen failures whose first renamed letter is a (fixed correct prefix):")
for k in ("u05", "u10", "u15", "rand"):
    say(f"  {k:<5} change in log-odds a:x {fmt(boot(iv[k] - iv.base, seed=3), 2)}; next token a in "
        f"{iv['top_' + k].mean():.1%} (unpatched {iv.top_base.mean():.1%})")

# ------------------------------------------------------------------ (3) description on training inputs
groups = defaultdict(list)
rng = np.random.default_rng(5)
for i in rng.permutation(train_idx):
    s = pairs[i][0]
    names = "".join(sorted(variables(s)))
    for ch in set(names):
        key = (ch, "{" + ",".join(names) + "}")
        if len(groups[key]) < 150:
            groups[key].append(s)
desc = []
for (ch, names), exprs in groups.items():
    if len(exprs) < 30:
        continue
    vals = []
    for s in exprs:
        m, _ = memory(s)
        vals.append((m[sites(s, ch)] @ u).mean().item())
    desc.append(dict(letter=ch, variable_set=names, n=len(exprs), projection=np.mean(vals)))
desc = pd.DataFrame(desc).sort_values("projection")
desc.to_csv(OUT / "name_direction_training.csv", index=False)
say("[training contexts] mean projection on u of a letter's final-layer states, by letter and input variable set")
say(desc.round(2).to_string(index=False))
