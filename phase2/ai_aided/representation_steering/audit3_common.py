"""Round 3 (independent audit, 2026-12-06): helpers written from scratch against src/neureduce.py.

Deliberately does NOT use Codex's instrumentation.py or the round-2 helper functions for anything that is
being audited (encoder states, pooling, patching, decoding, bootstrap). Outputs: tables/round3, figures/round3.
"""
from pathlib import Path
import re
import sys

import numpy as np

try:
    import torch
except ModuleNotFoundError:            # project venv has no torch; its base interpreter does
    import sysconfig
    sys.path.append(sysconfig.get_path("purelib", vars={"base": sys.base_prefix, "platbase": sys.base_prefix}))
    import torch

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent / "src/neureduce.py").is_file())
sys.path.insert(0, str(ROOT / "src"))
import neureduce as nr  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)
model, sv, tv, pairs, train_idx, test_idx = nr.load(ROOT / "NeuReduce-original", device="cpu")
OUT = HERE / "tables" / "round3"
FIG = HERE / "figures" / "round3"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
LETTER_IDS = torch.tensor([i for i, c in enumerate(sv.itos) if len(c) == 1 and c.isalpha()])
MASK64 = (1 << 64) - 1
_SAFE = re.compile(r"[a-z0-9&|^~+\-*()]+")


class Log:
    def __init__(self, name):
        self.f = open(OUT / name, "w", encoding="utf8")

    def __call__(self, *args):
        text = " ".join(str(a) for a in args)
        print(text, flush=True)
        self.f.write(text + "\n")
        self.f.flush()


def boot(values, n=10000, seed=0):
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))


def ci(t, d=3):
    return f"{t[0]:+.{d}f} [{t[1]:+.{d}f}, {t[2]:+.{d}f}]"


def sites(text, ch):
    """Token positions (after <sos>) of character ch."""
    return torch.tensor([i + 1 for i, c in enumerate(text) if c == ch], dtype=torch.long)


@torch.inference_mode()
def encode(text, mask_letters=False, stop=None):
    """Residual stream after embedding and after each encoder layer: list of [L, 256]; plus source mask."""
    ids = torch.tensor([sv.encode(text)])
    assert not (ids == nr.UNK).any(), text
    mask = (ids != nr.PAD)[:, None, None, :]
    if mask_letters:
        mask = mask & ~torch.isin(ids, LETTER_IDS)[:, None, None, :]
    enc = model.encoder
    pos = torch.arange(ids.shape[1])[None]
    x = enc.tok_embedding(ids) * enc.scale + enc.pos_embedding(pos)
    out = [x[0]]
    for layer in enc.layers:
        x = layer(x, mask)
        out.append(x[0])
    return out, mask


@torch.inference_mode()
def resume(x, stage, mask):
    """Run encoder layers stage.. on a (patched) residual stream [L, 256]."""
    x = x[None]
    for layer in model.encoder.layers[stage:]:
        x = layer(x, mask)
    return x[0]


@torch.inference_mode()
def next_logits(memories, mask, prefix):
    """Logits for the token after `prefix` (a target-side string) for a list of memories of equal length."""
    n = len(memories)
    trg = torch.tensor([[nr.SOS] + [tv.stoi[c] for c in prefix]]).expand(n, -1)
    out, _ = model.decoder(trg, torch.stack(memories), model.make_trg_mask(trg), mask.expand(n, -1, -1, -1))
    return out[:, -1]


@torch.inference_mode()
def greedy(memories, mask, max_len=50):
    n = len(memories)
    mem = torch.stack(memories)
    m = mask.expand(n, -1, -1, -1)
    trg = torch.full((n, 1), nr.SOS)
    done = torch.zeros(n, dtype=torch.bool)
    for _ in range(max_len):
        nxt = model.decoder(trg, mem, model.make_trg_mask(trg), m)[0][:, -1].argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, nr.PAD), nxt)
        trg = torch.cat([trg, nxt[:, None]], 1)
        done |= nxt == nr.EOS
        if done.all():
            break
    res = []
    for row in trg[:, 1:].tolist():
        row = row[:row.index(nr.EOS)] if nr.EOS in row else row
        res.append("".join(tv.itos[i] for i in row if i not in (nr.PAD, nr.SOS)))
    return res


def py_eval(expr, env):
    if not _SAFE.fullmatch(expr):
        raise SyntaxError(expr)
    return eval(expr, {"__builtins__": {}}, env) & MASK64


_ENV_RNG = np.random.default_rng(12345)
_ENVS = [{c: int(v) for c, v in zip("abcdefghijklmnopqrstuvwxyz", _ENV_RNG.integers(0, 2 ** 63, 26))}
         for _ in range(16)]
_ENVS += [{c: (0 if (k >> i) & 1 else MASK64) for i, c in enumerate("xyzabcdet")} for k in range(16)]


def same_function(a, b):
    """Independent equivalence test (Python's own evaluator on 16 random + 16 corner environments).
    Returns None if `a` cannot be parsed."""
    try:
        return all(py_eval(a, e) == py_eval(b, e) for e in _ENVS)
    except Exception:
        return None
