"""White-box access to the NeuReduce Transformer (Phase II, AI-aided pair).

Phase I only looked at inputs and outputs.  This module opens the model and returns what happens in between.

    load()            the checkpoint, vocabularies and the train/test split (through src/neureduce.py from Phase I)

  used by trace_the_failure.ipynb - one decision of the model, followed through its layers:
    encode()          the encoder layer by layer; states can be replaced and attention between positions forbidden
    decide()          scores for the next output character after a given beginning; decoder layers can be blinded
    write()           greedy decoding from (possibly changed) encoder states
    at()              where given characters stand in the inputs

  used by the first, broad pass (first_pass/):
    run()             one forward pass that also returns every intermediate result
    summary()         7 vectors per input: how the model "sees" the whole input at each stage (see STAGES)
    decode()          greedy decoding, optionally with an intervention (hide characters / replace encoder states)
    attribution()     gradient-based saliency for one output character
    roles(), normalise(), signature(), same_function(), split_terms(), seen_in_training()   the *meaning* of an expression

The model is a character-level encoder-decoder: 3 encoder layers, 3 decoder layers, 8 attention heads per layer,
256 numbers per character position.  Every output character is produced by one pass through the decoder.
"""
import itertools
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in [HERE, *HERE.parents] if (p / "src" / "neureduce.py").exists())
sys.path.insert(0, str(ROOT / "src"))
import neureduce as nr  # noqa: E402  (loader, parser and verdict written in Phase I)

CACHE = HERE / "cache"  # large arrays, not committed
PAD, SOS, EOS = nr.PAD, nr.SOS, nr.EOS

# The seven places where summary() takes a snapshot.  "input" is the character + position embedding, "enc k" the
# output of encoder layer k (each averaged over the characters of the input), "dec k" the decoder state after
# decoder layer k *before the first output character is written* - what the model has gathered about the input
# at the moment it starts to answer.
STAGES = ["input", "enc 1", "enc 2", "enc 3", "dec 1", "dec 2", "dec 3"]
PLAN = STAGES.index("dec 2")  # the stage where inputs with the same answer sit closest together (notebook 01)


# --------------------------------------------------------------------------- loading

class Bundle:
    """Model + vocabularies + data.  `pairs` are (input, answer) strings, train_idx / test_idx the Phase I split."""

    def __init__(self, neureduce_dir=None, checkpoint="best-transformer.pt"):
        d = neureduce_dir or ROOT / "NeuReduce-original"
        self.model, self.sv, self.tv, self.pairs, self.train_idx, self.test_idx = nr.load(d, checkpoint, "cpu")
        for p in self.model.parameters():
            p.requires_grad_(False)

    def src_ids(self, exprs):
        return _pad([self.sv.encode(e) for e in exprs])

    def trg_in_ids(self, outputs):
        """Decoder input for a given output: <sos> + its characters.  Position t then predicts character t and the
        last position predicts <eos>.  Feeding the model's own prediction replays exactly what greedy decoding did."""
        return _pad([[SOS] + [self.tv.stoi.get(ch, nr.UNK) for ch in o] for o in outputs])


def load(neureduce_dir=None, checkpoint="best-transformer.pt"):
    return Bundle(neureduce_dir, checkpoint)


def _pad(seqs):
    width = max(map(len, seqs))
    return torch.tensor([s + [PAD] * (width - len(s)) for s in seqs])


# --------------------------------------------------------------------------- one decision, followed through the layers

def at(b, exprs, chars):
    """Where the given characters stand in the inputs: bool [n, S] (S = longest input incl. <sos>/<eos>)."""
    return torch.isin(b.src_ids(exprs), torch.tensor([b.sv.stoi[c] for c in chars]))


@torch.no_grad()
def encode(b, exprs, patch=None, block=None):
    """The encoder, written out layer by layer so that an experiment can interfere at any stage.

    Stage 0 is the input (character + position embedding), stage k the output of encoder layer k.
    patch    {stage: function(states [n, S, 256]) -> states}, e.g. to copy in the states of another run
    block    {layer: bool [n, S, S]}, True where the position in the row may not look at the position in the
             column during that layer's self-attention
    Returns (states after the last layer, attention mask, [states at stages 0..3]).
    """
    m = b.model
    src = b.src_ids(exprs)
    mask = m.make_src_mask(src)
    h = m.encoder.tok_embedding(src) * m.encoder.scale + m.encoder.pos_embedding(torch.arange(src.shape[1])[None])
    stages = []
    for k in range(4):
        if k:
            h = m.encoder.layers[k - 1](h, mask & ~block[k][:, None] if block and k in block else mask)
        if patch and k in patch:
            h = patch[k](h)
        stages.append(h)
    return h, mask, stages


@torch.no_grad()
def decide(b, enc, mask, beginning, hide=None, layers=False):
    """Scores for the next output character when the output so far is `beginning` (one string per input): [n, 32].
    The decoder is fed the given beginning instead of its own output, so every run faces the same decision.

    hide     {decoder layer 1-3: bool [n, S]}, input positions that layer may not read
    layers   also return what each decoder layer would write if it were the last one (the output layer applied
             to its state, [3, n, 32]) and how the last layer spreads its attention over the input ([n, S])
    """
    m = b.model
    trg = b.trg_in_ids(beginning)
    here, rows = torch.tensor([len(s) for s in beginning]), torch.arange(len(beginning))
    x = m.decoder.tok_embedding(trg) * m.decoder.scale + m.decoder.pos_embedding(torch.arange(trg.shape[1])[None])
    trg_mask, scores = m.make_trg_mask(trg), []
    for k, layer in enumerate(m.decoder.layers, 1):
        x, attention = layer(x, enc, trg_mask, mask & ~hide[k][:, None, None] if hide and k in hide else mask)
        scores.append(m.decoder.fc_out(x)[rows, here])
    return (torch.stack(scores), attention[rows, :, here].mean(1)) if layers else scores[-1]


@torch.no_grad()
def write(b, enc, mask, hide=None, max_len=50):
    """Greedy decoding from given encoder states: what the model writes after an intervention in encode().
    `hide` blinds decoder layers as in decide().

    Each step computes only the newest output position (the earlier ones cannot change any more) and reuses what
    the attention layers already worked out for the input and for the earlier positions.  The output is the same
    as that of the model's own decoder, in about a tenth of the time (compared in check_numbers.py).
    """
    dec = b.model.decoder
    n = len(enc)

    def heads(att, x):                                       # [n, t, 256] -> [n, 8 heads, t, 32]
        return x.view(n, -1, att.n_heads, att.head_dim).transpose(1, 2)

    def attend(att, x, keys, values, allowed=None):          # one position looks at the given keys / values
        energy = heads(att, att.fc_q(x)) @ keys.transpose(-1, -2) / att.scale
        if allowed is not None:
            energy = energy.masked_fill(~allowed, -1e10)
        return att.fc_o((torch.softmax(energy, dim=-1) @ values).transpose(1, 2).reshape(n, 1, att.hid_dim))

    source = [(heads(l.encoder_attention, l.encoder_attention.fc_k(enc)),
               heads(l.encoder_attention, l.encoder_attention.fc_v(enc))) for l in dec.layers]
    visible = [mask & ~hide[k][:, None, None] if hide and k in hide else mask for k in range(1, len(dec.layers) + 1)]
    earlier = [None] * len(dec.layers)                       # keys and values of the output positions so far
    token, done, out = torch.full((n,), SOS), torch.zeros(n, dtype=torch.bool), []
    for t in range(max_len):
        x = (dec.tok_embedding(token) * dec.scale + dec.pos_embedding(torch.full((n,), t)))[:, None]
        for k, layer in enumerate(dec.layers):
            own = layer.self_attention
            new = heads(own, own.fc_k(x)), heads(own, own.fc_v(x))
            earlier[k] = new if earlier[k] is None else tuple(torch.cat(pair, dim=2) for pair in zip(earlier[k], new))
            x = layer.self_attn_layer_norm(x + attend(own, x, *earlier[k]))
            x = layer.enc_attn_layer_norm(x + attend(layer.encoder_attention, x, *source[k], visible[k]))
            x = layer.ff_layer_norm(x + layer.positionwise_feedforward(x))
        token = torch.where(done, torch.full_like(token, PAD), dec.fc_out(x[:, 0]).argmax(-1))
        out.append(token)
        done |= token == EOS
        if done.all():
            break
    return [b.tv.decode(row[:row.index(EOS)] if EOS in row else row) for row in torch.stack(out, dim=1).tolist()]


# --------------------------------------------------------------------------- forward pass that keeps the internals

def run(b, exprs, outputs, want=("enc", "dec", "cross")):
    """Forward pass on `exprs` with the decoder fed `outputs`.  Returns numpy arrays, padded to the longest
    input (S characters incl. <sos>/<eos>) and output (T positions) of the call:

      src, trg     token ids                                     [n, S], [n, T]
      logits       scores for the next output character          [n, T, 32]
      enc          encoder states: input embedding + 3 layers    [n, 4, S, 256]
      dec          decoder states: input embedding + 3 layers    [n, 4, T, 256]
      cross        decoder-to-input attention (3 layers, 8 heads)[n, 3, 8, T, S]
      enc_attn     encoder self-attention                        [n, 3, 8, S, S]     (only if asked for in `want`)
      dec_self     decoder self-attention                        [n, 3, 8, T, T]     (only if asked for in `want`)
    """
    m = b.model
    src, trg = b.src_ids(exprs), b.trg_in_ids(outputs)
    cache = {k: [] for k in ("enc", "dec", "enc_attn", "dec_self", "cross")}
    keep = lambda key, pick=lambda o: o: (lambda _m, _i, o: cache[key].append(pick(o)))  # noqa: E731
    hooks = [m.encoder.dropout.register_forward_hook(keep("enc")),   # dropout is the last step of the embedding
             m.decoder.dropout.register_forward_hook(keep("dec"))]
    for layer in m.encoder.layers:
        hooks += [layer.register_forward_hook(keep("enc")),
                  layer.self_attention.register_forward_hook(keep("enc_attn", lambda o: o[1]))]
    for layer in m.decoder.layers:
        hooks += [layer.register_forward_hook(keep("dec", lambda o: o[0])),
                  layer.self_attention.register_forward_hook(keep("dec_self", lambda o: o[1])),
                  layer.encoder_attention.register_forward_hook(keep("cross", lambda o: o[1]))]
    try:
        with torch.no_grad():
            logits, _ = m(src, trg)
    finally:
        for h in hooks:
            h.remove()
    out = {"src": src.numpy(), "trg": trg.numpy(), "logits": logits.numpy()}
    for k in want:
        out[k] = torch.stack(cache[k], dim=1).numpy()
    return out


def summary(b, exprs, cache=None, batch_size=256):
    """One vector per input and stage: [n, 7, 256], stages as in STAGES.

    With `cache="name"` the result is stored in cache/name.npy and reused next time (delete the file to recompute).
    """
    path = CACHE / f"{cache}.npy" if cache else None
    if path and path.exists():
        return np.load(path).astype(np.float32)
    parts = []
    for i in range(0, len(exprs), batch_size):
        c = run(b, exprs[i:i + batch_size], [""] * len(exprs[i:i + batch_size]), want=("enc", "dec"))
        chars = (c["src"] > EOS)[:, None, :, None]                    # real characters, not <sos>/<eos>/<pad>
        enc = (c["enc"] * chars).sum(2) / chars.sum(2)                # mean over the input, 4 stages
        parts.append(np.concatenate([enc, c["dec"][:, 1:, 0]], axis=1))  # + decoder position 0 after layers 1-3
    out = np.concatenate(parts).astype(np.float32)
    if path:
        CACHE.mkdir(exist_ok=True)
        np.save(path, out.astype(np.float16))            # half precision keeps the files small ...
        out = out.astype(np.float16).astype(np.float32)   # ... and is returned too, so the first run equals later runs
    return out


def centred_distance(A, B, centre):
    """Cosine distance after subtracting the average state: 0 = same direction, 1 = unrelated.  Without centring
    all states look alike (they share a large common part) and every distance would be close to 0."""
    A, B = A - centre, B - centre
    return 1 - (A * B).sum(-1) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(B, axis=-1))


# --------------------------------------------------------------------------- decoding with interventions

@torch.no_grad()
def decode(b, exprs, hide=None, hide_layers=(2,), enc_patch=None, max_len=50, batch_size=256):
    """Greedy decoding (same outputs as nr.predict).  Two optional interventions on the model's internals:

    hide         characters (e.g. "a") whose input positions the decoder layers in `hide_layers` (0-2) are not
                 allowed to attend to.  Everything else stays as it is, the encoder still sees the full input.
    enc_patch    function(states [n, S, 256], src ids [n, S]) -> states, applied to the encoder output before
                 decoding, e.g. to copy in the states of another input at some positions.
    """
    m, out = b.model, []
    for i in range(0, len(exprs), batch_size):
        src = b.src_ids(exprs[i:i + batch_size])
        mask = m.make_src_mask(src)
        enc = m.encoder(src, mask)
        if enc_patch is not None:
            enc = enc_patch(enc, src, slice(i, i + batch_size))
        hooks = []
        if hide:
            hidden = torch.zeros_like(src, dtype=torch.bool)
            for ch in hide:
                hidden |= src == b.sv.stoi[ch]
            limited = mask & ~hidden[:, None, None, :]
            for layer in hide_layers:
                hooks.append(m.decoder.layers[layer].encoder_attention.register_forward_pre_hook(
                    lambda _m, args: (args[0], args[1], args[2], limited)))
        trg = torch.full((len(src), 1), SOS)
        done = torch.zeros(len(src), dtype=torch.bool)
        try:
            for _ in range(max_len):
                logits, _ = m.decoder(trg, enc, m.make_trg_mask(trg), mask)
                nxt = torch.where(done, torch.full_like(done, PAD, dtype=torch.long), logits[:, -1].argmax(-1))
                trg = torch.cat([trg, nxt[:, None]], dim=1)
                done |= nxt == EOS
                if done.all():
                    break
        finally:
            for h in hooks:
                h.remove()
        for row in trg[:, 1:].tolist():
            out.append(b.tv.decode(row[:row.index(EOS)] if EOS in row else row))
    return out


# --------------------------------------------------------------------------- saliency

def attribution(b, expr, output, step, versus=None, ig_steps=0):
    """How much did each input character contribute to the character written at `step` of `output`?

    ig_steps=0   gradient x input: the slope of the score at the actual input, times the input embedding.
    ig_steps=k   integrated gradients: the slope averaged along k steps from "no character" (position embedding
                 only) to the actual input.  Slower, but not blind when the model is very sure (flat slope).
    versus       optional character: explain "why this character rather than `versus`" (difference of scores).
    Returns one signed number per input character (without <sos>/<eos>).
    """
    m = b.model
    src, trg = b.src_ids([expr]), b.trg_in_ids([output])
    token = b.tv.stoi[output[step]] if step < len(output) else EOS
    pos = torch.arange(src.shape[1])[None]
    mask = m.make_src_mask(src)
    emb = (m.encoder.tok_embedding(src) * m.encoder.scale + m.encoder.pos_embedding(pos)).detach()
    base = m.encoder.pos_embedding(pos).detach() if ig_steps else torch.zeros_like(emb)
    alphas = torch.linspace(0, 1, ig_steps + 1)[1:, None, None] if ig_steps else torch.ones(1, 1, 1)
    x = (base + alphas * (emb - base)).requires_grad_(True)
    h = x
    for layer in m.encoder.layers:
        h = layer(h, mask)
    logits, _ = m.decoder(trg.expand(len(x), -1), h, m.make_trg_mask(trg), mask)
    score = logits[:, step, token]
    if versus is not None:
        score = score - logits[:, step, b.tv.stoi[versus]]
    grad, = torch.autograd.grad(score.sum(), x)
    return (grad.mean(0) * (emb - base)[0]).sum(-1)[1:-1].numpy()


# --------------------------------------------------------------------------- the meaning of an expression

def letters(expr):
    return sorted(set(re.findall(r"[a-z]", expr)))


def roles(expr):
    """Variable letters in the order (first variable, second variable).

    The dataset writes every two-variable expression over (x, y): x is the left operand, y the right one.  A rare
    letter (a b c d e t) replaces one of the two and keeps its place: 'c|y' -> ['c', 'y'], 'x&a' -> ['x', 'a'].
    """
    names = letters(expr)
    if len(names) != 2 or names == ["x", "y"]:
        return names
    known = [n for n in names if n in "xy"]
    other = [n for n in names if n not in "xy"]
    if len(known) != 1:  # e.g. a and b: nothing fixes the order -> alphabetical
        return names
    return other + known if known == ["y"] else known + other


def rename(expr, first, second):
    """Rewrite an x,y expression with other letters: rename('x&~y', 'a', 'b') -> 'a&~b'."""
    return expr.translate(str.maketrans({"x": first, "y": second}))


def normalise(expr, src):
    """Write `expr` (an answer or prediction for input `src`) with x for the first and y for the second variable,
    so that answers can be compared across variable names."""
    r = roles(src)
    return expr.translate(str.maketrans(dict(zip(r, "xy")))) if len(r) == 2 else expr


def seen_in_training(exprs, train_exprs):
    """True for every expression that also occurs in the training data - word for word or with other variable
    names (a quarter of the test inputs are verbatim copies, another eighth are renamed copies)."""
    known = {normalise(s, s) for s in train_exprs}
    return np.array([normalise(s, s) in known for s in exprs])


def signature(expr, names=None):
    """What a linear MBA expression computes: its value on the corners where every variable is all-0 or all-1
    bits.  Two linear expressions are equal for all inputs exactly when these values agree."""
    names = names or roles(expr)
    tree = nr.parse(expr)
    return tuple(nr.evaluate(tree, dict(zip(names, c))) for c in itertools.product((0, -1), repeat=len(names)))


def same_function(pred, trg, n_random=32):
    """Fast version of nr.verdict(): True if both expressions compute the same function.  Checks all corners
    (a proof for linear MBA) plus random 64-bit values (which settles the rare non-linear outputs in practice)."""
    if pred == trg:
        return True
    try:
        p, t = nr.parse(pred), nr.parse(trg)
    except Exception:
        return False
    names = letters(pred + trg)
    rng = random.Random(0)
    envs = [dict(zip(names, c)) for c in itertools.product((0, -1), repeat=len(names))]
    envs += [{v: rng.getrandbits(64) for v in names} for _ in range(n_random)]
    return all((nr.evaluate(p, e) - nr.evaluate(t, e)) & nr._MASK == 0 for e in envs)


def split_terms(expr):
    """Top-level terms with their character span: '-2*(x&y)+z' -> [(0, 8, '-2*(x&y)'), (8, 10, '+z')]."""
    spans, start, depth = [], 0, 0
    for i, ch in enumerate(expr):
        if ch in "+-" and depth == 0 and i > 0 and expr[i - 1] not in "+-*&|^~(":
            spans.append((start, i, expr[start:i]))
            start = i
        depth += (ch == "(") - (ch == ")")
    return spans + [(start, len(expr), expr[start:])]
