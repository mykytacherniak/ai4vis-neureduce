"""Read-only probes for the released NeuReduce model. All hooks are scoped."""
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import torch
except ModuleNotFoundError as exc:
    # This checkout's venv and its base interpreter share a Python ABI.
    # Prefer its own packages and use the already installed base Torch if needed.
    if exc.name != "torch" or sys.prefix == sys.base_prefix:
        raise
    import sysconfig
    sys.path.append(sysconfig.get_path("purelib", vars={"base": sys.base_prefix,
                                                        "platbase": sys.base_prefix}))
    import torch

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent / "src/neureduce.py").is_file())
sys.path.insert(0, str(ROOT / "src"))
import neureduce as nr

SEED = 2026
LAYERS = ["Token", "Token + position", "Encoder 1", "Encoder 2", "Encoder 3"]


def setup():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_deterministic_debug_mode("error")
    return nr.load(ROOT / "NeuReduce-original", device="cpu")


@dataclass
class Trace:
    source: list
    emitted: list
    prediction: dict
    cross: np.ndarray       # decoder layer, head, emission step, source
    encoder: np.ndarray     # encoder layer, head, query, key


@torch.inference_mode()
def trace(model, sv, tv, expr):
    """Capture the last query of each actual decoder call, including the EOS decision."""
    enc = []
    rows = [[] for _ in model.decoder.layers]
    ids = []

    def encoder_hook(module, args, out):
        enc.append(out[1][0].cpu().numpy().copy())

    def decoder_hook(layer_rows):
        def capture(module, args, out):
            layer_rows.append(out[1][0, :, -1].cpu().numpy().copy())
        return capture

    def emitted_hook(module, args, out):
        ids.append(out[0][0, -1].log_softmax(-1).argmax().item())

    with ExitStack() as stack:
        for layer in model.encoder.layers:
            stack.callback(layer.self_attention.register_forward_hook(encoder_hook).remove)
        for layer, layer_rows in zip(model.decoder.layers, rows):
            handle = layer.encoder_attention.register_forward_hook(decoder_hook(layer_rows))
            stack.callback(handle.remove)
        stack.callback(model.decoder.register_forward_hook(emitted_hook).remove)
        prediction, = nr.predict(model, [expr], sv, tv)

    assert tv.decode(ids) == prediction["pred"]
    assert (ids[-1] == nr.EOS) == prediction["finished"]
    cross = np.stack([np.stack(steps, axis=1) for steps in rows])
    encoder = np.stack(enc)
    for weights in (encoder, cross):
        np.testing.assert_allclose(weights.sum(axis=-1), 1, atol=2e-6)
    return Trace([sv.itos[i] for i in sv.encode(expr)], [tv.itos[i] for i in ids],
                 prediction, cross, encoder)


@contextmanager
def ablate(model, layer, head):
    """Zero the chosen cross-attention head's value contribution before fc_o."""
    attn = model.decoder.layers[layer].encoder_attention
    assert 0 <= head < attn.n_heads

    def silence(module, args):
        values = args[0].clone()
        values[..., head * attn.head_dim:(head + 1) * attn.head_dim] = 0
        return (values,)

    handle = attn.fc_o.register_forward_pre_hook(silence)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def encoder_states(model, sv, expressions):
    """Return a content-token mask and five [batch, position, dim] tensors."""
    seqs = [sv.encode(s) for s in expressions]
    width = max(map(len, seqs))
    ids = torch.tensor([s + [nr.PAD] * (width - len(s)) for s in seqs], device=model.device)
    layers = []

    def capture(module, args, out):
        layers.append(out)

    with ExitStack() as stack:
        for module in (model.encoder.tok_embedding, model.encoder.dropout, *model.encoder.layers):
            stack.callback(module.register_forward_hook(capture).remove)
        model.encoder(ids, model.make_src_mask(ids))
    return (ids != nr.PAD) & (ids != nr.SOS) & (ids != nr.EOS), layers


def representations(model, sv, expressions, batch_size=48):
    """Content-only mean pooling followed by L2 normalization at each depth."""
    pooled = []
    for start in range(0, len(expressions), batch_size):
        mask, layers = encoder_states(model, sv, expressions[start:start + batch_size])
        means = [(x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True) for x in layers]
        pooled.append(torch.nn.functional.normalize(torch.stack(means, 1), dim=-1).cpu().numpy())
    return np.concatenate(pooled)
