"""Grouped and per-row sparse FFN kernels from the v0.2.1 experiment.
Extracted from the tested benchmark; not a full Grok-1 integration.
"""
import jax
import jax.numpy as jnp
import numpy as np

@jax.jit
def expert_ffn(x, weights):
    wv, sv, wg, sg, wo, so = weights
    v = x @ (wv * sv)
    g = x @ (wg * sg)
    activated = v * jax.nn.gelu(g)
    return activated @ (wo * so)

def grouped_v2(x, weights, index, gates):
    tokens, hidden = x.shape
    k = index.shape[1]
    ids = np.asarray(index).reshape(-1)
    order = np.argsort(ids, kind="stable")
    counts = np.bincount(ids, minlength=8)
    offsets = np.concatenate(([0], np.cumsum(counts)))
    broad = jnp.repeat(x, k, axis=0)
    grouped = broad[jnp.asarray(order)]
    parts = []
    for expert in range(8):
        start = int(offsets[expert])
        end = int(offsets[expert + 1])
        if start == end:
            continue
        ew = tuple(w[expert] for w in weights)
        parts.append(expert_ffn(grouped[start:end], ew))
    packed = jnp.concatenate(parts, axis=0)
    inverse = np.argsort(order)
    restored = packed[jnp.asarray(inverse)]
    restored = restored.reshape(tokens, k, hidden)
    return jnp.sum(restored * gates[:, :, None], axis=1)

@jax.jit
def sparse_jit(x, weights, index, gates):
    tokens, hidden = x.shape
    k = index.shape[1]
    broad = jnp.repeat(x, k, axis=0)
    ids = index.reshape(-1)
    def process(item):
        row, expert = item
        ew = tuple(w[expert] for w in weights)
        out = expert_ffn(row[None, :], ew)
        return out[0]
    out = jax.lax.map(process, (broad, ids))
    out = out.reshape(tokens, k, hidden)
    return jnp.sum(out * gates[:, :, None], axis=1)
