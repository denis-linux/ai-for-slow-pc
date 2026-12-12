import os
import ast
import copy
import time
import statistics
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(os.environ["GROK_ROOT"])

# Load v0.1 functions without running its benchmarks.
tree = ast.parse(
    (ROOT / "benchmark_moe.py").read_text()
)

tree.body = [
    node for node in tree.body
    if not isinstance(node, ast.For)
    and not (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "print"
    )
]

ns = {}

exec(
    compile(
        ast.fix_missing_locations(tree),
        "benchmark_moe.py",
        "exec"
    ),
    ns
)

original = ns["original"]
sparse_v1 = ns["sparse_matmul"]
moe_forward = ns["moe_forward"]
make_weights = ns["make_weights"]

print("JAX:", jax.__version__)
print("Devices:", jax.devices())


# Full FFN compiled as one expert operation.
@jax.jit
def expert_ffn(x, weights):
    wv, sv, wg, sg, wo, so = weights

    v = x @ (wv * sv)
    g = x @ (wg * sg)

    activated = v * jax.nn.gelu(g)

    return activated @ (wo * so)


# Original computation in one JIT graph.
@jax.jit
def dense_jit(x, weights, index, gates):
    return moe_forward(
        original, x, weights, index, gates
    )


# Group tokens once for the entire expert FFN.
def grouped_v2(x, weights, index, gates):
    tokens, hidden = x.shape
    k = index.shape[1]

    ids = np.asarray(index).reshape(-1)

    order = np.argsort(ids, kind="stable")

    counts = np.bincount(
        ids, minlength=8
    )

    offsets = np.concatenate(
        ([0], np.cumsum(counts))
    )

    broad = jnp.repeat(x, k, axis=0)

    grouped = broad[jnp.asarray(order)]

    parts = []

    for expert in range(8):
        start = int(offsets[expert])
        end = int(offsets[expert + 1])

        if start == end:
            continue

        ew = tuple(
            w[expert] for w in weights
        )

        parts.append(
            expert_ffn(
                grouped[start:end], ew
            )
        )

    packed = jnp.concatenate(parts, axis=0)

    inverse = np.argsort(order)

    restored = packed[
        jnp.asarray(inverse)
    ]

    restored = restored.reshape(
        tokens, k, hidden
    )

    return jnp.sum(
        restored * gates[:, :, None],
        axis=1
    )


# Entire sparse execution inside one JIT graph.
# This path processes one routed row at a time.
@jax.jit
def sparse_jit(x, weights, index, gates):
    tokens, hidden = x.shape
    k = index.shape[1]

    broad = jnp.repeat(x, k, axis=0)
    ids = index.reshape(-1)

    def process(item):
        row, expert = item

        ew = tuple(
            w[expert] for w in weights
        )

        out = expert_ffn(
            row[None, :], ew
        )

        return out[0]

    out = jax.lax.map(
        process, (broad, ids)
    )

    out = out.reshape(
        tokens, k, hidden
    )

    return jnp.sum(
        out * gates[:, :, None],
        axis=1
    )


def sync(x):
    return jax.block_until_ready(x)



def reference_fp64(x, weights, index, gates):

    x = np.asarray(x, dtype=np.float64)
    ids = np.asarray(index)
    gates = np.asarray(gates, dtype=np.float64)

    tokens, hidden = x.shape
    k = ids.shape[1]

    broad = np.repeat(x, k, axis=0)
    flat_ids = ids.reshape(-1)

    result = np.zeros_like(broad)

    for expert in range(8):
        rows = np.flatnonzero(flat_ids == expert)

        if not rows.size:
            continue

        wv, sv, wg, sg, wo, so = [
            np.asarray(w[expert], dtype=np.float64)
            for w in weights
        ]

        v = broad[rows] @ (wv * sv)
        g = broad[rows] @ (wg * sg)

        # Match JAX's default approximate GELU.
        g = 0.5 * g * (
            1.0 + np.tanh(
                np.sqrt(2.0 / np.pi) *
                (g + 0.044715 * g**3)
            )
        )

        result[rows] = (v * g) @ (wo * so)

    return np.sum(
        result.reshape(tokens, k, hidden)
        * gates[:, :, None],
        axis=1
    )


def relative_error(ref, out):
    ref = np.asarray(ref, dtype=np.float64)
    out = np.asarray(out, dtype=np.float64)

    return np.linalg.norm(ref - out) / max(
        np.linalg.norm(ref), 1e-12
    )


def compare(tokens, hidden, dtype, routing):
    rng = np.random.default_rng(42)

    ffn = hidden * 2

    x = jnp.asarray(
        rng.normal(size=(tokens, hidden)),
        dtype=dtype
    )

    logits = rng.normal(
        size=(tokens, 8)
    ).astype(np.float32)

    if routing == "concentrated":
        logits[:] = 0
        logits[:, 0] = 4
        logits[:, 1] = 3

    probs = jax.nn.softmax(
        jnp.asarray(logits), axis=-1
    )

    gates, index = jax.lax.top_k(
        probs, 2
    )

    gates = gates.astype(dtype)

    weights = (
        *make_weights(
            rng, 8, hidden, ffn, dtype
        ),
        *make_weights(
            rng, 8, hidden, ffn, dtype
        ),
        *make_weights(
            rng, 8, ffn, hidden, dtype
        )
    )

    methods = {
        "original": lambda: moe_forward(
            original, x, weights, index, gates
        ),
        "dense_jit": lambda: dense_jit(
            x, weights, index, gates
        ),
        "sparse_v1": lambda: moe_forward(
            sparse_v1, x, weights, index, gates
        ),
        "grouped_v2": lambda: grouped_v2(
            x, weights, index, gates
        )
    }

    # Per-row execution may reread expert weights.
    # Restrict it to decode/small-batch tests.
    if tokens <= 8:
        methods["sparse_jit"] = lambda: sparse_jit(
            x, weights, index, gates
        )

    ref = np.asarray(
        sync(methods["original"]()),
        dtype=np.float32
    )

    print("\n" + "=" * 65)
    print(
        f"TOKENS={tokens} HIDDEN={hidden} "
        f"FFN={ffn} DTYPE={dtype} "
        f"ROUTING={routing}",
        flush=True
    )


    truth = reference_fp64(
        x, weights, index, gates
    )

    base_error = relative_error(truth, ref)

    print(
        f"ORIGINAL_FP64_ERROR={base_error:.9g}",
        flush=True
    )

    errors = {}


    for name, fn in methods.items():
        out = np.asarray(
            sync(fn()),
            dtype=np.float32
        )

        assert np.isfinite(out).all()

        rel = (
            np.linalg.norm(ref - out)
            / max(np.linalg.norm(ref), 1e-12)
        )

        errors[name] = rel

        fp64_error = relative_error(truth, out)

        max_abs = np.max(
            np.abs(
                ref.astype(np.float64) -
                out.astype(np.float64)
            )
        )

        print(
            f"CHECK {name}: "
            f"FP64_ERROR={fp64_error:.9g} "
            f"RELATIVE_L2={rel:.9g} "
            f"MAX_ABS={max_abs:.9g}",
            flush=True
        )

        if dtype == jnp.float32:
            assert base_error < 1e-4, (
                "Original FP32 error", base_error
            )

            assert rel < 1e-4, (
                name, "FP32 relative error", rel
            )

            assert fp64_error < 1e-4, (
                name, "FP64 reference error",
                fp64_error
            )

            assert max_abs < (
                1e-4 * max(
                    1.0,
                    np.max(np.abs(truth))
                )
            ), (name, "Maximum absolute error")

        else:
            assert rel < 0.02, (
                name, "BF16 error", rel
            )

            assert base_error < 0.03
            assert fp64_error < 0.03, (
                name, "BF16 FP64 error",
                fp64_error
            )

        # Warmup outside measured section.
        for _ in range(3):
            sync(fn())

    timings = {
        name: [] for name in methods
    }

    names = list(methods)

    # Rotate execution order to reduce timing bias.
    for i in range(7):
        order = names[i % len(names):]
        order += names[:i % len(names)]

        for name in order:
            start = time.perf_counter()

            sync(methods[name]())

            elapsed = (
                time.perf_counter() - start
            )

            timings[name].append(elapsed)

    medians = {
        name: statistics.median(values)
        for name, values in timings.items()
    }

    base = medians["original"]
    dense = medians["dense_jit"]

    for name, elapsed in medians.items():
        print(
            f"{name:14s} "
            f"{elapsed*1000:10.3f} ms "
            f"vs_original={base/elapsed:7.3f}x "
            f"vs_dense_jit={dense/elapsed:7.3f}x "
            f"error={errors[name]:.8g} PASS"
        )

    candidates = [
        "dense_jit",
        "grouped_v2"
    ]

    if "sparse_jit" in methods:
        candidates.append("sparse_jit")

    winner = min(
        candidates,
        key=lambda n: medians[n]
    )

    print("FASTEST_PATH=" + winner)
    print("CORRECTNESS: PASS", flush=True)


cases = 0

for dtype in [jnp.float32, jnp.bfloat16]:
    for hidden in [256, 1024, 2048]:
        for tokens in [1, 8, 32, 128]:
            compare(
                tokens, hidden,
                dtype, "random"
            )
            cases += 1

        compare(
            128, hidden,
            dtype, "concentrated"
        )
        cases += 1

        jax.clear_caches()

print(
    f"\nALL {cases} CONFIGURATIONS PASSED"
)
