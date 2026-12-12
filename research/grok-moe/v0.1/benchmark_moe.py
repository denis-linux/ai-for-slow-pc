import ast
import copy
import os
import time
import statistics
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(os.environ["GROK_ROOT"])
SOURCE = ROOT / "grok-1/model.py"

print("JAX:", jax.__version__)
print("Devices:", jax.devices())

# Extract the original xAI function.
# Remove only the distributed shard_map decorator.
tree = ast.parse(SOURCE.read_text())

nodes = [
    n for n in ast.walk(tree)
    if isinstance(n, ast.FunctionDef)
    and n.name == "moe_slow_matmul1"
]

assert len(nodes) == 1

node = copy.deepcopy(nodes[0])
node.decorator_list = []

module = ast.Module(
    body=[node],
    type_ignores=[]
)

namespace = {
    "jax": jax,
    "jnp": jnp
}

exec(
    compile(
        ast.fix_missing_locations(module),
        str(SOURCE),
        "exec"
    ),
    namespace
)

original = jax.jit(namespace["moe_slow_matmul1"])

print("\nORIGINAL XAI FUNCTION:")
print(ast.unparse(node))

# Optimized expert-specific matrix multiplication.
# Dequantize only the selected expert's weights.
@jax.jit
def expert_matmul(x, w, scales):
    return x @ (w * scales)

def sparse_matmul(x, w, scales, index, prob):
    # Include grouping overhead in the benchmark.
    ids = np.asarray(index).reshape(-1)

    result = jnp.zeros(
        (x.shape[0], w.shape[-1]),
        dtype=jnp.result_type(x, scales)
    )

    for expert in range(w.shape[0]):
        rows = np.flatnonzero(ids == expert)

        if rows.size == 0:
            continue

        rows = jnp.asarray(rows)

        selected = expert_matmul(
            x[rows],
            w[expert],
            scales[expert]
        )

        result = result.at[rows].set(selected)

    return result

# Three matrix multiplications used by the original MoE.
def moe_forward(matmul, x, weights, index, gates):
    tokens, hidden = x.shape
    k = index.shape[1]

    broad = jnp.repeat(x, k, axis=0)

    wv, sv, wg, sg, wo, so = weights

    v = matmul(broad, wv, sv, index, gates)
    g = matmul(broad, wg, sg, index, gates)

    activated = v * jax.nn.gelu(g)

    out = matmul(
        activated, wo, so, index, gates
    )

    out = out.reshape(tokens, k, hidden)

    return jnp.sum(
        out * gates[:, :, None],
        axis=1
    )

def sync(x):
    return jax.block_until_ready(x)

def measure(fn):
    start = time.perf_counter()
    sync(fn())
    return time.perf_counter() - start

def make_weights(rng, experts, din, dout, dtype):
    w = rng.integers(
        -127, 128,
        size=(experts, din, dout),
        dtype=np.int8
    )

    scales = rng.uniform(
        0.001, 0.003,
        size=(experts, 1, dout)
    ).astype(np.float32)

    return (
        jnp.asarray(w),
        jnp.asarray(scales, dtype=dtype)
    )

def test(tokens, hidden, ffn, dtype, routing):
    rng = np.random.default_rng(42)

    experts = 8
    topk = 2

    x = jnp.asarray(
        rng.normal(size=(tokens, hidden)),
        dtype=dtype
    )

    if routing == "concentrated":
        logits = np.zeros(
            (tokens, experts),
            dtype=np.float32
        )
        logits[:, 0] = 4
        logits[:, 1] = 3
    else:
        logits = rng.normal(
            size=(tokens, experts)
        ).astype(np.float32)

    probs = jax.nn.softmax(
        jnp.asarray(logits),
        axis=-1
    )

    gates, index = jax.lax.top_k(
        probs, topk
    )

    gates = gates.astype(dtype)

    wv, sv = make_weights(
        rng, experts, hidden, ffn, dtype
    )

    wg, sg = make_weights(
        rng, experts, hidden, ffn, dtype
    )

    wo, so = make_weights(
        rng, experts, ffn, hidden, dtype
    )

    weights = (wv, sv, wg, sg, wo, so)

    def baseline():
        return moe_forward(
            original, x, weights, index, gates
        )

    def optimized():
        return moe_forward(
            sparse_matmul, x, weights, index, gates
        )

    ref = np.asarray(
        sync(baseline()),
        dtype=np.float32
    )

    opt = np.asarray(
        sync(optimized()),
        dtype=np.float32
    )

    assert np.isfinite(ref).all()
    assert np.isfinite(opt).all()

    error = ref - opt

    max_abs = np.max(np.abs(error))

    relative_l2 = (
        np.linalg.norm(error)
        / max(np.linalg.norm(ref), 1e-12)
    )

    if dtype == jnp.float32:
        np.testing.assert_allclose(
            ref, opt,
            rtol=1e-3,
            atol=1e-4
        )
    else:
        assert relative_l2 < 0.02, (
            "BF16 relative error too large"
        )

    # Exclude JIT compilation from steady-state timing.
    for _ in range(3):
        sync(baseline())
        sync(optimized())

    original_times = []
    sparse_times = []

    for i in range(7):
        if i % 2:
            sparse_times.append(measure(optimized))
            original_times.append(measure(baseline))
        else:
            original_times.append(measure(baseline))
            sparse_times.append(measure(optimized))

    before = statistics.median(original_times)
    after = statistics.median(sparse_times)

    active = np.unique(
        np.asarray(index)
    ).size

    print("\n" + "=" * 55)
    print(
        f"TOKENS={tokens} HIDDEN={hidden} "
        f"FFN={ffn} DTYPE={dtype}"
    )
    print(f"ROUTING={routing}")
    print(f"ACTIVE_EXPERTS={active}/8")
    print("CORRECTNESS: PASS")
    print(f"MAX_ABS_ERROR={max_abs:.8g}")
    print(f"RELATIVE_L2_ERROR={relative_l2:.8g}")
    print(f"ORIGINAL={before*1000:.3f} ms")
    print(f"OPTIMIZED={after*1000:.3f} ms")
    print(f"SPEEDUP={before/after:.3f}x")
    print(
        f"TIME_SAVED="
        f"{100*(1-after/before):.2f}%"
    )
    print(flush=True)

# Decode and prefill workloads.
for dtype in [jnp.float32, jnp.bfloat16]:
    for tokens in [1, 8, 32, 128]:
        test(
            tokens=tokens,
            hidden=256,
            ffn=512,
            dtype=dtype,
            routing="random"
        )

    for tokens in [1, 32, 128]:
        test(
            tokens=tokens,
            hidden=1024,
            ffn=2048,
            dtype=dtype,
            routing="random"
        )

    test(
        tokens=128,
        hidden=1024,
        ffn=2048,
        dtype=dtype,
        routing="concentrated"
    )

print("\nALL 16 MOE TESTS PASSED")
