import os
import ast
import functools
import time
import statistics
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

try:
    from jax.experimental.shard_map import shard_map
except ImportError:
    from jax import shard_map

root = Path(os.environ["GROK_ROOT"])
work = Path(os.environ["GROK_WORK"])

original_source = root / "grok-1/model.py"
patched_source = work / "model.py"

def extract(path, name):
    tree = ast.parse(path.read_text())

    nodes = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
        and n.name == name
    ]

    assert len(nodes) == 1, name

    node = nodes[0]
    node.decorator_list = []

    return ast.fix_missing_locations(
        ast.Module(body=[node], type_ignores=[])
    )

def load(path, patched):
    ns = {"jax": jax, "jnp": jnp}

    names = []

    if patched:
        names.append("_selected_expert_matmul")

    names += [
        "moe_slow_matmul1",
        "moe_slow_matmul2"
    ]

    for name in names:
        exec(
            compile(
                extract(path, name),
                str(path),
                "exec"
            ),
            ns
        )

    return ns

old = load(original_source, False)
new = load(patched_source, True)

print("JAX:", jax.__version__)
print("DEVICES:", jax.devices())

devices = np.asarray(jax.devices()).reshape(1, -1)

mesh = Mesh(devices, ("data", "model"))

def wrap(fn, second=False):
    if second:
        specs = (
            P("data", "model"),
            P(None, "model", None),
            P(None, "model", None),
            P(None),
            P(None)
        )
        output = P("data", None)
    else:
        specs = (
            P("data", None),
            P(None, None, "model"),
            P(None, None, "model"),
            P(None),
            P(None)
        )
        output = P("data", "model")

    kwargs = dict(
        mesh=mesh,
        in_specs=specs,
        out_specs=output
    )

    try:
        mapped = shard_map(
            fn, check_rep=False, **kwargs
        )
    except TypeError:
        mapped = shard_map(
            fn, check_vma=False, **kwargs
        )

    return jax.jit(mapped)

old1 = wrap(old["moe_slow_matmul1"])
new1 = wrap(new["moe_slow_matmul1"])

old2 = wrap(old["moe_slow_matmul2"], True)
new2 = wrap(new["moe_slow_matmul2"], True)

def make_weights(rng, din, dout, dtype, second):
    w = rng.integers(
        -127, 128,
        size=(8, din, dout),
        dtype=np.int8
    )

    # Scales must follow the original sharding specs.
    scale_shape = (
        (8, din, 1)
        if second else
        (8, 1, dout)
    )

    scales = rng.uniform(
        0.001, 0.003,
        size=scale_shape
    )

    return (
        jnp.asarray(w),
        jnp.asarray(scales, dtype=dtype)
    )

def check(ref, out, dtype):
    assert ref.dtype == out.dtype, (
        ref.dtype, out.dtype
    )

    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(out, dtype=np.float64)

    assert np.isfinite(a).all()
    assert np.isfinite(b).all()

    rel = np.linalg.norm(a-b) / max(
        np.linalg.norm(a), 1e-12
    )

    limit = 1e-4 if dtype == jnp.float32 else 0.02

    assert rel < limit, (rel, limit)

    return float(rel)

def timing(fn, args):
    start = time.perf_counter()
    jax.block_until_ready(fn(*args))
    return time.perf_counter() - start

def test(hidden, ffn, tokens, dtype, second):
    rng = np.random.default_rng(42)

    din, dout = (
        (ffn, hidden)
        if second else
        (hidden, ffn)
    )

    x = jnp.asarray(
        rng.normal(size=(tokens, din)),
        dtype=dtype
    )

    x = jnp.repeat(x, 2, axis=0)

    ids = jnp.asarray(
        np.stack([
            rng.choice(8, 2, replace=False)
            for _ in range(tokens)
        ]),
        dtype=jnp.int32
    )

    gates = jnp.full(
        (tokens, 2), 0.5,
        dtype=dtype
    )

    w, scales = make_weights(
        rng, din, dout, dtype, second
    )

    args = (x, w, scales, ids, gates)

    baseline = old2 if second else old1
    candidate = new2 if second else new1

    ref = baseline(*args)
    out = candidate(*args)

    jax.block_until_ready(ref)
    jax.block_until_ready(out)

    error = check(ref, out, dtype)

    for _ in range(2):
        timing(baseline, args)
        timing(candidate, args)

    a, b = [], []

    for i in range(5):
        if i % 2:
            b.append(timing(candidate, args))
            a.append(timing(baseline, args))
        else:
            a.append(timing(baseline, args))
            b.append(timing(candidate, args))

    ta = statistics.median(a)
    tb = statistics.median(b)

    print(
        f"PASS H={hidden} FFN={ffn} "
        f"T={tokens} DTYPE={dtype} "
        f"MATMUL={2 if second else 1} "
        f"ORIGINAL={ta*1000:.3f}ms "
        f"PATCH={tb*1000:.3f}ms "
        f"SPEEDUP={ta/tb:.3f}x "
        f"ERROR={error:.9g}",
        flush=True
    )

for dtype in [jnp.float32, jnp.bfloat16]:
    for hidden, ffn in [
        (256, 512),
        (1024, 2048),
        (2048, 4096),
        (6144, 32768)
    ]:
        for second in [False, True]:
            test(hidden, ffn, 1, dtype, second)

            # Confirm the unchanged multi-token fallback.
            if hidden <= 2048:
                test(hidden, ffn, 8, dtype, second)

        jax.clear_caches()

print("ALL INTEGRATION TESTS PASSED")
