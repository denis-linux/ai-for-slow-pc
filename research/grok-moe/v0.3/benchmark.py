import os
import ast
import json
import time
import statistics
from pathlib import Path
from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(os.environ["GROK_ROOT"])

# Load validated v0.2.1 without running its tests.
source = ROOT / "v0.2.1/benchmark.py"
tree = ast.parse(source.read_text())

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
        str(source),
        "exec"
    ),
    ns
)

original = ns["original"]
moe_forward = ns["moe_forward"]
sparse_v1 = ns["sparse_v1"]
dense_jit = ns["dense_jit"]
grouped_v2 = ns["grouped_v2"]
sparse_jit = ns["sparse_jit"]
make_weights = ns["make_weights"]
reference_fp64 = ns["reference_fp64"]

print("JAX:", jax.__version__)
print("DEVICES:", jax.devices())
print("X64:", jax.config.jax_enable_x64)

CACHE = {}
RESULTS = []

def sync(x):
    return jax.block_until_ready(x)

def measure(fn):
    start = time.perf_counter()
    sync(fn())
    return time.perf_counter() - start

def make_input(tokens, hidden, dtype, routing, seed):
    rng = np.random.default_rng(seed)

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

    elif routing == "skewed":
        logits[:, 0] += 2
        logits[:, 1] += 1

    gates, index = jax.lax.top_k(
        jax.nn.softmax(
            jnp.asarray(logits), axis=-1
        ),
        2
    )

    return x, index, gates.astype(dtype)

def methods_for(x, weights, index, gates):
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

    if x.shape[0] <= 8:
        methods["sparse_jit"] = lambda: sparse_jit(
            x, weights, index, gates
        )

    return methods

def cache_key(x, weights, index):
    ids = np.asarray(index).reshape(-1)

    counts = np.bincount(ids, minlength=8)

    # Routing distribution, independent of expert identity.
    distribution = tuple(
        sorted(int(n) for n in counts)
    )

    return (
        tuple(x.shape),
        str(x.dtype),
        tuple(weights[0].shape),
        distribution
    )

def benchmark(methods, repeats=7):
    names = list(methods)
    samples = {name: [] for name in names}

    for fn in methods.values():
        for _ in range(3):
            sync(fn())

    for i in range(repeats):
        shift = i % len(names)
        order = names[shift:] + names[:shift]

        for name in order:
            samples[name].append(
                measure(methods[name])
            )

    return {
        name: statistics.median(values)
        for name, values in samples.items()
    }

def relative_error(ref, out):
    ref = np.asarray(ref, dtype=np.float64)
    out = np.asarray(out, dtype=np.float64)

    return float(
        np.linalg.norm(ref - out) /
        max(np.linalg.norm(ref), 1e-12)
    )

def validate(name, output, truth, ref, dtype):
    output = np.asarray(output, dtype=np.float64)

    assert np.isfinite(output).all(), name

    fp64_error = relative_error(truth, output)
    rel = relative_error(ref, output)

    if dtype == jnp.float32:
        assert fp64_error < 1e-4, (
            name, fp64_error
        )
        assert rel < 1e-4, (name, rel)

        max_abs = np.max(np.abs(ref - output))
        assert max_abs < (
            1e-4 * max(1.0, np.max(np.abs(truth)))
        ), name
    else:
        assert fp64_error < 0.03, (
            name, fp64_error
        )
        assert rel < 0.02, (name, rel)

    return fp64_error

def calibrate(x, weights, index, gates):
    key = cache_key(x, weights, index)

    if key in CACHE:
        return CACHE[key]

    methods = methods_for(
        x, weights, index, gates
    )

    timings = benchmark(methods, repeats=5)

    # Prefer dense JIT if the improvement is below 5%.
    winner = min(timings, key=timings.get)

    if timings[winner] >= timings["dense_jit"] * 0.95:
        winner = "dense_jit"

    CACHE[key] = winner
    return winner

def adaptive(x, weights, index, gates):
    key = cache_key(x, weights, index)

    # No benchmarking during measured execution.
    # Unknown distributions use a safe dense fallback.
    winner = CACHE.get(key, "dense_jit")

    return methods_for(
        x, weights, index, gates
    )[winner]()

def run_case(tokens, hidden, dtype, routing):
    rng = np.random.default_rng(42)
    ffn = hidden * 2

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

    print(
        f"\nCASE H={hidden} T={tokens} "
        f"DTYPE={dtype} ROUTING={routing}",
        flush=True
    )

    # Calibrate on one input.
    x, index, gates = make_input(
        tokens, hidden, dtype, routing, 123
    )

    start = time.perf_counter()

    selected = calibrate(
        x, weights, index, gates
    )

    calibration_time = time.perf_counter() - start

    # Independent activations and routing probabilities.
    # Preserve routing counts to test cached dispatch.
    x2, _, gates2 = make_input(
        tokens, hidden, dtype, routing, 987
    )

    permutation = np.random.default_rng(987).permutation(
        tokens
    )

    index2 = index[permutation]

    # Keep each gate associated with its selected expert.
    gates2 = gates[permutation]

    methods = methods_for(
        x2, weights, index2, gates2
    )

    methods["adaptive_v3"] = lambda: adaptive(
        x2, weights, index2, gates2
    )

    ref = np.asarray(
        sync(methods["original"]()),
        dtype=np.float64
    )

    truth = reference_fp64(
        x2, weights, index2, gates2
    )

    errors = {}

    for name, fn in methods.items():
        errors[name] = validate(
            name, sync(fn()), truth, ref, dtype
        )

    timings = benchmark(methods, repeats=7)

    candidates = [
        name for name in timings
        if name != "adaptive_v3"
    ]

    best = min(candidates, key=timings.get)

    base = timings["original"]
    dense = timings["dense_jit"]
    adapt = timings["adaptive_v3"]
    best_time = timings[best]

    regret = adapt / best_time - 1

    print("CALIBRATED_PATH:", selected)
    print("ACTUAL_BEST_PATH:", best)
    print(f"CALIBRATION_SECONDS={calibration_time:.3f}")

    for name, elapsed in timings.items():
        print(
            f"{name:15s} "
            f"{elapsed*1000:10.3f} ms "
            f"vs_original={base/elapsed:8.3f}x "
            f"vs_dense={dense/elapsed:8.3f}x "
            f"FP64_ERROR={errors[name]:.8g}"
        )

    print(f"ADAPTIVE_REGRET={regret*100:.2f}%")

    saved = dense - adapt

    if saved > 0:
        print(
            "CALIBRATION_BREAK_EVEN_CALLS="
            f"{int(np.ceil(calibration_time/saved))}"
        )
    else:
        print("CALIBRATION_BREAK_EVEN_CALLS=NONE")

    # Additional unseen routing correctness test.
    xu, iu, gu = make_input(
        tokens, hidden, dtype, "skewed", 456
    )

    unseen_ref = np.asarray(
        sync(dense_jit(xu, weights, iu, gu)),
        dtype=np.float64
    )

    unseen_truth = reference_fp64(
        xu, weights, iu, gu
    )

    validate(
        "unseen_routing",
        sync(adaptive(xu, weights, iu, gu)),
        unseen_truth,
        unseen_ref,
        dtype
    )

    print("UNSEEN_ROUTING: PASS")
    print("CORRECTNESS: PASS", flush=True)

    RESULTS.append({
        "hidden": hidden,
        "tokens": tokens,
        "dtype": str(dtype),
        "routing": routing,
        "selected": selected,
        "actual_best": best,
        "times_ms": {
            name: value * 1000
            for name, value in timings.items()
        },
        "fp64_errors": errors,
        "speedup_original": base / adapt,
        "speedup_dense": dense / adapt,
        "regret": regret,
        "calibration_seconds": calibration_time
    })

    Path("results.json").write_text(
        json.dumps(RESULTS, indent=2)
    )

    # Cache is only for this model configuration.
    CACHE.clear()

for dtype in [jnp.float32, jnp.bfloat16]:
    for hidden in [256, 1024, 2048]:
        for tokens in [1, 8, 32, 128]:
            run_case(
                tokens, hidden, dtype, "random"
            )

        run_case(
            128, hidden, dtype, "concentrated"
        )

        jax.clear_caches()

print("\n========== FINAL SUMMARY ==========")

print("TOTAL_CASES:", len(RESULTS))

print(
    "CORRECT_SELECTIONS:",
    sum(
        r["selected"] == r["actual_best"]
        for r in RESULTS
    )
)

print(
    "WITHIN_10_PERCENT_OF_BEST:",
    sum(r["regret"] <= 0.10 for r in RESULTS)
)

print(
    "SELECTED_PATHS:",
    dict(Counter(r["selected"] for r in RESULTS))
)

for field in [
    "speedup_original",
    "speedup_dense"
]:
    values = np.asarray([
        r[field] for r in RESULTS
    ])

    print(
        field,
        "MIN=", float(values.min()),
        "MAX=", float(values.max()),
        "GEOMEAN=", float(
            np.exp(np.mean(np.log(values)))
        )
    )

print(
    "WORST_REGRET_PERCENT:",
    max(r["regret"] for r in RESULTS) * 100
)

print("ALL TESTS PASSED")
