# ai-for-slow-pc

**Run capable open-weight LLMs on older hardware — CPU-only and CPU + small GPU.**

A growing collection of reproducible inference profiles and installation scripts. First tested target: a 2016-era Intel Xeon server with an 8 GiB NVIDIA GPU. The project is not a new model and does not train or modify GPT-OSS weights; it builds [llama.cpp](https://github.com/ggml-org/llama.cpp) and runs published models efficiently.

## Quick start — Xeon + RTX 3050

On **Ubuntu/Debian Linux x86_64**, with NVIDIA driver and CUDA Toolkit (including `nvcc`) already installed:

```bash
git clone https://github.com/denis-linux/ai-for-slow-pc.git
cd ai-for-slow-pc
bash install.sh
bash run.sh xeon-rtx3050-gpt-oss20b
```

The runner fetches the GPT-OSS-20B GGUF from Hugging Face on first use, unless `MODEL_FILE` points to an existing local GGUF. Model download requires network access. Installation compiles llama.cpp; it **does not reinstall the NVIDIA driver**.

For CPU-only setup without CUDA:

```bash
BUILD_CUDA=0 bash install.sh
bash run.sh xeon-cpu-gpt-oss20b
```

For an already prepared machine, skip reinstalling packages and CPU compilation:

```bash
INSTALL_PACKAGES=0 BUILD_CPU=0 bash install.sh
```

## Tested reference system

| Hardware | Specification |
|---|---|
| CPU | Intel Xeon E5-2697 v4, Broadwell-EP (2016) |
| CPU topology | 18 cores / 36 threads |
| ISA | AVX2, FMA3, F16C, BMI1/BMI2 (no AVX-512, AMX or VNNI) |
| Cache | 45 MiB L3 |
| Memory | 64 GB DDR4 RAM |
| GPU | NVIDIA GeForce RTX 3050, 8 GiB VRAM, compute capability 8.6 |
| Driver observed | 580.159.03 |
| CUDA | Driver reports runtime compatibility up to CUDA 13.0; CUDA Toolkit `nvcc` required separately for builds |
| OS | Linux, SSH/headless operation supported |
| Inference backend | llama.cpp, CUDA + Broadwell-tuned CPU code |

The observed hardware is an **older workstation/server-class host**, not a requirement for every future profile. Build scripts assume a CPU implementing AVX2.

## Measured results on the reference system

**Model:** `ggml-org/gpt-oss-20b-GGUF`, GPT-OSS-20B, MXFP4 (MoE).

| Configuration | Prompt | Generation | VRAM |
|---|---:|---:|---:|
| CPU-only | 71.0 tok/s | 11.4 tok/s | no GPU |
| Hybrid, `CPU_MOE=18` | 28.8 tok/s | 21.1 tok/s | ~4185 MiB |
| Hybrid, `CPU_MOE=10` | 44.8 tok/s | **30.1 tok/s** | ~7419 MiB |

Measurements were from individual **very short greeting** prompts and are **not a reproducible comparative benchmark**. Performance can differ on longer replies, context sizes, CUDA/llama.cpp revisions, and other machines. `CPU_MOE=10` leaves ~773 MiB of an 8192 MiB GPU; this is a tight margin. If an out-of-memory error occurs, try `CPU_MOE=12` or `CPU_MOE=14`, and/or lower `CTX`.

The model is not fully loaded into the RTX 3050. The `--n-cpu-moe` option keeps MoE expert weights for the first N layers on CPU, while GPU acceleration handles offloaded portions. The model still relies on CPU, system RAM, and PCIe transfers.

## Commands

```bash
# Hybrid profile, measured baseline
bash run.sh xeon-rtx3050-gpt-oss20b

# Safer GPU-memory headroom (uses same profile, change just one setting)
CPU_MOE=12 bash run.sh xeon-rtx3050-gpt-oss20b

# CPU-only
bash run.sh xeon-cpu-gpt-oss20b

# Use a local model instead of downloading
MODEL_FILE=/mnt/fast/models/gpt-oss-20b.gguf bash run.sh xeon-rtx3050-gpt-oss20b

# Use a different context, only if VRAM permits
CTX=4096 CPU_MOE=10 bash run.sh xeon-rtx3050-gpt-oss20b

# Inspect GPU use during inference (another SSH terminal)
watch -n 1 nvidia-smi

# GPU benchmark (requires a downloaded local GGUF file)
MODEL_FILE=/path/to/model.gguf bash benchmark.sh xeon-rtx3050-gpt-oss20b
```

Avoid running two GPU instances concurrently on an 8 GiB card. Check actual speed *and correctness*, not only utilization or token throughput.

## Installation details

The installer:

1. Installs the compiler, CMake/Ninja, Git and curl through apt.
2. Checks x86_64 and AVX2; creates `/mnt/fast/xeon-ai` (override: `AI_ROOT`).
3. Reuses an existing llama.cpp checkout without resetting/updating local changes.
4. Compiles a **CPU-only** build tuned for Broadwell (`-march=broadwell`), and a separate **CUDA + CPU** build for RTX 3050 (`CMAKE_CUDA_ARCHITECTURES=86`).
5. Prints the available GPU devices and saves build logs.

### CUDA Toolkit

`nvidia-smi` displaying a CUDA version **does not mean `nvcc` is installed**. Check:

```bash
nvidia-smi
nvcc --version
```

If `nvcc` is missing, install a compatible CUDA Toolkit for your Linux distribution. On suitable Ubuntu/Debian repositories, an optional shortcut is:

```bash
INSTALL_CUDA_TOOLKIT=1 bash install.sh
```

This optional apt package may be old; check compatibility with your chosen llama.cpp revision. For current upstream build details see [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md). Do **not** reinstall or downgrade a working NVIDIA driver just to install the toolkit.

### Reproducibility

The current installer clones upstream HEAD when there is no existing checkout, and records the commit in `$AI_ROOT/logs/llama-revision.txt`. Results can drift as upstream changes. For an exact reproduction, check out a specific compatible upstream commit and rebuild.

## Project structure

```text
ai-for-slow-pc/
├── install.sh                        # Linux CPU + NVIDIA hybrid builder
├── run.sh                            # Generic profile-based CLI runner
├── benchmark.sh                      # Local GGUF benchmark
├── profiles/
│   ├── xeon-rtx3050-gpt-oss20b.env   # Measured reference configuration
│   └── xeon-cpu-gpt-oss20b.env       # CPU-only baseline
└── README.md
```

## Roadmap

| Target | Status | Notes |
|---|---|---|
| Xeon Broadwell + RTX 3050 / GPT-OSS-20B | **Tested manually** | CUDA + CPU MoE, 30.1 tok/s on short greeting |
| Xeon Broadwell + RTX 3050 / second model | Planned | New model-specific profile and comparable reasoning tests |
| Xeon Broadwell / CPU-only MoE comparisons | Planned | Throughput vs. useful answer quality |
| MacBook M5 (Apple Silicon) | Planned, **not tested here** | Separate `macos/` installer using Metal and unified memory |
| Shared intelligence benchmarks | Planned | Reasoning, adaptation, analysis, accuracy and joules / correct answer |

When introducing another model, **add another profile rather than overwriting the validated GPT-OSS profile**. Apple Silicon will get its own installer; Intel Xeon `-march=broadwell`, CUDA compute 8.6 and discrete VRAM concepts do not apply to a MacBook M5.

## License and attribution

This repository contains installer and configuration scripts; it does not redistribute GPT-OSS weights or llama.cpp source. Follow the [llama.cpp](https://github.com/ggml-org/llama.cpp) license and the model's upstream license. No performance guarantee is offered for hardware other than the reference system.
