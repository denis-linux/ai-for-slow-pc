#!/bin/bash
set -euo pipefail
umask 077
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 DO_NOT_TRACK=1
ROLE="${1:-logic}"
case "$ROLE" in logic|reasoning) ;; *) echo "Use logic or reasoning"; exit 2;; esac
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo "Apple Silicon macOS required"; exit 1; }
ROOT="${M5_WORK_DIR:-$HOME/m5-neural-processor}"
mkdir -p "$ROOT/$ROLE/data"
cd "$ROOT"
# Default: offline only. Use approved local wheels/model, or explicitly enable downloads.
if [[ ! -x .venv/bin/python ]]; then python3 -m venv .venv; fi
PY="$ROOT/.venv/bin/python"
if ! "$PY" -c 'import mlx_lm' >/dev/null 2>&1; then
  if [[ "${ALLOW_DOWNLOADS:-0}" == 1 ]]; then
    "$PY" -m pip --disable-pip-version-check install mlx-lm
  else
    "$PY" -m pip --disable-pip-version-check install --no-index --find-links "${WHEEL_DIR:-$ROOT/wheels}" mlx-lm
  fi
fi
MODEL="${MODEL_DIR:-$ROOT/model}"
if [[ ! -f "$MODEL/config.json" ]]; then
  if [[ "${ALLOW_DOWNLOADS:-0}" != 1 ]]; then
    echo "Missing local model: $MODEL. Supply approved model files or enable approved downloads."
    exit 1
  fi
  "$PY" - "$MODEL" <<'PYCODE'
import sys
from huggingface_hub import snapshot_download
snapshot_download("mlx-community/Qwen3-4B-4bit", local_dir=sys.argv[1], token=False)
PYCODE
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$PY" - "$ROLE" "$ROOT/$ROLE/data" <<'PYCODE'
import random, json, sys
from pathlib import Path
role, out = sys.argv[1], Path(sys.argv[2])
def example(r):
    a,b,c = [r.randrange(2,1000) for _ in range(3)]
    if role == "logic":
        kind = r.randrange(3)
        if kind == 0:
            q = f"A box contains {a} items. Add {b}, then remove {c}. What is the net inventory? Negative values are allowed."
            ans = f"{a} + {b} - {c} = {a+b-c}."
        elif kind == 1:
            q = f"An array starts at {a}. Repeat addition of {b} exactly {c} times. Find the final value."
            ans = f"{a} + {b} * {c} = {a+b*c}."
        else:
            q = f"Find the remainder of {a*b+c} divided by {b}."
            ans = str((a*b+c)%b)
    else:
        kind = r.randrange(3)
        if kind == 0:
            q = f"Someone claims {a} + {b} = {a+b+c}. Check and correct their answer."
            ans = f"Incorrect. {a} + {b} = {a+b}."
        elif kind == 1:
            q = f"Rule: if A occurs, B occurs. If B occurs, C occurs. A occurs. Does C occur? Case {a}."
            ans = "Yes. A implies B, and B implies C."
        else:
            q = f"Rule: if A occurs, B occurs. B occurs. Does this alone prove A? Case {a}."
            ans = "No. B may have another cause; the converse is not established."
    return {"messages":[{"role":"user","content":q},{"role":"assistant","content":ans}]}
seen=set()
for name,count,seed in [("train",4000,42),("valid",200,43),("test",200,44)]:
    r=random.Random(seed)
    with (out/(name+".jsonl")).open("w") as f:
        n=0
        while n<count:
            obj=example(r)
            key=obj["messages"][0]["content"]
            if key in seen: continue
            seen.add(key); n+=1
            f.write(json.dumps(obj)+"\n")
PYCODE
RUN="$ROOT/$ROLE/run-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RUN"
caffeinate -i "$PY" -m mlx_lm lora --model "$MODEL" --train --data "$ROOT/$ROLE/data" --mask-prompt --iters "${ITERS:-600}" --batch-size 1 --num-layers 8 --max-seq-length 512 --grad-checkpoint --learning-rate 1e-5 --adapter-path "$RUN/adapters" 2>&1 | tee "$RUN/train.log"
"$PY" -m mlx_lm lora --model "$MODEL" --data "$ROOT/$ROLE/data" --adapter-path "$RUN/adapters" --test 2>&1 | tee "$RUN/test.log"
echo "Local results: $RUN"
