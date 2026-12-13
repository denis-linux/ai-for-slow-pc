#!/bin/bash
set -euo pipefail
export MODE="${1:-causal}"
ROOT="$(find "$HOME" -maxdepth 1 -type d -name "m5-research-$MODE-*" | sort | tail -1)"
cd "$ROOT"
source .venv/bin/activate
export MODEL="$PWD/model" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
caffeinate -i python -u - <<'PY'
import os,json,re,time
from pathlib import Path
from collections import Counter
from mlx_lm import load,generate
from mlx_lm.sample_utils import make_sampler
rows=[json.loads(x) for x in Path("data/test.jsonl").read_text().splitlines()]
def parse(raw):
    s=raw.split("<end_of_turn>",1)[0].strip()
    s=s.replace("**","").replace("__","")
    pattern=r"YES|NO" if os.environ["MODE"]=="causal" else r"-?\d+"
    m=re.fullmatch(r"("+pattern+r")[.!]?",s,re.I)
    if not m:
        m=re.search(r"(?:final answer|answer|therefore|thus)\s*[:,]?\s*(?:is\s+)?("+pattern+r")[.!]?\s*$",s,re.I)
    if not m:
        m=re.search(r"(?:^|\n)\s*("+pattern+r")[.!]?\s*$",s,re.I)
    return m.group(1).upper() if m else None
for phase in ("baseline","trained"):
    model,tok=load(os.environ["MODEL"],**({"adapter_path":"adapters"} if phase=="trained" else {}))
    counts=Counter()
    correct=0
    start=time.monotonic()
    with open(phase+"-v2.jsonl","w") as f:
        for i,row in enumerate(rows,1):
            expected=row["messages"][-1]["content"]
            prompt=tok.apply_chat_template(row["messages"][:-1],tokenize=False,add_generation_prompt=True)
            raw=generate(model,tok,prompt=prompt,max_tokens=1024,sampler=make_sampler(temp=0.0),verbose=False)
            answer=parse(raw)
            counts[answer or "INVALID"]+=1
            correct+=answer==expected
            f.write(json.dumps(dict(id=i,expected=expected,answer=answer,raw=raw,correct=answer==expected))+"\n")
            f.flush()
            print(phase,i,len(rows),expected,answer,correct,flush=True)
    summary=dict(correct=correct,total=len(rows),answers=dict(counts),seconds=time.monotonic()-start)
    Path(phase+"-v2-summary.json").write_text(json.dumps(summary,indent=2))
    del model,tok
PY
cat baseline-v2-summary.json trained-v2-summary.json
