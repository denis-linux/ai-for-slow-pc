#!/bin/bash
set -euo pipefail
MODE="${1:-causal}"
case "$MODE" in causal|logic) ;; *) echo "Use causal or logic"; exit 1;; esac
test "$(uname -m)" = arm64
ROOT="$HOME/m5-research-$MODE-$(date +%s)"
mkdir -p "$ROOT/data"
cd "$ROOT"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install mlx-lm
export MODE
export MODEL="${MODEL:-mlx-community/gemma-3-1b-it-4bit}"
cat > experiment.py <<'PY'
import os,json,random,re,sys,time
from pathlib import Path
mode=os.environ["MODE"]
def dataset(n,seed,test):
    r=random.Random(seed)
    rows=[]
    for i in range(n):
        if mode=="causal":
            nodes=["N"+str(x) for x in r.sample(range(1000,9999),r.randint(7,9) if test else r.randint(4,6))]
            edges=list(zip(nodes,nodes[1:]))
            disabled=r.choice(nodes[1:-1])
            if i%2==0:
                edges.append((nodes[0],nodes[-1]))
            r.shuffle(edges)
            seen=set(); queue=[nodes[0]]
            while queue:
                x=queue.pop()
                if x==disabled or x in seen: continue
                seen.add(x)
                queue.extend(b for a,b in edges if a==x)
            answer="YES" if nodes[-1] in seen else "NO"
            prompt="Rules: "+"; ".join(f"{a} activates {b}" for a,b in edges)+f". Initially only {nodes[0]} is active. Any active predecessor is sufficient. {disabled} is permanently disabled and cannot activate or be activated. Will {nodes[-1]} become active? Answer only YES or NO."
        else:
            x,a,b,c=r.randint(1,30),r.randint(1,5),r.randint(1,10),r.randint(1,5)
            answer=str((x*a+b)*c)
            prompt=(f"A machine starts with {x}, multiplies by {a}, adds {b}, then multiplies by {c}." if test else f"F(x)=x*{a}+{b}; G(x)=x*{c}. Compute G(F({x})).")+" Return only the final integer."
        rows.append({"messages":[{"role":"user","content":prompt},{"role":"assistant","content":answer}]})
    return rows
if sys.argv[1]=="data":
    for split,n,seed in [("train",1000,12001),("valid",100,22002),("test",120,33003)]:
        Path(f"data/{split}.jsonl").write_text("".join(json.dumps(x)+"\n" for x in dataset(n,seed,split=="test")))
else:
    from mlx_lm import load,generate
    from mlx_lm.sample_utils import make_sampler
    phase=sys.argv[1]
    model,tok=load(os.environ["MODEL"],**({"adapter_path":"adapters"} if phase=="trained" else {}))
    rows=[json.loads(x) for x in Path("data/test.jsonl").read_text().splitlines()]
    correct=invalid=0
    start=time.monotonic()
    with open(phase+".jsonl","w") as f:
        for i,row in enumerate(rows,1):
            expected=row["messages"][-1]["content"]
            prompt=tok.apply_chat_template(row["messages"][:-1],tokenize=False,add_generation_prompt=True)
            raw=generate(model,tok,prompt=prompt,max_tokens=64,sampler=make_sampler(temp=0.0),verbose=False)
            m=re.fullmatch(r"(YES|NO)[.!]?" if mode=="causal" else r"(-?\d+)[.]?",raw.strip(),re.I)
            answer=m.group(1).upper() if m else None
            correct+=answer==expected
            invalid+=answer is None
            f.write(json.dumps(dict(id=i,expected=expected,answer=answer,raw=raw,correct=answer==expected))+"\n"); f.flush()
            print(phase,i,len(rows),expected,answer,correct,flush=True)
    Path(phase+"-summary.json").write_text(json.dumps(dict(correct=correct,total=len(rows),invalid=invalid,seconds=time.monotonic()-start),indent=2))
PY
python experiment.py data
python -m mlx_lm.lora --help > training-help.txt
caffeinate -i python -u experiment.py baseline 2>&1 | tee baseline.log
caffeinate -i python -m mlx_lm.lora --model "$MODEL" --train --data "$ROOT/data" --fine-tune-type lora --num-layers 8 --batch-size 4 --iters 500 --learning-rate 1e-4 --max-seq-length 512 --steps-per-report 10 --steps-per-eval 50 --save-every 100 --adapter-path "$ROOT/adapters" 2>&1 | tee training.log
caffeinate -i python -u experiment.py trained 2>&1 | tee trained.log
python - <<'PY' | tee comparison.txt
import json
a=json.load(open("baseline-summary.json")); b=json.load(open("trained-summary.json"))
print("BASELINE",a)
print("TRAINED",b)
print("DELTA PP",100*(b["correct"]/b["total"]-a["correct"]/a["total"]))
PY
python -m pip freeze > requirements.txt
printf '%s\n' "$MODEL" > model.txt
tar -czf "$ROOT-results.tar.gz" adapters data experiment.py *.json *.jsonl *.log *.txt
echo "RESULTS: $ROOT-results.tar.gz"
