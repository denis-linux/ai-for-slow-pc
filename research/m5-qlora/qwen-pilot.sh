#!/bin/bash
set -euo pipefail
source "$HOME/m5-research-causal-1797159206/.venv/bin/activate"
export MODEL="$HOME/m5-qwen3-4b"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ROOT="$HOME/m5-qwen-pilot-$(date +%s)"
mkdir -p "$ROOT/data"
cd "$ROOT"
cat > pilot.py <<'PY'
import os,sys,json,random,time,shutil
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from collections import defaultdict
def graph(r,n):
    nodes=r.sample(range(100,999),n)
    edges=set()
    while len(edges)<n+2:
        a,b=r.sample(nodes,2)
        edges.add((a,b))
    a,b,off=r.sample(nodes,3)
    seen=set(); todo=[a]
    while todo:
        x=todo.pop()
        if x==off or x in seen: continue
        seen.add(x); todo.extend(v for u,v in edges if u==x)
    e=sorted(edges); r.shuffle(e)
    q="Directed activation rules: "+", ".join(f"N{u}->N{v}" for u,v in e)+f". Initially N{a} is active. N{off} is disabled. Can N{b} become active? A = yes, B = no. Answer A or B only."
    return q,"A" if b in seen else "B"
def dataset(seed,n,sizes):
    r=random.Random(seed); out=[]; counts={"A":0,"B":0}
    while len(out)<n:
        q,a=graph(r,r.choice(sizes))
        if counts[a]>=n//2: continue
        counts[a]+=1
        out.append({"messages":[{"role":"user","content":q},{"role":"assistant","content":a}]})
    r.shuffle(out); return out
controls=[("What is 7 + 5? A = 12, B = 13.","A"),("Which is larger? A = 3, B = 9.","B"),("Which is a mammal? A = whale, B = trout.","A"),("Which is a color? A = table, B = blue.","B"),("What is 6 times 4? A = 24, B = 20.","A"),("Which is colder? A = boiling water, B = ice.","B"),("Which is a programming language? A = Python, B = granite.","A"),("Which number is even? A = 7, B = 8.","B"),("What is the opposite of hot? A = cold, B = tall.","A"),("Which is a planet? A = spoon, B = Mars.","B"),("What is 20 minus 3? A = 17, B = 18.","A"),("Which is a fruit? A = iron, B = apple.","B")]
if sys.argv[1]=="data":
    for name,n,seed,sizes in [("train",800,17,[4,5,6,7]),("valid",80,29,[4,5,6,7]),("iid",40,37,[4,5,6,7]),("ood",40,43,[8,9,10])]:
        Path("data/"+name+".jsonl").write_text("".join(json.dumps(x)+"\n" for x in dataset(seed,n,sizes)))
    sys.exit()
phase=sys.argv[1]
kwargs={}
if phase!="base":
    dst=Path("eval-adapter"); dst.mkdir(exist_ok=True)
    shutil.copyfile("adapters/adapter_config.json",dst/"adapter_config.json")
    shutil.copyfile("adapters/"+phase,dst/"adapters.safetensors")
    kwargs["adapter_path"]=str(dst)
model,tok=load(os.environ["MODEL"],**kwargs)
# Compare next-token logits for two single-token answer labels.
ids=[]
for a in ("A","B"):
    t=tok.encode(a,add_special_tokens=False)
    assert len(t)==1,(a,t)
    ids.append(t[0])
result={}
for split in ("train_probe","iid","ood","control"):
    if split=="control":
        pairs=[(q+" Answer A or B only.",a) for q,a in controls]
    else:
        rows=[json.loads(s) for s in Path("data/"+("train" if split=="train_probe" else split)+".jsonl").read_text().splitlines()]
        if split=="train_probe": rows=rows[:40]
        pairs=[(x["messages"][0]["content"],x["messages"][1]["content"]) for x in rows]
    c=defaultdict(int); start=time.monotonic()
    for i,(q,a) in enumerate(pairs,1):
        p=tok.apply_chat_template([{"role":"user","content":q}],tokenize=True,add_generation_prompt=True,enable_thinking=False)
        logits=model(mx.array([p]))[0,-1]
        scores=logits[mx.array(ids)].tolist()
        pred="A" if scores[0]>=scores[1] else "B"
        c["correct"]+=pred==a; c["pred_"+pred]+=1; c["true_"+a]+=1
        c["correct_"+a]+=pred==a
        if i%10==0 or i==len(pairs): print(phase,split,i,len(pairs),"correct",c["correct"],flush=True)
    result[split]=dict(c,total=len(pairs),accuracy=round(c["correct"]/len(pairs),4),seconds=round(time.monotonic()-start,2))
print(json.dumps({phase:result},indent=2),flush=True)
Path(phase+".json").write_text(json.dumps(result,indent=2))
PY
echo "=== Preparing local data ==="
python pilot.py data
python -m mlx_lm lora --help > help.txt
grep -q -- '--mask-prompt' help.txt || { echo "MLX lacks --mask-prompt"; exit 1; }
echo "=== Baseline benchmark ==="
caffeinate -i python -u pilot.py base | tee base.log
caffeinate -i python -m mlx_lm lora --model "$MODEL" --train --data data --fine-tune-type lora --mask-prompt --num-layers 8 --batch-size 2 --iters 100 --learning-rate 5e-5 --max-seq-length 512 --steps-per-report 10 --steps-per-eval 50 --save-every 50 --adapter-path adapters 2>&1 | tee training.log
for i in 50 100; do
  f=$(printf '%07d_adapters.safetensors' "$i")
  caffeinate -i python -u pilot.py "$f" | tee "$f.log"
done
python - <<'PY' | tee RESULT.txt
import json
from pathlib import Path
print("phase train_probe iid ood control")
for f in [Path("base.json")]+sorted(Path(".").glob("*_adapters.safetensors.json")):
    d=json.loads(f.read_text())
    print(f.stem,*(f"{d[k]['correct']}/{d[k]['total']} A={d[k].get('pred_A',0)} B={d[k].get('pred_B',0)}" for k in ("train_probe","iid","ood","control")))
PY
echo "RESULT: $ROOT/RESULT.txt"
