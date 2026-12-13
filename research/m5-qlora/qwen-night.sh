#!/bin/bash
set -euo pipefail
source "$HOME/m5-research-causal-1797159206/.venv/bin/activate"
export MODEL="$HOME/m5-qwen3-4b"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ROOT="$HOME/m5-qwen-night-$(date +%s)"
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
    q="Directed activation rules: "+", ".join(f"N{u}->N{v}" for u,v in e)+f". Initially N{a} is active. N{off} is disabled. Can N{b} become active? A = yes, B = no. Answer A or B first, then list reachable nodes."
    return q,("A" if b in seen else "B")+"\nReachable nodes: "+", ".join("N"+str(x) for x in sorted(seen))
def dataset(seed,n,sizes):
    r=random.Random(seed); out=[]; counts={"A":0,"B":0}
    while len(out)<n:
        q,answer=graph(r,r.choice(sizes)); a=answer[0]
        if counts[a]>=n//2: continue
        counts[a]+=1
        out.append({"messages":[{"role":"user","content":q},{"role":"assistant","content":answer}]})
    r.shuffle(out); return out
controls=[("What is 7 + 5? A = 12, B = 13.","A"),("Which is larger? A = 3, B = 9.","B"),("Which is a mammal? A = whale, B = trout.","A"),("Which is a color? A = table, B = blue.","B"),("What is 6 times 4? A = 24, B = 20.","A"),("Which is colder? A = boiling water, B = ice.","B"),("Which is a programming language? A = Python, B = granite.","A"),("Which number is even? A = 7, B = 8.","B"),("What is the opposite of hot? A = cold, B = tall.","A"),("Which is a planet? A = spoon, B = Mars.","B"),("What is 20 minus 3? A = 17, B = 18.","A"),("Which is a fruit? A = iron, B = apple.","B")]
if sys.argv[1]=="data":
    for name,n,seed,sizes in [("train",12000,17,[4,5,6,7]),("valid",80,29,[4,5,6,7]),("iid",120,37,[4,5,6,7]),("ood",120,43,[8,9,10])]:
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
        pairs=[(x["messages"][0]["content"],x["messages"][1]["content"][0]) for x in rows]
    c=defaultdict(int); start=time.monotonic()
    for i,(q,a) in enumerate(pairs,1):
        variants=[tok.apply_chat_template([{"role":"user","content":q},{"role":"assistant","content":v+"\nReachable nodes:"}],tokenize=True,add_generation_prompt=False) for v in ("A","B")]
        j=0
        while j<min(map(len,variants)) and variants[0][j]==variants[1][j]: j+=1
        assert 0<j<min(map(len,variants))
        logits=model(mx.array([variants[0][:j]]))[0,-1]
        scores=logits[mx.array([v[j] for v in variants])].tolist()
        pred="A" if scores[0]>=scores[1] else "B"
        c["correct"]+=pred==a; c["pred_"+pred]+=1; c["true_"+a]+=1
        c["correct_"+a]+=pred==a
        if i%10==0 or i==len(pairs): print(phase,split,i,len(pairs),"correct",c["correct"],flush=True)
    result[split]=dict(c,total=len(pairs),accuracy=round(c["correct"]/len(pairs),4),seconds=round(time.monotonic()-start,2))
print(json.dumps({phase:result},indent=2),flush=True)
Path(phase+".json").write_text(json.dumps(result,indent=2))
PY
echo "=== Offline preflight ==="
test -s "$MODEL/config.json"
df -h .
python -m mlx_lm lora --help > help.txt
grep -q -- '--mask-prompt' help.txt
grep -q -- '--resume-adapter-file' help.txt
python pilot.py data
python -u pilot.py base | tee base.log
cat > schedule.py <<'PY'
import subprocess,sys,time,json,os,shutil
from pathlib import Path
deadline=time.monotonic()+7*3600
base=json.load(open("base.json"))
best=base["iid"]["correct"]
best_file=None
last=None
stale=0
for stage,steps in enumerate([200,400,800,800,800,800,800,800],1):
    remaining=deadline-time.monotonic()
    if remaining<180 or shutil.disk_usage(".").free<3*1024**3: break
    args=[sys.executable,"-m","mlx_lm","lora","--model",os.environ["MODEL"],"--train","--data","data","--fine-tune-type","lora","--mask-prompt","--num-layers","8","--batch-size","2","--iters",str(steps),"--learning-rate","5e-5","--max-seq-length","512","--steps-per-report","10","--steps-per-eval","100","--save-every","100","--adapter-path","adapters"]
    if last: args+=["--resume-adapter-file",last]
    print("STAGE",stage,steps,flush=True)
    subprocess.run(args,check=True,timeout=remaining)
    name=f"stage-{stage}.safetensors"
    shutil.copyfile("adapters/adapters.safetensors","adapters/"+name)
    last="adapters/"+name
    subprocess.run([sys.executable,"-u","pilot.py",name],check=True,timeout=max(1,deadline-time.monotonic()))
    d=json.load(open(name+".json"))
    ok=d["control"]["correct"]>=base["control"]["correct"]-1 and min(d["iid"].get("correct_A",0),d["iid"].get("correct_B",0))>=15 and d["ood"]["correct"]>=base["ood"]["correct"]-3
    if ok and d["iid"]["correct"]>=best+3:
        best=d["iid"]["correct"]; best_file=last; stale=0
        Path("BEST.txt").write_text(best_file+"\n")
    else:
        stale+=1
    print("GATE",stage,ok,best,stale,flush=True)
    if stale>=2: break
print("FINISHED",best_file,best,flush=True)
PY
caffeinate -i python -u schedule.py 2>&1 | tee night.log
echo "RESULTS: $ROOT"
