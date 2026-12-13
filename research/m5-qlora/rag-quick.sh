#!/bin/bash
set -euo pipefail
source "$HOME/m5-research-causal-1797159206/.venv/bin/activate"
export MODEL="$HOME/m5-qwen3-4b"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test -s "$MODEL/config.json"
ROOT="$HOME/m5-rag-test-$(date +%s)"
mkdir -p "$ROOT"
cd "$ROOT"
cat > test.py <<'PY'
import os,random,sqlite3,time,json,re
from mlx_lm import load,generate
from mlx_lm.sample_utils import make_sampler
def task(r,n,yes,style):
    ns=r.sample(range(100,999),n)
    a,b=ns[0],ns[-1]
    off=ns[1] if not yes else ns[-2]
    edges=list(zip(ns,ns[1:]))
    if yes: edges.append((ns[-3],b))
    r.shuffle(edges)
    seen={a}
    while True:
        new=seen|{v for u,v in edges if u in seen and v!=off}
        if new==seen: break
        seen=new
    assert (b in seen)==yes
    q="Rules: "+", ".join(f"N{u} activates N{v}" for u,v in edges)+f". Initially N{a} is active. N{off} is permanently disabled. Can N{b} activate?"
    return q,("YES" if yes else "NO"),"Reachable: "+", ".join("N"+str(x) for x in sorted(seen)),style
db=sqlite3.connect("examples.sqlite")
db.execute("CREATE VIRTUAL TABLE examples USING fts5(question, answer, trace, tag)")
r=random.Random(11)
for n in (4,5,6):
    for yes in (True,False):
        for _ in range(8):
            db.execute("INSERT INTO examples VALUES (?,?,?,?)",task(r,n,yes,"activation chain"))
db.commit()
r=random.Random(91)
tests=[task(r,n,y,"activation chain") for n in (4,5,7) for y in (True,False) for _ in range(2)]
r.shuffle(tests)
model,tok=load(os.environ["MODEL"])
sampler=make_sampler(temp=0.0)
results={}
with open("answers.jsonl","w") as f:
    for mode in ("base","fewshot","rag"):
        start=time.monotonic(); correct=invalid=tokens=0
        for i,(q,a,_,tag) in enumerate(tests,1):
            prefix=""
            if mode!="base":
                if mode=="rag":
                    # Retrieve using task-family words, never the expected answer.
                    rows=db.execute("SELECT question,answer,trace FROM examples WHERE examples MATCH ? ORDER BY bm25(examples),rowid LIMIT 16",("activation chain",)).fetchall()
                    rows=[next(x for x in rows if x[1]==y) for y in ("YES","NO")]
                else:
                    rows=db.execute("SELECT question,answer,trace FROM examples WHERE rowid IN (1,9) ORDER BY rowid").fetchall()
                prefix="Examples:\n"+"\n".join(x+"\n"+z+"\nAnswer: "+y for x,y,z in rows)+"\n\n"
            prompt=tok.apply_chat_template([{"role":"user","content":prefix+q+" Answer only YES or NO."}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            raw=generate(model,tok,prompt=prompt,max_tokens=12,sampler=sampler,verbose=False)
            m=re.fullmatch(r"(YES|NO)[.!]?",raw.strip(),re.I)
            pred=m.group(1).upper() if m else None
            correct+=pred==a; invalid+=pred is None
            tokens+=len(tok.encode(raw,add_special_tokens=False))
            f.write(json.dumps(dict(mode=mode,id=i,expected=a,pred=pred,raw=raw))+"\n"); f.flush()
            print(mode,i,len(tests),"expected",a,"got",repr(raw),"correct",correct,flush=True)
        results[mode]=dict(correct=correct,total=len(tests),invalid=invalid,output_tokens=tokens,seconds=round(time.monotonic()-start,2))
print(json.dumps(results,indent=2))
open("RESULT.txt","w").write(json.dumps(results,indent=2)+"\n")
PY
caffeinate -i python -u test.py 2>&1 | tee run.log
echo "RESULT: $ROOT/RESULT.txt"
