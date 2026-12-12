#!/usr/bin/env python3
"""Paired GPT-OSS benchmark: direct answers versus deterministic runtime."""
import argparse, json, pathlib, random, re, time, urllib.request, sqlite3, statistics, subprocess
p=argparse.ArgumentParser()
p.add_argument("--trials",type=int,default=5)
p.add_argument("--publish",action="store_true")
a=p.parse_args()
root=pathlib.Path.home()/"neural-runtime"/str(time.time_ns());root.mkdir(parents=True)
db=sqlite3.connect(root/"memory.sqlite")
db.execute("create table facts (name text primary key, value integer)")
def ask(prompt):
    body={"model":"gpt-oss-20b","messages":[{"role":"system","content":"Return only the requested answer. Be concise."},{"role":"user","content":prompt}],"temperature":0,"max_tokens":1024,"cache_prompt":False,"chat_template_kwargs":{"reasoning_effort":"low"}}
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8089/v1/chat/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=300) as r:d=json.load(r)
    c=d["choices"][0]
    return (c["message"].get("content") or "").strip(),d.get("usage",{}),d.get("timings",{}),c.get("finish_reason")
def tasks(seed):
    r=random.Random(seed)
    nums=[r.randrange(10000,99999) for _ in range(24)]
    facts={f"ITEM{i:02}":r.randrange(100000,999999) for i in range(24)}
    key=r.choice(list(facts))
    rows=[(r.choice(["A","B","C"]),r.randrange(1,1000)) for _ in range(30)]
    text="The device uses a passive cooling system. Its power limit is "+str(r.randrange(20,90))+" watts. The warranty is two years."
    watts=int(re.search(r"(\d+) watts",text).group(1))
    return [
      ("sum","Return only the integer sum of "+json.dumps(nums),sum(nums),lambda:sum(nums)),
      ("lookup","Records: "+json.dumps(facts)+". Return only the integer value of "+key,facts[key],lambda:lookup(facts,key)),
      ("aggregate","Records [category,value]: "+json.dumps(rows)+". Return only the sum of values for category B.",sum(v for k,v in rows if k=="B"),lambda:sum(v for k,v in rows if k=="B")),
      ("semantic","Extract the power limit in watts as an integer only: "+text,watts,None),
      ("hybrid","A machine runs for 7 hours. Its power specification is: "+text+" Return only the energy in watt-hours as an integer.",watts*7,lambda:hybrid(text))]
def lookup(facts,key):
    with db:
        db.execute("delete from facts")
        db.executemany("insert into facts values (?,?)",facts.items())
    return db.execute("select value from facts where name=?",(key,)).fetchone()[0]
def hybrid(text):
    raw,u,t,f=ask("Extract only the integer power limit in watts: "+text)
    if f=="length" or not re.fullmatch(r"\d+",raw):raise ValueError("Invalid extraction")
    return int(raw)*7,u,t
results=[]
for seed in range(a.trials):
    for name,prompt,expected,fn in tasks(1000+seed):
        for mode in (["direct","runtime"] if seed%2==0 else ["runtime","direct"]):
            start=time.monotonic();u={};t={};calls=0;answer=None;error=None
            try:
                if mode=="direct" or fn is None:
                    calls=1;raw,u,t,finish=ask(prompt)
                    if finish=="length":raise ValueError("Truncated")
                    answer=int(raw) if re.fullmatch(r"-?\d+",raw) else raw
                elif name=="hybrid":
                    calls=1;answer,u,t=fn()
                else:answer=fn()
            except Exception as e:error=str(e)
            row=dict(seed=seed,task=name,mode=mode,expected=expected,answer=answer,correct=answer==expected,seconds=time.monotonic()-start,calls=calls,tokens=u.get("total_tokens",0),usage=u,timings=t,error=error)
            results.append(row)
            with (root/"history.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
            print(json.dumps(row),flush=True)
summary={}
for mode in ("direct","runtime"):
    rr=[r for r in results if r["mode"]==mode]
    summary[mode]={k:sum(r[k] for r in rr) for k in ("correct","seconds","calls","tokens")}
    summary[mode]["tasks"]=len(rr)
    summary[mode]["by_task"]={name:{k:sum(r[k] for r in rr if r["task"]==name) for k in ("correct","seconds","calls","tokens")} for name in sorted(set(r["task"] for r in rr))}
report={"summary":summary,"results":results,"limitations":"Synthetic tasks; runtime receives predefined routing and structured inputs, not arbitrary natural-language routing. Semantic extraction still uses low reasoning. No energy measurement."}
(root/"report.json").write_text(json.dumps(report,indent=2))
print(json.dumps(summary,indent=2));print(root)
if a.publish:
    import tempfile,shutil
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git","clone","--depth","1","--branch","main","https://github.com/denis-linux/ai-for-slow-pc.git",tmp],check=True)
        dest=pathlib.Path(tmp)/"neural-runtime-results"/root.name;dest.mkdir(parents=True)
        shutil.copy(root/"report.json",dest)
        for cmd in (["git","add",str(dest.relative_to(tmp))],["git","commit","-m","Neural Runtime benchmark "+root.name],["git","push","origin","main"]):subprocess.run(cmd,cwd=tmp,check=True)
