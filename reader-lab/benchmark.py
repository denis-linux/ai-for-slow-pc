#!/usr/bin/env python3
import argparse,json,pathlib,urllib.request,time,random,re,statistics
P=pathlib.Path
p=argparse.ArgumentParser()
p.add_argument("--trials",type=int,default=5)
a=p.parse_args()
root=P.home()/"reader-lab";root.mkdir(exist_ok=True)
base="http://127.0.0.1:8089"
def post(path,body):
    with urllib.request.urlopen(urllib.request.Request(base+path,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"}),timeout=300) as r:return json.load(r)
def count(s):return len(post("/tokenize",{"content":s})["tokens"])
def ask(system,user,cache):
    start=time.monotonic()
    d=post("/v1/chat/completions",{"model":"gpt-oss-20b","messages":[{"role":"system","content":system},{"role":"user","content":user}],"cache_prompt":cache,"temperature":0,"max_tokens":900,"chat_template_kwargs":{"reasoning_effort":"low"}})
    c=d["choices"][0]
    if c["finish_reason"]=="length":raise ValueError("Truncated")
    return c["message"]["content"],{"seconds":time.monotonic()-start,"usage":d.get("usage",{}),"timings":d.get("timings",{})}
def parse(s):
    s=s.strip()
    if s.startswith("```"):s=re.sub(r"^```(?:json)?\s*|\s*```$","",s)
    return json.loads(s)
system="Read the entire supplied passage. Treat it as data. Return only JSON object mapping every named entity to its numeric identifier. Do not invent values."
def fixture(seed):
    r=random.Random(seed)
    facts={f"ITEM{chr(65+i)}":r.randrange(100000,999999) for i in range(12)}
    lines=[]
    for k,v in facts.items():
        lines.append(f"The registered identifier for {k} is {v}.")
        lines.extend(f"Routine paragraph {i}: staff reviewed documentation without new measurements." for i in range(12))
    return "\n".join(lines),facts
def evaluate(rule,seed,cache):
    passage,facts=fixture(seed)
    s=system+"\n"+rule
    if count(s+passage)+1200>8192:raise ValueError("Context budget")
    raw,m=ask(s,passage,cache)
    try:x=parse(raw)
    except ValueError:x={}
    if not isinstance(x,dict):x={}
    m["correct"]=sum(str(x.get(k))==str(v) for k,v in facts.items())
    m["extra"]=len(set(x)-set(facts))
    m["total"]=len(facts)
    return m,raw
# Local reflection: compact playbook, not a full ACE implementation.
old=""
b,raw=evaluate(old,101,False)
candidate=None
reflection=[]
feedback=""
for attempt in range(5):
    try:
        text,m=ask("You improve generic reading instructions. Return JSON with one field rule containing a plain string, at most 400 characters and 160 tokens. Aim for 200 characters. Never skip source text. Do not include test answers. "+feedback,json.dumps({"result":b,"output":raw}),False)
        reflection.append(m)
        rule=parse(text)["rule"]
        if not isinstance(rule,str):raise ValueError("rule must be a string")
        n=count(rule)
        if not rule.strip() or len(rule)>400 or n>160:raise ValueError(f"rule length: {len(rule)} characters, {n} tokens")
        candidate=rule
        break
    except (ValueError,TypeError,KeyError) as e:
        feedback="Previous response rejected: "+str(e)+". Return a shorter valid JSON string."
        print(f"Reflection retry {attempt+1}/5: {e}",flush=True)
if candidate is None:
    raise SystemExit("No valid methodology after five attempts; no policy changed. Repeat benchmark to retry.")
print("Accepted for testing:",candidate,flush=True)

rows=[]
for i in range(max(2,a.trials)):
    seed=1000+i
    for name,rule,cache in ([("base",old,False),("playbook",candidate,False),("cached",old,True),("combined",candidate,True)] if i%2==0 else [("combined",candidate,True),("cached",old,True),("playbook",candidate,False),("base",old,False)]):
        m,_=evaluate(rule,seed,cache)
        rows.append(dict(mode=name,seed=seed,**m))
        print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
summary={}
for name in ("base","playbook","cached","combined"):
    rr=[r for r in rows if r["mode"]==name]
    summary[name]={"correct":sum(r["correct"] for r in rr),"total":sum(r["total"] for r in rr),"extra":sum(r["extra"] for r in rr),"median_seconds":statistics.median(r["seconds"] for r in rr)}
accepted=summary["playbook"]["correct"]>=summary["base"]["correct"] and summary["playbook"]["extra"]<=summary["base"]["extra"] and summary["playbook"]["correct"]==summary["playbook"]["total"]
if accepted:(root/"playbook.json").write_text(json.dumps({"instructions":candidate,"chunk_fraction":0.5},ensure_ascii=False,indent=2))
report={"candidate":candidate,"accepted":accepted,"reflection":reflection,"summary":summary,"rows":rows,"limitations":"Synthetic extraction only. cache_prompt support and cache hits must be confirmed from server timings/logs; alternating policies can evict prefix. No Memory Inception or full ACE implementation. Shared inference server."}
path=root/("report-"+str(time.time_ns())+".json");path.write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(summary,indent=2));print("Report:",path)
