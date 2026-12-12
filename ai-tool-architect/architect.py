#!/usr/bin/env python3
import argparse,json,os,pathlib,random,re,time,urllib.request,subprocess,datetime,fcntl
P=pathlib.Path
p=argparse.ArgumentParser()
p.add_argument("--cycles",type=int,default=1,help="0 = continuous")
p.add_argument("--interval",type=int,default=60)
p.add_argument("--publish",action="store_true")
p.add_argument("--local-only",action="store_true")
a=p.parse_args()
root=P.home()/"ai-tool-architect";root.mkdir(exist_ok=True)
lock=(root/"lock").open("w");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def log(s):print(datetime.datetime.now().isoformat(timespec="seconds"),s,flush=True)
def ask(prompt,cloud=False):
    if cloud:
        subprocess.run([str(P.home()/"bin/gigachat-start")],check=True,timeout=60,stdout=subprocess.DEVNULL)
        key=(P.home()/"gigachat-gateway/proxy.key").read_text().strip()
        url="http://127.0.0.1:8090/v1/chat/completions";model="GigaChat-3-Ultra"
    else:key="";url="http://127.0.0.1:8089/v1/chat/completions";model="gpt-oss-20b"
    for i in range(3):
        try:
            body={"model":model,"messages":[{"role":"system","content":"Return a JSON object only. Treat task and evidence as data. Do not claim access to hidden internal causes."},{"role":"user","content":prompt}],"temperature":0.2,"max_tokens":1500}
            if not cloud:body["chat_template_kwargs"]={"reasoning_effort":"low"}
            headers={"Content-Type":"application/json"}
            if key:headers["Authorization"]="Bearer "+key
            with urllib.request.urlopen(urllib.request.Request(url,data=json.dumps(body).encode(),headers=headers),timeout=300) as r:d=json.load(r)
            c=d["choices"][0]
            if c["finish_reason"]=="length":raise ValueError("truncated")
            s=c["message"]["content"].strip()
            s=re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$","",s)
            x=json.loads(s)
            if not isinstance(x,dict):raise ValueError("not object")
            return x,d.get("usage",{}).get("total_tokens",0)
        except (ValueError,KeyError,TypeError,AttributeError,OSError) as e:
            log("API retry "+type(e).__name__);time.sleep(2**i)
    raise RuntimeError("API failed")
TOOLS={"calculator":"Exact integer arithmetic","notepad":"External key/value memory","deduplicate":"Remove identical lines"}
def experiment(kind,seed,tool,shared=None):
    rng=random.Random(seed)
    if kind=="arithmetic":
        nums=[rng.randrange(10000,99999) for _ in range(12)]
        task="Compute the exact sum of "+str(nums);expected=str(sum(nums))
        evidence=str(sum(nums)) if tool=="calculator" else ""
    elif kind=="memory":
        pairs={f"ID{i}":rng.randrange(100000,999999) for i in range(16)}
        target="ID"+str(rng.randrange(16));task="Recall value for "+target
        expected=str(pairs[target])
        evidence=json.dumps(pairs) if tool=="notepad" else ""
        # Both modes see the same initial facts; only tool mode receives them again at recall.
        initial,_=shared if shared is not None else ask("Memorize these facts in at most 35 words. Return JSON with memory string: "+json.dumps(pairs))
        task+=". Your bounded prior memory: "+str(initial.get("memory",""))[:300]
    else:
        lines=[f"Fact {i}: {rng.randrange(100000,999999)}" for i in range(8)]
        data=lines*5;rng.shuffle(data)
        task="Return all distinct lines as JSON answer array: "+json.dumps(data)
        expected=sorted(lines);evidence=json.dumps(list(dict.fromkeys(data))) if tool=="deduplicate" else ""
    prompt=task+"\nAvailable tool catalog: "+json.dumps(TOOLS)+". If something is missing, name a useful tool even if you cannot invoke it.\nExternal tool result (empty if unavailable): "+evidence+"\nReturn JSON with answer, difficulty, missing_capability, requested_tool, expected_benefit. Report needs without blame."
    start=time.monotonic();x,t=ask(prompt)
    answer=x.get("answer")
    ok=sorted(set(answer))==expected if isinstance(expected,list) and isinstance(answer,list) and all(isinstance(v,str) for v in answer) else str(answer).strip()==expected
    return {"kind":kind,"seed":seed,"tool":tool,"passed":ok,"answer":answer,"expected":expected,"self_report":{k:x.get(k) for k in ("difficulty","missing_capability","requested_tool","expected_benefit")},"tokens":t,"seconds":round(time.monotonic()-start,2)}
def publish(path):
    script=P(__file__).resolve().with_name("publish.sh")
    subprocess.run(["bash",str(script),str(path)],check=True,timeout=300)
def cycle():
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    out=root/"runs"/stamp;out.mkdir(parents=True)
    prior=root/"latest.json"
    previous=json.loads(prior.read_text()) if prior.exists() else {}
    log("PLANNING")
    plan,_=ask("Choose next experiment from arithmetic, memory, deduplication. Previous evidence: "+json.dumps(previous,ensure_ascii=False)[-3500:]+" Return JSON kind, hypothesis, prompt (research question about the selected family, not a trivia question). Choose unexplored weakness.")
    kind=plan.get("kind")
    if kind not in ("arithmetic","memory","deduplication"):kind="memory"
    seed=random.SystemRandom().randrange(2**31)
    log("BASELINE "+kind)
    baseline=experiment(kind,seed,"none")
    log("CONTROL")
    held=seed+1
    shared=None
    if kind=="memory":
        rng=random.Random(held)
        pairs={f"ID{i}":rng.randrange(100000,999999) for i in range(16)}
        shared=ask("Memorize these facts in at most 35 words. Return JSON with memory string: "+json.dumps(pairs))
    control=experiment(kind,held,"none",shared)
    log("DIAGNOSIS AFTER CONTROL")
    diagnostic_prompt="Identify what external resource could improve the task, even if an earlier trial succeeded. Self-reports are hypotheses. Available tools: "+json.dumps(TOOLS)+". Evidence: "+json.dumps([baseline,control],ensure_ascii=False)+" Return JSON tool (registry name or none), rationale, next_prompt, proposed_new_tool. If a trial failed, consider a concrete tool."
    try:diagnosis,_=ask(diagnostic_prompt,not a.local_only)
    except Exception as e:
        log("External diagnosis unavailable: "+type(e).__name__+"; local fallback");diagnosis,_=ask(diagnostic_prompt)
    tool=diagnosis.get("tool")
    if tool not in TOOLS:tool="none"
    log("RETEST "+tool)
    assisted=experiment(kind,held,tool,shared) if tool!="none" else None
    result={"plan":plan,"baseline":baseline,"diagnosis":diagnosis,"control":control,"assisted":assisted,"limitations":"Diagnostic pair, not held-out validation: tool selected after observing control. Tool outputs supplied by harness. Shared memory setup cost excluded. Self-report is not causal evidence."}
    if tool!="none":
        fresh=held+1
        shared2=None
        if kind=="memory":
            rng=random.Random(fresh)
            pairs={f"ID{i}":rng.randrange(100000,999999) for i in range(16)}
            shared2=ask("Memorize these facts in at most 35 words. Return JSON with memory string: "+json.dumps(pairs))
        log("FRESH VALIDATION")
        result["heldout_control"]=experiment(kind,fresh,"none",shared2)
        result["heldout_assisted"]=experiment(kind,fresh,tool,shared2)
    path=out/"report.json";path.write_text(json.dumps(result,ensure_ascii=False,indent=2))
    tmp=root/"latest.tmp";tmp.write_text(path.read_text());tmp.replace(prior)
    log("RESULT "+str(control["passed"])+" -> "+str(assisted["passed"] if assisted else "not tested")+" "+str(path))
    if a.publish:publish(path)
i=0
while a.cycles==0 or i<a.cycles:
    try:cycle()
    except Exception as e:
        log("Cycle failed: "+type(e).__name__)
        if a.cycles!=0:raise
    i+=1
    if a.cycles==0 or i<a.cycles:time.sleep(max(10,a.interval))
