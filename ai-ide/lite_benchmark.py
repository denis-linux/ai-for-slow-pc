#!/usr/bin/env python3
import os,json,time,subprocess,tempfile,pathlib,urllib.request,re
from datetime import datetime,timezone
P=pathlib.Path
ROOT=P(os.environ.get("BENCH_RUN",str(P.home()/"lite-ide"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))))
ROOT.mkdir(parents=True,exist_ok=True)
API="http://127.0.0.1:8090/v1/chat/completions"
MODEL=os.environ.get("LITE_MODEL","GigaChat-2")
KEY=(P.home()/"gigachat-gateway/proxy.key").read_text().strip()
subprocess.run([str(P.home()/"bin/gigachat-start")],check=True)
TASKS=[
("dot","Implement double dot(const float *a,const float *b,size_t n) using AVX2, unaligned inputs, arbitrary tails, double precision accumulation.",'''#include <stddef.h>
#include <math.h>
double dot(const float*,const float*,size_t);
int main(void){float a[260],b[260];for(int i=0;i<260;i++){a[i]=(i%17-8)*.25f;b[i]=(i%11-5)*.125f;}for(int n=0;n<257;n++){double s=0;for(int i=0;i<n;i++)s+=(double)a[i+1]*b[i+2];double v=dot(a+1,b+2,n);if(!isfinite(v)||fabs(v-s)>1e-6)return 1;}return 0;}'''),
("parse","Implement int parse(const char *s,int *out). Only optional sign and ASCII digits. Return 1 on success, 0 on invalid or int overflow; leave out unchanged on failure.",'''#include <limits.h>
int parse(const char*,int*);
int main(void){const char *s[]={"0","+12","-2147483648","2147483647","2147483648","-2147483649","","+"," 1","1x","--1","00012"};int ok[]={1,1,1,1,0,0,0,0,0,0,0,1};int val[]={0,12,INT_MIN,INT_MAX,0,0,0,0,0,0,0,12};for(int i=0;i<12;i++){int v=42;if(parse(s[i],&v)!=ok[i]||v!=(ok[i]?val[i]:42))return 1;}return 0;}'''),
("unique","Implement size_t unique(int *a,size_t n): remove duplicates in place preserving first occurrence, return new length; handle NULL with n=0.",'''#include <stddef.h>
size_t unique(int*,size_t);
int main(void){if(unique(0,0)!=0)return 1;for(int n=1;n<100;n++){int a[100],b[100];size_t k=0;for(int i=0;i<n;i++){a[i]=(i*17+n)%23-11;int seen=0;for(size_t j=0;j<k;j++)if(b[j]==a[i])seen=1;if(!seen)b[k++]=a[i];}if(unique(a,n)!=k)return 1;for(size_t j=0;j<k;j++)if(a[j]!=b[j])return 1;}return 0;}'''),
("lower","Implement size_t lower(const int *a,size_t n,int x), binary search for first index with value >= x or n. Handle empty arrays and extreme integers.",'''#include <stddef.h>
#include <limits.h>
size_t lower(const int*,size_t,int);
int main(void){int a[]={INT_MIN,-3,-3,0,1,1,1,8,INT_MAX};if(lower(0,0,1)!=0)return 1;for(int n=1;n<=9;n++){for(int x=-10;x<=10;x++){size_t k=0;while(k<(size_t)n&&a[k]<x)k++;if(lower(a,n,x)!=k)return 1;}if(lower(a,n,INT_MIN)!=0||lower(a,n,INT_MAX)!=(size_t)(n==9?8:n))return 1;}return 0;}''')]
def ask(prompt):
    body=dict(model=MODEL,messages=[dict(role="system",content="Return only complete C11 source in one fenced c block, no main."),dict(role="user",content=prompt)],temperature=.2,max_tokens=2048)
    with urllib.request.urlopen(urllib.request.Request(API,data=json.dumps(body).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+KEY}),timeout=300) as r:d=json.load(r)
    s=d["choices"][0]["message"].get("content") or ""
    m=re.search(r"```(?:c|C)?\s*\n(.*?)```",s,re.S)
    return (m.group(1) if m else s),d.get("usage",{}).get("total_tokens",0)
def run(w,args):
    cmd=["bwrap","--unshare-all","--die-with-parent","--new-session","--clearenv","--setenv","PATH","/usr/bin:/bin","--setenv","HOME","/tmp","--ro-bind","/usr","/usr","--proc","/proc","--dev","/dev","--tmpfs","/tmp"]
    for p in ["/lib","/lib64","/bin","/etc/ld.so.cache"]:
        if P(p).exists():cmd+=["--ro-bind",p,p]
    cmd+=["--bind",str(w),"/work","--chdir","/work","--","prlimit","--cpu=15","--as=2147483648","--fsize=1048576","--nproc=64","--"]+args
    try:
        with tempfile.TemporaryFile() as f:
            r=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=25);f.seek(0);return r.returncode,f.read(8000).decode(errors="replace")
    except subprocess.TimeoutExpired:return 124,"Timeout"
def check(w,code,test,ide):
    (w/"solution.c").write_text(code);(w/"test.c").write_text(test)
    flags=["-std=c11","-march=broadwell","-Wall","-Wextra","-Werror","-O2"]
    diag=""
    if ide:
        (w/"compile_flags.txt").write_text("\n".join(flags)+"\n")
        _,diag=run(w,["clangd","--check=/work/solution.c","--log=error"])
    rc,out=run(w,["gcc",*flags,"solution.c","test.c","-lm","-o","test"])
    if rc:return False,diag+"\nCompiler:\n"+out
    rc,out=run(w,["./test"])
    return rc==0,diag+"\nTest exit="+str(rc)+"\n"+out
with tempfile.TemporaryDirectory() as d:
    rc,out=run(P(d),["/usr/bin/true"])
    if rc:raise SystemExit("Sandbox unavailable: "+out)
results=[]
for name,task,test in TASKS:
    print("TASK",name,flush=True)
    start=time.monotonic();base,tokens=ask(task);base_time=time.monotonic()-start
    for mode in ["RAW","SELF","IDE"]:
        w=ROOT/(name+"-"+mode);w.mkdir();code=base;used=tokens;start=time.monotonic()
        for i in range(1 if mode=="RAW" else 3):
            (w/f"attempt-{i+1}.c").write_text(code)
            ok,diag=check(w,code,test,mode=="IDE")
            (w/f"diagnostic-{i+1}.txt").write_text(diag)
            print(mode,i+1,"PASS" if ok else "FAIL",flush=True)
            if i==(0 if mode=="RAW" else 2) or ok:break
            prompt=task+"\nReview and improve this implementation:\n"+code
            if mode=="IDE":prompt+="\nActual diagnostics:\n"+diag[-5000:]
            code,t=ask(prompt);used+=t
        results.append(dict(task=name,mode=mode,passed=ok,attempts=i+1,tokens=used,seconds=round(base_time+time.monotonic()-start,2)))
        (ROOT/"results.json").write_text(json.dumps(results,indent=2))
lines=["# AI-IDE benchmark","",datetime.now(timezone.utc).isoformat(),"","GigaChat Lite (requested model: "+MODEL+"); shared initial generation; four C11 tasks. Both repair arms stop on passing tests. Preliminary test, not a proof of general improvement.","","| Mode | Passed | Seconds | Tokens |","|---|---:|---:|---:|"]
for mode in ["RAW","SELF","IDE"]:
    rows=[r for r in results if r["mode"]==mode]
    lines.append(f"| {mode} | {sum(r['passed'] for r in rows)}/{len(rows)} | {sum(r['seconds'] for r in rows):.2f} | {sum(r['tokens'] for r in rows)} |")
report="\n".join(lines)+"\n"
(ROOT/"report.md").write_text(report)
print(report,flush=True)
print("Results:",ROOT,flush=True)
