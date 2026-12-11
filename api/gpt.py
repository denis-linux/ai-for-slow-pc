#!/usr/bin/env python3
import json, os, sys, time, urllib.request, subprocess
from pathlib import Path

def main():
    question = " ".join(sys.argv[1:]) if len(sys.argv)>1 else (sys.stdin.read().strip() if not sys.stdin.isatty() else "")
    if not question:
        sys.exit('Usage: gpt "question" or pipe text to gpt')
    effort = os.getenv("EFFORT", "low")
    if effort not in ("low", "medium", "high"):
        sys.exit("EFFORT must be low, medium or high")
    subprocess.run(["bash", str(Path(__file__).resolve().with_name("start.sh"))], check=True)
    payload = {"model":"gpt-oss-20b","messages":[{"role":"system","content":"Answer in the user's language. Be accurate and concise. Prefer direct answers and practical verification. Do not invent facts."},{"role":"user","content":question}],"chat_template_kwargs":{"reasoning_effort":effort},"temperature":0.6,"max_tokens":int(os.getenv("TOKENS","4096")),"stream":True}
    req = urllib.request.Request("http://127.0.0.1:"+os.getenv("GPT_PORT","8089")+"/v1/chat/completions",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    start=time.monotonic()
    phase=None
    done=False
    truncated=False
    has_answer=False
    print("[Processing...]",file=sys.stderr,flush=True)
    with urllib.request.urlopen(req,timeout=600) as response:
        for raw in response:
            line=raw.decode().strip()
            if not line.startswith("data:"): continue
            data=line[5:].strip()
            if data=="[DONE]":
                done=True
                break
            obj=json.loads(data)
            if obj.get("error"): raise RuntimeError(obj["error"])
            for choice in obj.get("choices",[]):
                delta=choice.get("delta",{})
                reasoning=delta.get("reasoning_content") or delta.get("reasoning") or ""
                content=delta.get("content") or ""
                if reasoning:
                    if phase!="thinking" and os.getenv("THINK","0")=="1": print("\n[Thinking]",file=sys.stderr,flush=True)
                    phase="thinking"
                    if os.getenv("THINK","0")=="1": print(reasoning,end="",file=sys.stderr,flush=True)
                if content:
                    has_answer=True
                    if phase!="answer": print("\n[Answer]",file=sys.stderr,flush=True)
                    phase="answer"
                    print(content,end="",flush=True)
                if choice.get("finish_reason")=="length":
                    truncated=True
                    print("\n[Token limit reached]",file=sys.stderr)
    print()
    print(f"[Total: {time.monotonic()-start:.2f} sec]",file=sys.stderr)
    if not done: raise RuntimeError("Stream ended without completion marker")
    if truncated or not has_answer: raise RuntimeError("Incomplete answer; reduce EFFORT or increase TOKENS within server context")

if __name__=="__main__":
    try: main()
    except (Exception, KeyboardInterrupt) as e:
        print(f"Error: {e}",file=sys.stderr)
        sys.exit(1)
