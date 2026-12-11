#!/usr/bin/env python3
"""One-shot OpenCode runner. stdout: final JSON result; stderr: progress."""
import json, os, signal, subprocess, sys, threading
from pathlib import Path

def main():
    args = sys.argv[1:]
    if args and args[0] == "run":
        args.pop(0)
    task = " ".join(args).strip() if args else (sys.stdin.read().strip() if not sys.stdin.isatty() else "")
    if not task:
        print('Usage: gpt-agent "task" (or pipe task on stdin)', file=sys.stderr)
        return 2
    limit = int(os.getenv("AGENT_TIMEOUT", "900"))
    if limit <= 0:
        return 2
    subprocess.run(["gpt-start"], stdin=subprocess.DEVNULL, stdout=sys.stderr, check=True, timeout=1800)
    prompt = """Execute the task autonomously using tools. Do not ask follow-up questions.
Verify actual results with appropriate tests or commands. If a check fails, inspect the error,
fix the cause and retry, at most three repair attempts. Do not invent test results.
If blocked or unable to verify, report failure. Stop after completion or failure.
End your final response with exactly one standalone line: AGENT_RESULT: SUCCESS
or AGENT_RESULT: FAILURE. Never put this marker in tool calls or interim summaries.

TASK:
""" + task
    env = dict(os.environ, OPENCODE_DISABLE_AUTOCOMPACT="true")
    p = subprocess.Popen(["opencode", "run", "-m", "gpt-oss/custom", "--format", "json", prompt],
                         stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
                         start_new_session=True, env=env)
    expired = threading.Event()
    def stop():
        expired.set()
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    timer = threading.Timer(limit, stop)
    timer.start()
    final = []
    error = False
    marker = None
    verbose = os.getenv("AGENT_VERBOSE") == "1"
    try:
        for line in p.stdout:
            if verbose:
                print(line, end="", file=sys.stderr, flush=True)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "text":
                part = event.get("part", {})
                if part.get("synthetic"):
                    continue
                msg = part.get("text", "")
                final.append(msg)
                lines = msg.strip().splitlines()
                if lines and lines[-1] in ("AGENT_RESULT: SUCCESS", "AGENT_RESULT: FAILURE"):
                    marker = lines[-1]
                    # Explicit terminal response: do not let the harness restart the turn.
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    break
            elif event.get("type") == "tool_use":
                part = event.get("part", {})
                state = part.get("state", {})
                print(f"[{part.get('tool', 'tool')}] {state.get('status', '')}", file=sys.stderr, flush=True)
            elif event.get("type") == "error":
                error = True
        rc = p.wait()
    except KeyboardInterrupt:
        stop()
        p.wait()
        return 130
    finally:
        timer.cancel()
    last = "\n".join(final).strip().splitlines()
    status = 124 if expired.is_set() else (1 if error or marker != "AGENT_RESULT: SUCCESS" else 0)
    print(json.dumps({"type":"agent_result","exit_code":status,"status":"success" if status==0 else "timeout" if status==124 else "failed_or_unverified","answer":"\n".join(final).strip().removesuffix(marker or "").strip()}), flush=True)
    return status

if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        print(json.dumps({"type":"agent_result","exit_code":1,"error":str(e)}), flush=True)
        sys.exit(1)
