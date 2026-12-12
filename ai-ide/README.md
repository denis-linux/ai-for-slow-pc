# AI-IDE benchmark
On Ubuntu with existing GPT-OSS-20B API at 127.0.0.1:8089:
```bash
bash ai-ide/install.sh
gh auth setup-git
bash ai-ide/run.sh
```
RAW: first generation. SELF: two blind revisions. IDE: up to two revisions with clangd/GCC/test feedback, stops on pass. Shared initial generation. Four C11 tasks; small preliminary benchmark. No MCP or automatic clang-tidy fixes yet. Tests run inside Bubblewrap; fail closed if unavailable. Candidate and test share a process, so not an adversarially secure evaluator. Local logs and generated code remain under ~/ai-ide/runs; only numeric results and report are published to ai-ide-results. PUBLISH=0 disables publication. Retry a failed push with bash ai-ide/publish.sh /path/to/run. Concurrent research uses the same API and may affect timing.
