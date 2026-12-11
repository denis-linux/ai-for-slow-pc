# Autonomous Research Lab

Continuous local literature discovery and hypothesis generation using GPT-OSS-20B.
Sources: arXiv, Hugging Face Daily Papers, OpenAlex. Python standard library only.
Default local API: http://127.0.0.1:8089/v1/chat/completions.

## Install / update

```bash
cd /mnt/fast/ai-for-slow-pc
git pull --ff-only
bash research-lab/install.sh
```

Existing ~/research-lab/research.db is preserved. The report is created at startup and updated after each successful analysis.

```bash
journalctl -u research-lab -f
cat ~/research-lab/reports/latest.md
systemctl status research-lab
sudo systemctl stop research-lab
sudo systemctl start research-lab
```

Optional local ~/research-lab/research.env settings: RESEARCH_INTERVAL=1800, RESEARCH_API, OPENALEX_API_KEY. Keep keys out of Git. OpenAlex may require a key. The service starts at boot; the GPT API must be available separately.

## Scope / limitations

This version analyzes abstracts, not full papers. Scores are model estimates, not scientific validation. Hypotheses and experiment plans are not executed. Cross-source deduplication is partial. Failed papers remain pending. AI Paper Digest integration, independent experimental validation and GigaCode MCP are planned, not implemented. Live server testing remains necessary.

## Русский

Лаборатория круглосуточно ищет статьи, оценивает их применимость к экономичным архитектурам ИИ, CPU-инференсу и автономным агентам, сохраняет гипотезы в SQLite и обновляет Markdown-отчёт. База сохраняется при перезагрузке и обновлении. Интервал между циклами — 30 минут. Установка и управление — командами выше. Научная новизна не подтверждается автоматически.
