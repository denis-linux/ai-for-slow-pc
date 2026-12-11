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


## Public research journal

Enable only if you intend to publish AI-generated literature analyses publicly.
Authenticate as the Linux service user using `gh auth login` and `gh auth setup-git`.
Set `RESEARCH_PUBLISH=1` in ~/research-lab/research.env and restart research-lab.
The publisher uses a dedicated checkout and commits only new Markdown reports to
research-results/ on main. Successful pushes are recorded in SQLite; failed pushes
are retried on subsequent cycles. Reports are content-addressed, not timestamp-named.
No database, raw logs or API keys are intentionally published. Generated text is
unreviewed and may contain errors; do not supply confidential data. Publication
requires GitHub write access and has not been tested on the target server.
