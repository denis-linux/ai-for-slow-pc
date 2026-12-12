# Automated literature analysis

AI-generated, abstract-based analysis. Not experimental evidence or verified novelty.

## EdgeAgent: Orchestrating On-Device LLM inference for End-User Multi-Agent Systems on CPU-GPU Unified Memory Architectures
https://doi.org/10.1145/3845814.3850072
Model relevance score: 70/100

**1. В чём новизна?** Ранее в edge‑deployment LLM‑инференс страдал от памяти‑зависимой декодировки и конфликтов между CPU и GPU на UMA‑архитектурах. EdgeAgent вводит zero‑copy UMA‑aware tensor parallelism и асимметричные layouts, а также динамическое распределение draft‑бюджетов и асинхронный suspend‑and‑yield, что, по оценкам, повышает производительность до 1.77×. Эти методы пока не подтверждены в открытых benchmark‑ах.

**2. Как развивать дальше?** Продолжить исследование, запустив EdgeAgent на Xeon E5‑2697 v4 + RTX 3050, измерив пропускную способность GPU‑CPU памяти при 8 GB Unified Memory. Сравнить с традиционным batched‑speculative decoding, используя метрику latency per token. Реализовать простую Python‑обёртку для динамического budget‑allocation.

**3. Практическое применение** EdgeAgent может применяться в мобильных IoT‑устройствах, где LLM‑инференс должен работать в реальном времени без облака, снижая задержки и энергопотребление. Это открывает возможности для автономных чат‑ботов и локальных ассистентов, но пока не доказано на массовом оборудовании.
