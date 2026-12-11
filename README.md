# ai-for-slow-pc

[English](#installation-from-scratch--xeon--rtx-3050) | [Русский](#русская-версия)

**Run capable open-weight LLMs on older hardware — CPU-only and CPU + small GPU.**

A growing collection of reproducible inference profiles and installation scripts. First tested target: a 2016-era Intel Xeon server with an 8 GiB NVIDIA GPU. The project is not a new model and does not train or modify GPT-OSS weights; it builds [llama.cpp](https://github.com/ggml-org/llama.cpp) and runs published models efficiently.

## Installation from scratch — Xeon + RTX 3050

### 1. Prepare Ubuntu/Debian Linux x86_64

Install a compatible NVIDIA driver using your distribution's instructions if one is not already installed, reboot if required, and verify:

```bash
nvidia-smi
sudo apt update
sudo apt install -y git nvidia-cuda-toolkit
nvcc --version
```

If the distribution toolkit is incompatible with llama.cpp, use the [official NVIDIA CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/). Do not replace a working driver unnecessarily.

### 2. Download, build and launch

Use a writable installation directory on a disk with sufficient free space (allow at least 30 GB for weights and builds). The following commands work without a pre-existing `/mnt/fast` mount:

```bash
git clone https://github.com/denis-linux/ai-for-slow-pc.git
cd ai-for-slow-pc
export AI_ROOT="$HOME/xeon-ai"
bash install.sh
bash run.sh xeon-rtx3050-gpt-oss20b
```

The runner fetches the GPT-OSS-20B GGUF from Hugging Face on first use, unless `MODEL_FILE` points to an existing local GGUF. Model download requires network access. Installation compiles llama.cpp; it **does not reinstall the NVIDIA driver**.

For CPU-only setup without CUDA (install Git and clone this repository first as above):

```bash
export AI_ROOT="$HOME/xeon-ai"
BUILD_CUDA=0 bash install.sh
bash run.sh xeon-cpu-gpt-oss20b
```

For an already prepared machine, skip reinstalling packages and CPU compilation:

```bash
INSTALL_PACKAGES=0 BUILD_CPU=0 bash install.sh
```

## Tested reference system

| Hardware | Specification |
|---|---|
| CPU | Intel Xeon E5-2697 v4, Broadwell-EP (2016) |
| CPU topology | 18 cores / 36 threads |
| ISA | AVX2, FMA3, F16C, BMI1/BMI2 (no AVX-512, AMX or VNNI) |
| Cache | 45 MiB L3 |
| Memory | 64 GB DDR4 RAM |
| GPU | NVIDIA GeForce RTX 3050, 8 GiB VRAM, compute capability 8.6 |
| Driver observed | 580.159.03 |
| CUDA | Driver reports runtime compatibility up to CUDA 13.0; CUDA Toolkit `nvcc` required separately for builds |
| OS | Linux, SSH/headless operation supported |
| Inference backend | llama.cpp, CUDA + Broadwell-tuned CPU code |

The observed hardware is an **older workstation/server-class host**, not a requirement for every future profile. Build scripts assume a CPU implementing AVX2.

## Measured results on the reference system

**Model:** `ggml-org/gpt-oss-20b-GGUF`, GPT-OSS-20B, MXFP4 (MoE).

| Configuration | Prompt | Generation | VRAM |
|---|---:|---:|---:|
| CPU-only | 71.0 tok/s | 11.4 tok/s | no GPU |
| Hybrid, `CPU_MOE=18` | 28.8 tok/s | 21.1 tok/s | ~4185 MiB |
| Hybrid, `CPU_MOE=10` | 44.8 tok/s | **30.1 tok/s** | ~7419 MiB |

Measurements were from individual **very short greeting** prompts and are **not a reproducible comparative benchmark**. Performance can differ on longer replies, context sizes, CUDA/llama.cpp revisions, and other machines. `CPU_MOE=10` leaves ~773 MiB of an 8192 MiB GPU; this is a tight margin. If an out-of-memory error occurs, try `CPU_MOE=12` or `CPU_MOE=14`, and/or lower `CTX`.

The model is not fully loaded into the RTX 3050. The `--n-cpu-moe` option keeps MoE expert weights for the first N layers on CPU, while GPU acceleration handles offloaded portions. The model still relies on CPU, system RAM, and PCIe transfers.

## Commands

```bash
# Hybrid profile, measured baseline
bash run.sh xeon-rtx3050-gpt-oss20b

# Safer GPU-memory headroom (uses same profile, change just one setting)
CPU_MOE=12 bash run.sh xeon-rtx3050-gpt-oss20b

# CPU-only
bash run.sh xeon-cpu-gpt-oss20b

# Use a local model instead of downloading
MODEL_FILE=/mnt/fast/models/gpt-oss-20b.gguf bash run.sh xeon-rtx3050-gpt-oss20b

# Use a different context, only if VRAM permits
CTX=4096 CPU_MOE=10 bash run.sh xeon-rtx3050-gpt-oss20b

# Inspect GPU use during inference (another SSH terminal)
watch -n 1 nvidia-smi

# GPU benchmark (requires a downloaded local GGUF file)
MODEL_FILE=/path/to/model.gguf bash benchmark.sh xeon-rtx3050-gpt-oss20b
```

Avoid running two GPU instances concurrently on an 8 GiB card. Check actual speed *and correctness*, not only utilization or token throughput.

## Reasoning mode

GPT-OSS profiles default to low reasoning effort. Override with `REASONING_EFFORT=medium` or `REASONING_EFFORT=high`. The reference high-effort greeting measured 44.7 prompt tok/s and 30.3 generation tok/s; this does not establish reasoning accuracy or total response latency.

```bash
bash run.sh xeon-rtx3050-gpt-oss20b
REASONING_EFFORT=low bash run.sh xeon-rtx3050-gpt-oss20b
```

Next experiments: compare reasoning accuracy and time to correct answer, external retrieval, code execution and independent verification; sweep CPU_MOE, threads and context with fixed prompts. These are planned, not implemented.

## Local API and automatic startup

After building the hybrid backend, run:

```bash
bash api/install.sh
export PATH="$HOME/bin:$PATH"
gpt "Hello"
```

The client starts llama-server automatically and waits for readiness. To start only the API, use `gpt-start`. The server stays resident and listens on 127.0.0.1:8089. Reasoning is hidden by default; answers stream to stdout. THINK=1 enables reasoning display. Use EFFORT=low, THINK=0, or TOKENS=4096 to control requests. Set AI_ROOT consistently with installation, and MODEL_FILE for an explicit local GGUF. Logs: $AI_ROOT/logs/gpt-server.log (default root /mnt/fast/xeon-ai). Stop any old GPU model instance before first use. Requires Python 3, curl and flock. Automatic startup is not yet tested on the reference host.

## Stage 2 — OpenCode coding agent

After Stage 1 and `bash api/install.sh`, install the optional agent:

```bash
bash agent/install.sh
export PATH="$HOME/bin:$PATH"
gpt-agent "Create hello.c, compile and test it."
# Or from any project directory:
gpt-agent run "Inspect this project, implement the requested change and run tests."
```

The installer reuses the running API or an existing local GGUF, installs OpenCode and Node.js only if needed, and configures [gpt-oss-opencode](https://github.com/KarazhovAndrii/gpt-oss-opencode) with the actual model ID and context reported by llama.cpp. No engine rebuild or model download during Stage 2. The current directory is the agent workspace; no ai-lab directory is required. Review permissions and proposed shell commands. No automatic root access. Existing OpenCode configuration is merged by upstream setup, which saves a backup. Set AI_ROOT, GPT_PORT or MODEL_FILE if needed. The upstream doctor passed a native read-tool call in 13.8 seconds on the reference machine; a subsequent OpenCode run successfully created hello.c, compiled it with GCC, executed it and returned Hello, World! after Bash permissions were allowed. The integrated installer itself still requires testing.

For unattended operation, explicitly opt in with `AGENT_AUTONOMOUS=1 bash agent/install.sh`. This globally allows all OpenCode tools, including arbitrary shell commands and deletion of user-accessible files. Use only in a trusted, isolated environment; the default installer does not grant these permissions.

### Script integration

`gpt-agent "task"` (or stdin) runs once, emits JSONL events and exits. The prompt requires verification and up to three repair attempts; this is model-guided, not a guaranteed repair loop. The final agent_result event reports exit 0 for model-reported success, 1 for failure/unverified, 124 for timeout (AGENT_TIMEOUT=900 seconds by default, excluding engine startup). The model's success marker is not independent proof; callers should validate artifacts. Interactive use remains available via opencode. The new wrapper has not yet been tested on the reference host.

## Installation details

The installer:

1. Installs the compiler, CMake/Ninja, Git and curl through apt.
2. Checks x86_64 and AVX2; creates `/mnt/fast/xeon-ai` (override: `AI_ROOT`).
3. Reuses an existing llama.cpp checkout without resetting/updating local changes.
4. Compiles a **CPU-only** build tuned for Broadwell (`-march=broadwell`), and a separate **CUDA + CPU** build for RTX 3050 (`CMAKE_CUDA_ARCHITECTURES=86`).
5. Prints the available GPU devices and saves build logs.

### CUDA Toolkit

`nvidia-smi` displaying a CUDA version **does not mean `nvcc` is installed**. Check:

```bash
nvidia-smi
nvcc --version
```

If `nvcc` is missing, install a compatible CUDA Toolkit for your Linux distribution. On suitable Ubuntu/Debian repositories, an optional shortcut is:

```bash
INSTALL_CUDA_TOOLKIT=1 bash install.sh
```

This optional apt package may be old; check compatibility with your chosen llama.cpp revision. For current upstream build details see [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md). Do **not** reinstall or downgrade a working NVIDIA driver just to install the toolkit.

### Reproducibility

The current installer clones upstream HEAD when there is no existing checkout, and records the commit in `$AI_ROOT/logs/llama-revision.txt`. Results can drift as upstream changes. For an exact reproduction, check out a specific compatible upstream commit and rebuild.

## Project structure

```text
ai-for-slow-pc/
├── install.sh                        # Linux CPU + NVIDIA hybrid builder
├── run.sh                            # Generic profile-based CLI runner
├── benchmark.sh                      # Local GGUF benchmark
├── profiles/
│   ├── xeon-rtx3050-gpt-oss20b.env   # Measured reference configuration
│   └── xeon-cpu-gpt-oss20b.env       # CPU-only baseline
└── README.md
```

## Roadmap

| Target | Status | Notes |
|---|---|---|
| Xeon Broadwell + RTX 3050 / GPT-OSS-20B | **Tested manually** | CUDA + CPU MoE, 30.1 tok/s on short greeting |
| Xeon Broadwell + RTX 3050 / second model | Planned | New model-specific profile and comparable reasoning tests |
| Xeon Broadwell / CPU-only MoE comparisons | Planned | Throughput vs. useful answer quality |
| MacBook M5 (Apple Silicon) | Planned, **not tested here** | Separate `macos/` installer using Metal and unified memory |
| Shared intelligence benchmarks | Planned | Reasoning, adaptation, analysis, accuracy and joules / correct answer |

When introducing another model, **add another profile rather than overwriting the validated GPT-OSS profile**. Apple Silicon will get its own installer; Intel Xeon `-march=broadwell`, CUDA compute 8.6 and discrete VRAM concepts do not apply to a MacBook M5.

## License and attribution

This repository contains installer and configuration scripts; it does not redistribute GPT-OSS weights or llama.cpp source. Follow the [llama.cpp](https://github.com/ggml-org/llama.cpp) license and the model's upstream license. No performance guarantee is offered for hardware other than the reference system.

---

# Русская версия

**Запуск интеллектуальных моделей с открытыми весами на старых компьютерах — на CPU или совместно с небольшой видеокартой.**

Проект объединяет установщики и профили запуска моделей через [llama.cpp](https://github.com/ggml-org/llama.cpp). Мы не изменяем и не дообучаем веса GPT-OSS. Первая проверенная конфигурация — серверный Xeon 2016 года с RTX 3050.

## Установка с нуля — Xeon + RTX 3050

### 1. Подготовка Ubuntu/Debian Linux x86_64

Если драйвер NVIDIA отсутствует, установите совместимый драйвер по инструкции вашего дистрибутива и при необходимости перезагрузите компьютер. Затем выполните:

```bash
nvidia-smi
sudo apt update
sudo apt install -y git nvidia-cuda-toolkit
nvcc --version
```

Если версия CUDA Toolkit из репозитория дистрибутива несовместима с llama.cpp, воспользуйтесь [официальной инструкцией NVIDIA](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/). Переустанавливать работающий драйвер не нужно.

### 2. Скачивание проекта, сборка и запуск

Выберите доступный для записи диск; рекомендуется иметь не менее 30 ГБ свободного пространства под веса и сборки. Следующие команды не требуют наличия диска /mnt/fast:

```bash
git clone https://github.com/denis-linux/ai-for-slow-pc.git
cd ai-for-slow-pc
export AI_ROOT="$HOME/xeon-ai"
bash install.sh
bash run.sh xeon-rtx3050-gpt-oss20b
```

Установщик автоматически поставит зависимости и соберёт llama.cpp с оптимизациями Broadwell и CUDA. При первом запуске модель GPT-OSS-20B GGUF загрузится с Hugging Face. Нужен доступ к интернету.

Для последующих запусков из нового терминала снова задайте тот же AI_ROOT и перейдите в каталог репозитория. На исходном сервере можно использовать стандартный путь /mnt/fast/xeon-ai, если он доступен для записи.

### 3. Запуск только на CPU

Установите Git и клонируйте репозиторий, как указано выше. CUDA и видеокарта не нужны:

```bash
export AI_ROOT="$HOME/xeon-ai"
BUILD_CUDA=0 bash install.sh
bash run.sh xeon-cpu-gpt-oss20b
```

На уже подготовленной машине можно пропустить установку пакетов и сборку CPU:

```bash
INSTALL_PACKAGES=0 BUILD_CPU=0 bash install.sh
```

## Проверенное оборудование

| Компонент | Характеристики |
|---|---|
| CPU | Intel Xeon E5-2697 v4, Broadwell-EP (2016) |
| Ядра / потоки | 18 / 36 |
| Инструкции | AVX2, FMA3, F16C, BMI1/BMI2; без AVX-512, AMX и VNNI |
| Кеш | 45 МиБ L3 |
| RAM | 64 ГБ DDR4 |
| GPU | NVIDIA GeForce RTX 3050, 8 ГиБ VRAM, compute capability 8.6 |
| Драйвер | 580.159.03 |
| CUDA | Драйвер сообщает совместимость до CUDA 13.0; для сборки отдельно нужен nvcc |
| ОС | Linux, работа через SSH без монитора |
| Движок | llama.cpp, CUDA + оптимизации Broadwell |

Это эталонная конфигурация, а не обязательные требования для всех будущих профилей. Текущий установщик рассчитан на x86_64 с AVX2.

## Результаты измерений

Модель: `ggml-org/gpt-oss-20b-GGUF`, GPT-OSS-20B, MXFP4 (MoE).

| Режим | Обработка запроса | Генерация | VRAM |
|---|---:|---:|---:|
| Только CPU | 71,0 токена/с | 11,4 токена/с | без GPU |
| CPU + GPU, CPU_MOE=18 | 28,8 токена/с | 21,1 токена/с | ~4185 МиБ |
| CPU + GPU, CPU_MOE=10 | 44,8 токена/с | **30,1 токена/с** | ~7419 МиБ |

Это отдельные замеры на коротких приветствиях, а не стандартизированный сравнительный бенчмарк. Скорость на длинных запросах может отличаться. При CPU_MOE=10 остаётся около 773 МиБ видеопамяти. При нехватке VRAM увеличьте CPU_MOE до 12 или 14 либо уменьшите CTX.

Параметр --n-cpu-moe оставляет веса экспертов первых N слоёв на CPU. Остальные выгруженные компоненты ускоряются на GPU. Используются RAM, VRAM и обмен по PCIe.

## Команды и настройки

```bash
# Проверенный гибридный профиль
bash run.sh xeon-rtx3050-gpt-oss20b

# Больше свободной видеопамяти
CPU_MOE=12 bash run.sh xeon-rtx3050-gpt-oss20b

# Только CPU
bash run.sh xeon-cpu-gpt-oss20b

# Локальный файл модели
MODEL_FILE=/path/to/model.gguf bash run.sh xeon-rtx3050-gpt-oss20b

# Уменьшенный контекст
CTX=4096 CPU_MOE=10 bash run.sh xeon-rtx3050-gpt-oss20b

# Мониторинг GPU в отдельном SSH-окне
watch -n 1 nvidia-smi

# Бенчмарк с локальным GGUF
MODEL_FILE=/path/to/model.gguf bash benchmark.sh xeon-rtx3050-gpt-oss20b
```

Параметры гибридного профиля: 12 потоков генерации, 36 потоков обработки запроса, CPU_MOE=10, контекст 8192, batch 512, ubatch 256, лимит генерации 4096 токенов. Не запускайте одновременно два экземпляра модели на GPU с 8 ГиБ памяти.

## Режим рассуждений

По умолчанию профили GPT-OSS используют low. Для сложных задач можно явно задать `REASONING_EFFORT=medium` или `REASONING_EFFORT=high`. На коротком приветствии high показал 44,7 токена/с обработки и 30,3 токена/с генерации. Это не тест качества рассуждений или полной задержки ответа.

Следующие эксперименты: внешняя память, поиск, выполнение кода, независимая проверка ответов и подбор CPU_MOE, потоков и контекста. Пока не реализованы.

## Локальный API и автоматический запуск

После сборки гибридного движка:

```bash
bash api/install.sh
export PATH="$HOME/bin:$PATH"
gpt "Привет"
```

Команда gpt сама запускает сервер и ждёт готовности. Отдельный запуск API: gpt-start. Сервер остаётся в памяти и слушает 127.0.0.1:8089. Рассуждения скрыты по умолчанию; ответ идёт в stdout. THINK=1 включает вывод рассуждений. Настройки: EFFORT=low, THINK=0, TOKENS=4096. AI_ROOT должен совпадать с каталогом установки; MODEL_FILE задаёт локальный GGUF. Журнал: $AI_ROOT/logs/gpt-server.log (по умолчанию /mnt/fast/xeon-ai). Перед первым запуском остановите старый экземпляр модели на GPU. Нужны Python 3, curl и flock. Автозапуск пока не проверен на эталонном сервере.

## Этап 2 — агент OpenCode

После первого этапа и `bash api/install.sh`:

```bash
bash agent/install.sh
export PATH="$HOME/bin:$PATH"
gpt-agent "Create hello.c, compile and test it."
# Из любого рабочего каталога:
gpt-agent run "Проанализируй проект, внеси изменения и запусти тесты."
```

Установщик использует существующий API или локальный GGUF, при необходимости устанавливает OpenCode и Node.js, подключает [gpt-oss-opencode](https://github.com/KarazhovAndrii/gpt-oss-opencode) с фактическим ID модели и контекстом. Движок не пересобирается, веса на втором этапе не скачиваются. Текущий каталог определяет рабочую область агента; ai-lab не требуется. Проверяйте разрешения и команды, автоматического root-доступа нет. Настройщик адаптера объединяет конфигурацию OpenCode и сохраняет резервную копию. При необходимости задайте AI_ROOT, GPT_PORT или MODEL_FILE. Диагностика адаптера подтвердила нативный вызов read за 13,8 секунды; последующий запуск OpenCode успешно создал hello.c, скомпилировал через GCC и получил Hello, World! после разрешения Bash. Сам объединённый установщик ещё не проверен.

Для автономной работы без подтверждений: `AGENT_AUTONOMOUS=1 bash agent/install.sh`. Это глобально разрешает все инструменты OpenCode, включая произвольные команды и удаление доступных пользователю файлов. Используйте только в доверенной изолированной среде; по умолчанию установщик таких разрешений не выдаёт.

### Управление из скриптов

`gpt-agent "задание"` или stdin — одноразовый запуск с JSONL на stdout и завершением процесса. Инструкция модели требует проверки и до трёх попыток исправления; это не гарантия исправления. Итоговое событие agent_result: 0 — модель сообщила об успехе, 1 — ошибка или неподтверждённый результат, 124 — тайм-аут (AGENT_TIMEOUT=900 секунд по умолчанию, без запуска движка). Проверяйте артефакты независимо. Интерактивный режим доступен через opencode. Новый скрипт ещё не проверен на эталонном сервере.

## Что делает установщик

1. Устанавливает зависимости через apt: компилятор, CMake, Ninja, Git и curl.
2. Проверяет x86_64 и AVX2. Стандартный каталог — /mnt/fast/xeon-ai; переопределяется AI_ROOT.
3. Использует существующий checkout llama.cpp без автоматического обновления или сброса.
4. Собирает отдельно CPU-версию с -march=broadwell и гибридную CUDA-версию с архитектурой 86.
5. Сохраняет журналы сборки и ревизию llama.cpp в каталоге logs.

Если nvcc отсутствует, на подходящем дистрибутиве можно также использовать `INSTALL_CUDA_TOOLKIT=1 bash install.sh`. Версия пакета зависит от дистрибутива. При чистой установке клонируется текущая версия upstream; точное воспроизведение требует совместимой фиксированной ревизии. Новый установщик пока не проверен сквозным запуском на чистой ОС.

## Структура проекта

| Файл | Назначение |
|---|---|
| install.sh | Установка и сборка Linux CPU + CUDA |
| run.sh | Запуск по профилю |
| benchmark.sh | Бенчмарк локального GGUF |
| profiles/xeon-rtx3050-gpt-oss20b.env | Проверенный гибридный профиль |
| profiles/xeon-cpu-gpt-oss20b.env | Профиль CPU-only |
| README.md | Документация на английском и русском |

## Планы развития

| Направление | Статус |
|---|---|
| Xeon + RTX 3050 / GPT-OSS-20B | Проверено вручную: 30,1 токена/с на коротком запросе |
| Xeon + RTX 3050 / следующая модель | Планируется отдельный профиль |
| Сравнение MoE на CPU | Планируется |
| MacBook M5 (Apple Silicon) | Планируется отдельный установщик macos/ с Metal и объединённой памятью; пока не проверено |
| Тесты интеллекта | Анализ, рассуждения, адаптация, точность и энергозатраты на правильный ответ |

Новые модели добавляются отдельными профилями без изменения рабочей конфигурации GPT-OSS. Настройки CUDA и Broadwell не применяются к Apple Silicon.

## Лицензии

Репозиторий содержит установщики и конфигурации, не распространяет веса моделей или исходники llama.cpp. Соблюдайте лицензии [llama.cpp](https://github.com/ggml-org/llama.cpp) и соответствующих моделей. Производительность на другом оборудовании не гарантируется.


### Scientific search / Поиск научных статей

A standalone, standard-library-only scientific search command tries **OpenAlex → arXiv → Crossref** and only returns real API records. It does not depend on OpenCode, Exa, Semantic Scholar or a cloud LLM. Network availability and successful query responses are different checks. OpenAlex currently supports small no-key queries and offers a free key for higher limits; set `OPENALEX_API_KEY` if needed.

```bash
git pull --ff-only
bash research/install.sh
export PATH="$HOME/bin:$PATH"
paper-search "CPU LLM inference optimization"
paper-search --days 30 --limit 3 --json "LLM inference CPU"
paper-search "CPU LLM inference optimization" | gpt
```

Search results and abstracts are untrusted external content. Do not pipe secrets or private files to cloud models. A public API returning HTTP 200 on its home endpoint does not guarantee its search endpoint works. If every provider fails, the command exits nonzero and prints individual errors.

Русский: команда `paper-search` последовательно ищет реальные статьи через OpenAlex, arXiv и Crossref. При отказе одного сервиса пробует следующий. Настройка выполняется `bash research/install.sh` без переустановки нейросети; `--json` выдаёт структурированные результаты, `--days 30` ограничивает даты по метаданным публикаций. Если все источники недоступны, возвращает ошибку, а не выдумывает ссылки. Для более высоких лимитов OpenAlex можно установить бесплатный ключ `OPENALEX_API_KEY`.


### Long context / Увеличенный контекст

Research defaults to medium reasoning, 4096 generated tokens and hidden reasoning output (overridable via EFFORT, TOKENS, THINK). Truncated or empty answers now fail explicitly. The existing 8K server configuration is unchanged.

Stop the original local llama-server on port 8089 before starting the separate long-context server (port 8091). Do not run both on an 8 GB GPU. Check the actual server context before changing settings; an already running server is reused and must be stopped before changing CTX.

```bash
bash api/long.sh "Explain AVX2"
bash api/long.sh research "ternary LLM inference CPU"
# After stopping the server on 8091:
CTX=65536 TOKENS=16384 CPU_MOE=16 bash api/long.sh research "CPU LLM inference"
```

The long profile defaults to 32768 context, 8192 output tokens, 14 CPU MoE layers, medium effort and smaller batches. Optional KV_CACHE_TYPE=q8_0 enables quantized cache with Flash Attention, subject to backend support. GPT-OSS-20B natively supports 131072 context tokens; actual memory and speed must be tested. The long profile is experimental and not yet tested on the reference Xeon. OpenCode's separate context/output limits are unchanged.

Русский: профиль api/long.sh увеличивает контекст до 32K и генерацию до 8K, использует отдельный порт 8091. Перед запуском остановите старый сервер на 8089, чтобы избежать конкуренции за VRAM. При изменении CTX необходимо остановить и перезапустить сервер на 8091. Для 64K/128K нужны отдельные замеры. Настройки OpenCode пока не изменены.

## Final model selection / Итог выбора модели

GPT-OSS-20B low is the selected everyday engineering profile, not a proven accuracy winner. On five Linux/coding prompts, low averaged 30.15 tok/s and 67.35 s total; medium averaged 30.06 tok/s and 291.95 s total; high was stopped before completion. Low produced a C11 compile error (missing math.h) and incorrect diagnostic advice. Medium exhausted 4096 tokens on AVX2. Native terminal call formatting passed in low and medium, but full tool execution was not tested by that benchmark. Other observed generation rates: Mini-agent 1.5B 87.57, AH-Mechanic 4B 42.11, Smeagle 4B 42.01, Qwen3-Coder 30B 27.66, Granite 8B 3.47 tok/s; workloads and offload configurations differ, so these are indicative only.

Default API: EFFORT=low, THINK=0. This minimizes and hides reasoning, not disables internal reasoning computation. Research/long-context and third-party agent settings remain separate. Prefer actual execution and independent verification over repeated self-review. No model demonstrated error-free autonomous administration. The new defaults have not yet been rerun on the reference host.

Русский: выбран GPT-OSS-20B low как инженерный компромисс. Low: 67,35 с на пять запросов, medium: 291,95 с, high остановлен. Скорость около 30 токенов/с. Ошибки остаются; полного отключения внутренних рассуждений не подтверждено. По умолчанию API скрывает их вывод, THINK=1 возвращает отображение. Исследовательские профили и сторонние агенты имеют отдельные настройки. Новые настройки ещё не проверены повторным запуском.
