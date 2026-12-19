# Оглавление файлов проекта

Указатель программ, отчётов, тестов и данных проекта Qwen4 MoE Expert Cache. Ход экспериментов и команды проверок приведены в [PROGRESS.md](PROGRESS.md), технические находки и ограничения — в [NOTES.md](NOTES.md).

---

## Корневые файлы

| Файл | Описание |
|---|---|
| [README.md](README.md) | Алгоритм кэша, результаты замеров, требования к движку и весам, команды запуска и воспроизведения. |
| [AGENTS.md](AGENTS.md) | Правила разработки и ведения журналов, команды сборки и проверок. |
| `FILE_INDEX.md` | Указатель файлов проекта. |
| [LICENSE](LICENSE) | Лицензия Apache License 2.0 на проект. Для llama.cpp и весов модели действуют условия их поставщиков. |
| [.gitattributes](.gitattributes) | Git сохраняет окончания строк опубликованных данных `report-data/` побайтно и помечает трассы MCT как бинарные. |
| [.gitignore](.gitignore) | Исключает локальную обёртку `codex-WT.bat` и каталог `results/`. |
| [Screenshot_191.jpg](Screenshot_191.jpg), [Screenshot_192.jpg](Screenshot_192.jpg) | Иллюстрации, использованные в README. |

---

## Основные скрипты

| Файл | Описание |
|---|---|
| [qwen4_expert_cache.py](qwen4_expert_cache.py) | Управляет llama-server, фиксирует метрики и трассы MCT, строит профили, собирает экспериментальную DLL и проверяет размещение экспертов в памяти GPU. |
| [start_qwen4_pi.bat](start_qwen4_pi.bat), [start_qwen4_pi.py](start_qwen4_pi.py) | Точка входа и управление локальной сессией Pi. Поддерживаются штатный динамический кэш `--dynamic`, CSV-профиль `--profile`, проверка запуска и управление панелью. |
| [qwen4_dashboard.py](qwen4_dashboard.py), [qwen4_dashboard.html](qwen4_dashboard.html) | Локальный HTTP-сервер и панель Pi с метриками префилла, декода, MoE-кэша и памяти. |

## Частичное закрепление

[Отчёт №49](49_Qwen4_pinned_quotas.md) сравнивает четыре защищённые квоты при равномерном и индивидуальном распределении по слоям. [Стенд](qwen4_pin_quotas.py), [протокол](specialization/pin-quotas.md) и [сводка](report-data/pin-quotas/summary.json).

[Отчёт №48](48_Qwen4_pinned_experts.md) сравнивает частотный рейтинг и выбор по промахам с защитой слотов и без неё. [Сборка DLL](qwen4_pin_build.py), [расчёт рейтингов](qwen4_pin.py), [стенд](qwen4_pin_bench.py), [сверка](qwen4_pin_report.py), [тесты](tests/test_qwen4_pin.py), [протокол](specialization/pinned.md) и [данные](report-data/pinned/summary.json).

## Выбор экспертов под задачу

[Отчёт №47](47_Qwen4_expert_transfer.md) сопоставляет покрытие карты, снимки VRAM и полное время сессии. [Стенд](qwen4_expert_transfer.py) использует списки E4 и DLL E6 по [протоколу пилота](specialization/expert-transfer.md). [Проверка и экспорт](qwen4_expert_transfer_report.py) формирует [агрегаты](report-data/expert-transfer/summary.json). [Тесты](tests/test_expert_transfer.py) проверяют расписание, покрытие, перемещение экспертов, трафик и качество JSON.

## Длинный контекст, кэш, MTP и Pi · E8

| Файлы | Назначение |
|---|---|
| [specialization/e8.json](specialization/e8.json), [qwen4_e8_inputs.py](qwen4_e8_inputs.py) | Конфигурации, пороги, последовательность этапов и генератор открытых входов. |
| [qwen4_e8.py](qwen4_e8.py), [qwen4_e8_baseline.py](qwen4_e8_baseline.py) | Проверка стенда, калибровка контекста, базовые замеры и повторный короткий контроль. |
| [qwen4_e8_pipeline.py](qwen4_e8_pipeline.py), [qwen4_e8_followup.py](qwen4_e8_followup.py) | Последовательный запуск этапов и возобновление с принятых блоков. |
| [qwen4_e8_selection.py](qwen4_e8_selection.py) | Матрицы сравнения бюджета кэша, микробатчей и глубины MTP, парный отбор. |
| [qwen4_e8_reuse.py](qwen4_e8_reuse.py), [qwen4_e8_confirm.py](qwen4_e8_confirm.py) | Пятиходовые проверки повтора KV и независимые открытые сценарии подтверждения. |
| [qwen4_e8_pi.py](qwen4_e8_pi.py) | Изолированные длительные сессии Pi, история, проверка панели и метрики по ходам. |
| [qwen4_e8_report.py](qwen4_e8_report.py) | Сверка замеров с журналами и SHA-256, сводки и графики. |

## Скоростной пилот E6

| Файлы | Назначение |
|---|---|
| [specialization/e6.md](specialization/e6.md), [specialization/e6_snapshot.inc](specialization/e6_snapshot.inc) | Условия пилота и диагностика снимков слотов. |
| [qwen4_e6_build.py](qwen4_e6_build.py), [qwen4_e6.py](qwen4_e6.py) | Сборка отдельной DLL, сверка импорта, допуск профилей и замеры сессий. |
| [qwen4_e6_report.py](qwen4_e6_report.py) | Проверка исходных измерений и формирование сводок. |

---

## Функциональный пилот E5

[Отчёт №43](43_Qwen4_E5_functional_pilot.md) и [данные](report-data/README.md#e5) описывают фиксированные позиции, контроли и ограничения.

| Файл | Назначение |
|---|---|
| [specialization/e5](specialization/e5/) | Правила, открытые префиксы, CMake и лабораторная программа C++ |
| [qwen4_e5.py](qwen4_e5.py) | Отдельная сборка, обычный и диагностический режимы, сверка графа и MCT |
| [qwen4_intervene.py](qwen4_intervene.py) | Выбор контрольных ID и блоки C0–C6 |
| [qwen4_e5_more.py](qwen4_e5_more.py) | Заголовки и оставшиеся активные позиции |
| [qwen4_e5_numbers.py](qwen4_e5_numbers.py) | Дополнительный опыт с цифрами |
| [qwen4_e5_report.py](qwen4_e5_report.py) | Проверка серии, сводка и пересчёт из компактных измерений |
| [Тесты E5](tests/test_qwen4_e5.py) | Маски, контроли, взаимодействия, восстановление и пересчёт |

## Валидация E4

[Отчёт №42](42_Qwen4_E4_validation.md) содержит сравнение на новых задачах и решение о профилях. [Индекс данных](report-data/README.md#e4) ведёт к таблицам, спискам и хешам.

| Файл | Назначение |
|---|---|
| [Правила](specialization/e4.md), [задачи](specialization/validation.txt) | Условия выбора, 60 сюжетов и критерии ответов |
| [qwen4_e4.py](qwen4_e4.py) | Варианты, проверка пересечений и сбор R1 |
| [qwen4_profiles.py](qwen4_profiles.py) | Ранжирование по E3, квоты и экспорт CSV |
| [qwen4_validation.py](qwen4_validation.py) | Перенос, интервалы, перестановки и выбор профилей |
| [qwen4_e4_replay.py](qwen4_e4_replay.py) | Отдельная диагностика штатного симулятора |
| [qwen4_power.py](qwen4_power.py) | Сценарии мощности семи сравнений |
| [Тесты E4](tests/test_qwen4_e4.py) | Корпус, агрегация, выбор и проверка опубликованных CSV |

## Открытая карта E3

| Файл | Роль |
|---|---|
| [specialization/e3.md](specialization/e3.md) | Правила сбора, агрегации и поиска кандидатов |
| [specialization/open.txt](specialization/open.txt), [qwen4_corpus.py](qwen4_corpus.py) | Исходные задачи, варианты и проверка пересечений |
| [qwen4_e3.py](qwen4_e3.py) | Контроли, токенизация, серия R1 и возобновление |
| [qwen4_map.py](qwen4_map.py), [qwen4_screen.py](qwen4_screen.py) | Сверка событий, частоты, сравнения по семействам и перестановочный тест |
| [report-data/e3/map.html](report-data/e3/map.html) | Готовая автономная карта. [Старый путь](specialization/map.html) перенаправляет к ней. |
| [specialization/map.html.in](specialization/map.html.in) | Шаблон для сборки карты скриптом `qwen4_map.py` |

## Протокол и технический пилот E0–E2

| Файлы | Назначение |
|---|---|
| [Протокол](specialization/protocol.md), [манифест](specialization/manifest.json), [открытый реестр](specialization/closed.json) | Условия исследования, эталонные хеши и сведения для проверки целостности закрытой выборки. |
| [qwen4_specialization.py](qwen4_specialization.py) | Офлайн-проверки протокола, форматов MCT и контрольной трассы `code0`. |
| [qwen4_pilot.py](qwen4_pilot.py), [pilot.json](specialization/pilot.json), [qwen4_pilot_report.py](qwen4_pilot_report.py) | Технический пилот E2 на открытых сценариях, сверка трасс, оценка затрат и переноса покрытия. |
| [docs/moe-research.md](docs/moe-research.md) | Обзор исследований и идеи для анализа экспертных маршрутов. |

## Нумерованные планы и отчёты

| Файл | Описание |
|---|---|
| [№46](46_Qwen4_E8_context_cache_MTP_Pi.md) | Промежуточные результаты E8 по длине контекста, бюджетам кэша, микробатчу и MTP. |
| [№45](45_Qwen4_E8_context_cache_MTP_Pi_test_plan.md) | План E8 для RTX 3060, включая повтор KV, подтверждение и длительные сессии Pi. |
| [№44](44_Qwen4_E6_profile_pilot.md) | Скоростной пилот E6 и проверка окупаемости предметной предзагрузки. |
| [№43](43_Qwen4_E5_functional_pilot.md) | Функциональный пилот E5 с обратимыми вмешательствами в вклад экспертов. |
| [№42](42_Qwen4_E4_validation.md) | Валидация E4 на новых задачах и выбор профилей. |
| [№41](41_Qwen4_E3_open_map.md) | Открытая карта E3 по 300 сценариям и проверка переноса списков экспертов. |
| [№40](40_Qwen4_how_we_identify_experts.md) | Разбор связи задач с ID экспертов на примерах E3. |
| [№39](39_Qwen4_E2_pilot.md) | Технический пилот E2, границы наблюдения MCT и перенос покрытия. |
| [№38](38_Qwen4_expert_specialization_trace_optimization_plan.md) | План исследования специализации экспертов, трассировки и оптимизации. |
| [№37](37_Qwen4_MoE_expert_cache_full_report.md) | Исходное исследование производительности, трасс и адресной предзагрузки. |
| [№36](36_Qwen4_expert_cache_run.md) | Подготовка окружения, запуск замеров и интерпретация результатов. |

---

## Каталог `tests/`

| Файл | Описание |
|---|---|
| [test_qwen4_e8.py](tests/test_qwen4_e8.py) | Расписания, границы контекста, метрики MTP и VRAM, восстановление блоков, сценарии подтверждения и история Pi. |
| [test_qwen4_e6.py](tests/test_qwen4_e6.py), [test_qwen4_dynamic.py](tests/test_qwen4_dynamic.py) | Пилот профилей, контроль допуска, динамический запуск Pi и панель. |
| [test_qwen4_e5.py](tests/test_qwen4_e5.py), [test_qwen4_e4.py](tests/test_qwen4_e4.py) | Функциональные вмешательства E5 и проверка профилей E4. |
| [test_qwen4_e3.py](tests/test_qwen4_e3.py), [check_map.cjs](tests/check_map.cjs) | Проверки E3 на Python и отдельная проверка карты на Node.js. |
| [test_qwen4_pilot.py](tests/test_qwen4_pilot.py) | Префилл, служебные обращения и агрегация событий E2. |
| [test_qwen4_specialization.py](tests/test_qwen4_specialization.py) | E0–E1, чтение MCT1/MCT2 и воспроизведение `code0`. |
| [test_qwen4_expert_cache.py](tests/test_qwen4_expert_cache.py) | Группы, квоты, фильтры сравнения, расчёт ускорения и аргументы запуска. |

---

## Каталог `report-data/`

[Индекс данных](report-data/README.md) описывает форматы, метрики и воспроизведение расчётов из нумерованных отчётов.

| Данные | Содержание |
|---|---|
| [Контекст E8](report-data/e8/context.json), [графики](report-data/e8/context.html) | Полная контекстная серия E8.2, декод, TTFT, резерв VRAM и результаты извлечения. [Первый проход](report-data/e8/context-first-pass.json) хранится отдельно. |
| [Кэш E8](report-data/e8/cache-screen.json), [граница](report-data/e8/cache-boundary.json) | Сравнение 5120, 4096 и Auto, граничная диагностика памяти. |
| [Микробатч E8](report-data/e8/ubatch-screen.json), [граница](report-data/e8/ubatch-boundary.json) | Сравнение 512, 1024 и 2048, включая граничные пары. |
| [Допуск MTP](report-data/e8/mtp-admission.json), [отбор](report-data/e8/mtp-select.json), [длина ответа](report-data/e8/mtp-length.json) | Парные времена, принятые черновые токены и запас VRAM. [Графики кэша и MTP](report-data/e8/experiments.html). |
| [Данные E6](report-data/e6/) | Допуск профилей, парные сравнения R5 и контроль штатного динамического кэша. |
| [Данные E5](report-data/README.md#e5), [E4](report-data/README.md#e4), [E3](report-data/README.md#e3), [E2](report-data/e2/summary.json) | Материалы функционального пилота, профили и валидация, карта экспертов и техническая сводка. |

### `report-data/pilot/` — данные пилотных замеров

| Файл | Описание |
|---|---|
| `pairs.jsonl` | Первичные записи парных замеров (блоки 1–4): скорость декода без кэша и с кэшем по каждому заданию. |
| `sample.jsonl` | Пара авторазмещения (off → auto): параметры и результаты. |
| `trials.jsonl` | Загрузки по блокам: время старта, ток/с, параметры каждого запуска. |
| `comparisons.json` | Итоговые парные сравнения с расчётом ускорений и медиан. |
| `report.md` | Отчёт пилотного запуска в человекочитаемом формате. |
| `project.txt`, `short0.txt`, `agent8.txt` | Тестовые промпты, использованные в замерах. |
| `1cache/`, `1cacher/`, `1fixed0/` | Результаты первых блоков: engine.log, load.json, resources.jsonl, ответы модели. |
| `2cacher/`, `2fixed0r/`, `3cacher/`, `3fixed0r/` | Данные остальных блоков (load.json, resources.jsonl, engine.log). |
| `4cacher/`, `4fixed0r/` | Блок 4: только кэш (engine.log, load.json). |
| `auto/` | Запуск с авторазмещением (engine.log, load.json). |
| `off/` | Запуск без кэша (load.json). |
| `probe/` | Трасса маршрутизации (routing.mct). |
| `probe2/` | Второй пробный запуск (load.json). |
| `smoke/` | Дымовой тест: load.json, resident.csv (состав кэша). |

### `report-data/import/` — данные проверки адресной предзагрузки

| Файл/каталог | Описание |
|---|---|
| `build.log` | Вывод сборки экспериментальной DLL. |
| `candidate/build.json` | Параметры сборки: commit, флаги, хеши. |
| `check2/001_0_trace_code0/` | Трассировка и маршрутизация для кодового задания: routing.mct, routing.json, ответ code0_48.txt. |
| `check2/prompts/code0.txt` | Промпт кодового задания. |
| `check2/readback.json` | Первая сверка: какие матрицы загружены в VRAM, расхождения. |
| `check2/smoke_profile.csv` | CSV-профиль выбранных пар «слой, эксперт». |
| `repeat/001_0_repeat/` | Повторный запуск: engine.log, load.json, ids.csv, resident.csv, probe_32.txt. |
| `repeat/audit.jsonl` | Аудит повторного запуска: сверка ожидаемых и фактических ID. |
| `repeat/metrics.jsonl` | Метрики повторного запуска. |
| `validation/001_0_trace_code0/engine.log` | Лог валидационного запуска. |

---

## Каталог `results/`

Локальные каталоги исключены из Git. При очистке сохранить `results/qwen4_specialization_v1/closed/` с закрытым набором E7. Целостность набора проверяется командой `python -X utf8 -B .\qwen4_specialization.py --check-closed`.

| Каталог | Описание |
|---|---|
| `results/qwen4_e8_20261217T111733568243Z/` | Серия E8. `pipeline.jsonl` фиксирует этапы, `blocks.jsonl` и `attempts.jsonl` — блоки и попытки, `loads/` — журналы загрузок, запросы и телеметрию. `sources/` хранит версии стенда, `report.md` — проверяемую сводку. |
| `results/e8-preflight/` | Снимок рабочего дерева до E8 и материалы проверок стенда. |
| `results/pi-agent/`, `results/pi-run-*/` | Локальные настройки и история Pi, журналы отдельных запусков, телеметрия и аудит кэша. |
| `results/qwen4_expert_cache_*/` | Серии базового бенчмарка, экспериментальные DLL, журналы и исходные измерения. |
| `results/qwen4_e3_*/` – `results/qwen4_e6_*/`, `results/qwen4_specialization_*/` | Исходные серии исследования специализации, открытые и валидационные прогоны, лабораторные измерения. |
