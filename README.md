# ДЗ 4 — DPO и GRPO

**Автор:** Семенов Иван Алексеевич  
**Группа:** М05-512д

Сравнение DPO и GRPO для решения математических задач GSM8K на модели [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) при одинаковом бюджете генераций. Обучаются только LoRA-адаптеры.

[Условие задания](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo) · [Отчёт](report.md)

## Обученные адаптеры

| Адаптер | Параметры | Ссылка на веса |
|---|---|---|
| DPO | β = 0.1 | https://huggingface.co/2Emo2Live/hw4_dpo_adapter/tree/main |
| GRPO | Размер группы = 4, KL β = 0 | https://huggingface.co/2Emo2Live/hw4_grpo_adapter/tree/main |

Абляция DPO с β = 0.3 оценивалась отдельно на dev и не используется для финальных тестовых предсказаний.

## Структура проекта

```text
train.ipynb       # подготовка, обучение и оценивание
predict.py                # воспроизводимый инференс
score.py                  # официальный скрипт оценивания
requirements.txt          # закреплённые версии зависимостей
base_revision.txt         # ревизия базовой модели и токенизатора
experiments.csv           # результаты экспериментов на dev
reward_curve.png          # динамика награды GRPO
report.md                 # итоговый отчёт
test_answers_base.jsonl   # предсказания исходной модели
test_answers_dpo.jsonl    # предсказания DPO (β = 0.1)
test_answers_grpo.jsonl   # предсказания GRPO
```

Данные и веса исходной модели в репозиторий не включены. Адаптеры публикуются отдельно.

## 1. Подготовка окружения и данных

Эксперименты проводились на NVIDIA Tesla T4 (16 ГБ) в Google Colab. Рекомендуется использовать одну GPU T4 и версии библиотек из `requirements.txt`. PyTorch используется из среды выполнения.

Для запуска из терминала (из корня репозитория):

```bash
python -m pip install -r requirements.txt

COURSE="https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/6bd8165e1b533c07225363bdc9271e70e660ed25/homeworks/hw04_dpo_grpo"
mkdir -p data
for file in train.jsonl dev.jsonl test_inputs.jsonl; do
    curl -fL "$COURSE/data/$file" -o "data/$file"
done
curl -fL "$COURSE/score.py" -o score.py
```

При запуске в Colab зависимости и данные автоматически загружаются в разделе 0 ноутбука. Для сохранения результатов между сессиями используется Google Drive.

## 2. Воспроизведение обучения

Откройте `train.ipynb` в Google Colab, выберите среду выполнения с GPU T4 и установите в разделе 0:

```python
SMOKE_TEST = False
USE_DRIVE = True
```

До выполнения раздела 1 поместите в рабочую папку ноутбука (`MyDrive/hw04_dpo_grpo_solution` или локальная папка проекта) оригинальный файл `base_revision.txt` из репозитория, чтобы использовалась та же ревизия Qwen3.5-0.8B. Затем последовательно выполните разделы ноутбука.

| Этап | Раздел | Основной вызов или действие |
|---|---|---|
| Подготовка | 0–2 | Загрузка данных, настройка окружения, создание общей выборки и функций |
| Baseline | 3 | `run_prediction('base', 'none', 'dev')` |
| Сбор DPO-пар | 4 | `collect_rollouts()`; затем ячейка формирования `dpo_pairs.jsonl` |
| DPO | 5 | `train_dpo('dpo', 0.1)` и оценка на dev |
| Абляция DPO | 5 | `train_dpo('dpo_beta03', 0.3)` и оценка на dev |
| GRPO | 6 | `train_grpo()` и оценка на dev |
| Кривая награды | 7 | Построение графика по логам GRPO |
| Сравнение моделей | 8 | Формирование `experiments.csv`, тест Макнемара |
| Анализ ошибок | 9 | Аудит формата и разбор пяти ошибочных ответов |
| Финальный инференс | 10 | Генерация на `data/test_inputs.jsonl` для трёх моделей |

Указанные вызовы уже содержатся в соответствующих ячейках; повторно выполнять их вручную не нужно. При новой Colab-сессии повторите разделы 0–2 и продолжите с нужного этапа. Законченные прогоны и собранные пары переиспользуются; прерванный прогон обучения необходимо повторить.

Для быстрой проверки пайплайна можно использовать `SMOKE_TEST = True` (8 задач train/dev/test, отдельная рабочая папка). Результаты этого режима не предназначены для сдачи.

## 3. Параметры экспериментов

- Обучающая выборка: 500 задач train, seed = 42, одинаковая для обоих методов.
- LoRA: r = 16, alpha = 32; при обучении веса FP32, mixed precision (fp16=True, bf16=False).
- DPO: четыре решения на задачу, 2000 генераций, 196 пар, β = 0.1, две эпохи, learning rate 5e-5; абляция β = 0.3 на тех же парах.
- GRPO: размер группы 4, 250 шагов оптимизатора, 2000 генераций, learning rate 5e-6, KL β = 0; бинарная награда за точность и бонус 0.1 за извлекаемое финальное число.
- При обучающих генерациях: temperature = 0.9, top-p = 0.95.
- На dev и test: одинаковый zero-shot-промпт, thinking выключен, жадная генерация, максимум 256 новых токенов, FP16.

## 4. Воспроизведение инференса с готовыми адаптерами

Переобучение не требуется. Скачайте оба опубликованных адаптера и распакуйте в `adapters/dpo` и `adapters/grpo` соответственно. В каждой папке должны находиться как минимум `adapter_config.json` и `adapter_model.safetensors`. Если адаптеры опубликованы на Hugging Face Hub, вместо локальных путей можно передать их Hub ID.

Из корня репозитория:

```bash
DPO_ADAPTER="2Emo2Live/hw4_dpo_adapter"
GRPO_ADAPTER="2Emo2Live/hw4_grpo_adapter"

# Baseline, без адаптера
python predict.py --adapter none \
    --input data/test_inputs.jsonl \
    --output test_answers_base.jsonl

# DPO
python predict.py --adapter "$DPO_ADAPTER" \
    --input data/test_inputs.jsonl \
    --output test_answers_dpo.jsonl

# GRPO
python predict.py --adapter "$GRPO_ADAPTER" \
    --input data/test_inputs.jsonl \
    --output test_answers_grpo.jsonl
```

Каждая строка выходного JSONL содержит поля `id`, `text`, `answer`. Поле `answer` извлекается официальной функцией `extract_answer`; при отсутствии подходящего маркера устанавливается `null`.

### Оценка на dev

```bash
python predict.py --adapter none \
    --input data/dev.jsonl --output dev_answers_base.jsonl
python predict.py --adapter "$DPO_ADAPTER" \
    --input data/dev.jsonl --output dev_answers_dpo.jsonl
python predict.py --adapter "$GRPO_ADAPTER" \
    --input data/dev.jsonl --output dev_answers_grpo.jsonl

python score.py --pred dev_answers_base.jsonl --ref data/dev.jsonl
python score.py --pred dev_answers_dpo.jsonl --ref data/dev.jsonl --base dev_answers_base.jsonl
python score.py --pred dev_answers_grpo.jsonl --ref data/dev.jsonl --base dev_answers_base.jsonl
python score.py --pred dev_answers_grpo.jsonl --ref data/dev.jsonl --base dev_answers_dpo.jsonl
```

## 5. Результаты

| Модель | Обучающие генерации | Accuracy (dev) | Доля ответов с числом (dev) | Средняя длина, токены |
|---|---:|---:|---:|---:|
| Baseline | 0 | 21,00% | 81,33% | 58,26 |
| DPO, β = 0.1 | 2000 | 44,33% | 77,00% | 189,86 |
| DPO, β = 0.3 | 2000 (переиспользованы) | 45,33% | 78,00% | 183,55 |
| GRPO | 2000 | **48,33%** | **95,67%** | 119,49 |

На закрытом тесте доля ответов с извлекаемым числом составила 78,24% у baseline, 76,19% у DPO и 91,66% у GRPO. Все три файла содержат по 1319 уникальных ID. Точность на test неизвестна, поскольку эталоны закрыты.

Оба метода статистически значимо улучшили исходную модель; преимущество GRPO над DPO на dev не достигло статистической значимости (p = 0,2299). Подробнее — в [отчёте](report.md) и [таблице экспериментов](experiments.csv).

![Динамика награды GRPO](reward_curve.png)
