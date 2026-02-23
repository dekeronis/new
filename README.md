# Dota 2 AI Analyzer (Rust + Python)

Мини-проект для анализа состояния матча Dota 2 с помощью простой AI-модели:
- **Rust**: быстрый рантайм для инференса (оценка вероятности победы Radiant).
- **Python**: пайплайн подготовки данных и обучения логистической модели.

## Структура

- `src/lib.rs` — модель и логика предсказания в Rust.
- `src/main.rs` — CLI-инструмент `dota-analyzer`.
- `python/dota_ai/` — загрузка датасета и обучение модели.
- `python/train_model.py` — обучение и сохранение весов в JSON.
- `data/sample_matches.jsonl` — пример обучающего датасета.
- `data/sample_state.json` — пример состояния матча для инференса.
- `tests/test_python_pipeline.py` — базовый тест Python-пайплайна.

## Что именно анализируется

Модель использует признаки:
1. `radiant_gold_advantage`
2. `radiant_xp_advantage`
3. `radiant_tower_diff`
4. `radiant_kill_diff`
5. `game_time_min`

Цель — предсказать `radiant_win_probability` в диапазоне `[0, 1]`.

## Быстрый старт

### 1) Обучить модель в Python

```bash
python3 python/train_model.py
```

После этого появится `data/trained_model.json`.

### 2) Запустить инференс в Rust

С дефолтной моделью (вшитые веса):

```bash
cargo run -- --input data/sample_state.json
```

С моделью, обученной в Python:

```bash
cargo run -- --input data/sample_state.json --model data/trained_model.json
```

### 3) Вызвать Rust-анализатор из Python

```bash
python3 python/dota_ai/predict.py --input data/sample_state.json --model data/trained_model.json
```

## Расширение проекта

- Подключить OpenDota/Stratz API для реальных матчей.
- Добавить больше фичей: контроль карты, net worth по ролям, тайминги Roshan.
- Перейти от логистической регрессии к градиентному бустингу/нейросетям.
- Завернуть Rust CLI в HTTP-сервис (Axum) и подключить Python ETL как offline pipeline.
