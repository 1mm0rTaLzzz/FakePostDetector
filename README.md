# 🔍 Детектор Фейковых Постов (Fake Post Detector)

Мультимодальный детектор фейковых объявлений. Модель принимает **фото** и **текст** объявления и определяет, соответствует ли текст изображению.

Фото тёмной убитой комнаты + текст "уютная светлая студия в центре" → **фейк** 🚨

## Архитектура

```
Фото ──► Энкодер Изображений CLIP ──► image_emb (512d) ──┐
                                                         ├──► [Слияние + Косинусное сходство] ──► Классификатор ──► фейк / реал
Текст ──► Текстовый Энкодер CLIP  ──► text_emb  (512d) ──┘
```

- **Бэкенд**: [CLIP](https://openai.com/research/clip) (`openai/clip-vit-base-patch32`) — замороженный (веса не обновляются)
- **Слияние**: конкатенация `[image_emb, text_emb, cosine_similarity]` → 1025d
- **Классификатор**: Многослойный персептрон (MLP) `1025 → 256 → 64 → 2`
- **Датасет**: Подмножество [Fakeddit](https://github.com/entitize/Fakeddit)

## Быстрый старт

### 1. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 2. Скачивание датасета

```bash
# По умолчанию: 50k примеров (сбалансированные классы), скачивается с Google Drive
python data/download_fakeddit.py

# Или меньше, для быстрого теста:
python data/download_fakeddit.py --n_samples 5000
```

### 3. Обучение

```bash
# С параметрами по умолчанию из config.py
python train.py

# С кастомными параметрами
python train.py --epochs 15 --batch_size 16 --lr 5e-4

# Полное дообучение вместе с весами CLIP (опционально)
python train.py --unfreeze_clip --epochs 5
```

### 4. Инференс из командной строки (CLI)

```bash
python inference.py --image photo.jpg --text "Уютная светлая студия в центре города"
```

### 5. Интерактивное веб-демо (Gradio)

```bash
python app.py
# Интерфейс откроется по адресу http://localhost:7860
```

### 6. Smoke-тесты (Быстрая проверка)

```bash
# Проверит прямой проход модели, загрузчик датасета и подсчет метрик
python test_smoke.py
```

## Структура проекта

```text
fake_post_detector/
├── config.py                  # Главный файл конфигурации: Гиперпараметры и пути
├── requirements.txt           # Python зависимости
├── train.py                   # Скрипт обучения
├── inference.py               # Командный инференс для одного примера
├── app.py                     # Веб-демо на базе Gradio
├── utils.py                   # Вспомогательные функции: Метрики, чекпоинты, random seed
├── test_smoke.py              # Smoke-тесты для базовой проверки кода
├── data/
│   ├── download_fakeddit.py   # Скрипт параллельного скачивания датасета Fakeddit
│   ├── dataset.py             # Класс PyTorch Dataset для загрузки батчей
│   └── images/                # Скачанные изображения (игнорируется в git)
├── models/
│   └── fake_detector.py       # Архитектура модели FakeDetector (CLIP + MLP)
└── checkpoints/
    └── best_model.pt          # Сохранённые веса лучшей модели
```

## Гиперпараметры по умолчанию (из `config.py`)

| Параметр | Значение |
|----------|----------|
| CLIP модель | `openai/clip-vit-base-patch32` |
| Размер батча (Batch size) | 32 |
| Количество эпох (Epochs) | 10 |
| Learning Rate классификатора | 1e-3 |
| Learning Rate CLIP (при дообучении) | 1e-5 |
| Dropout | 0.3 |
| Доля валидационной выборки | 20% |
