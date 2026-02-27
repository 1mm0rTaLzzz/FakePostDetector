"""
Централизованная конфигурация для проекта "Детектор фейковых постов".
Все гиперпараметры, пути и настройки устройств хранятся здесь.
"""

import os
import torch

# Пути
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
CSV_PATH = os.path.join(DATA_DIR, "fakeddit_clean.csv")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pt")

# Модель
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_EMBED_DIM = 512          # Размерность выходных эмбеддингов CLIP
FUSION_DIM = CLIP_EMBED_DIM * 2 + 1   # 1025 = фото(512) + текст(512) + сходство(1)
HIDDEN_DIM_1 = 256
HIDDEN_DIM_2 = 64
NUM_CLASSES = 2               # фейк / не-фейк
DROPOUT = 0.3

# Обучение
EPOCHS = 10
BATCH_SIZE = 32
CLASSIFIER_LR = 1e-3
CLIP_LR = 1e-5                # используется только если FREEZE_CLIP = False
FREEZE_CLIP = True            # заморозить веса CLIP по умолчанию
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.2               # 80 / 20 разделение на обучение и валидацию
NUM_WORKERS = 2
MAX_TEXT_LENGTH = 77          # максимальная длина токенизатора CLIP

# Датасет
FAKEDDIT_SUBSET_SIZE = 50_000 # количество случайных сэмплов из оригинального Fakeddit
SEED = 42

# Устройство
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
