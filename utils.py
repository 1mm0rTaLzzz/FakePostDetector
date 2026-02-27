"""
Вспомогательные функции — метрики, сохранение моделей (чекпоинты), воспроизводимость.
"""

import os
import random
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# Метрики

def compute_metrics(preds, labels):
    """
    Вычислить метрики классификации.

    Аргументы:
        preds  : list[int] или np.array предсказанных меток
        labels : list[int] или np.array истинных меток
    Возвращает:
        dict с accuracy, precision, recall, f1
    """
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="binary", zero_division=0),
        "recall": recall_score(labels, preds, average="binary", zero_division=0),
        "f1": f1_score(labels, preds, average="binary", zero_division=0),
    }


# Чекпоинты

def save_checkpoint(model, optimizer, epoch, val_loss, path):
    """Сохранить состояние модели + оптимизатора."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
        },
        path,
    )
    print(f"Чекпоинт сохранён → {path}")


def load_checkpoint(model, path, optimizer=None, device="cpu"):
    """
    Загрузить веса модели (и опционально оптимизатор) из чекпоинта.
    Возвращает словарь чекпоинта.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    print(f"Загружен чекпоинт из {path}  (эпоха {ckpt.get('epoch', '?')})")
    return ckpt


# Воспроизводимость

def set_seed(seed: int = 42):
    """Установить случайные seed для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
