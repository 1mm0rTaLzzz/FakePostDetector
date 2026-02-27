"""
Смоук-тесты — проверка прямого прохода модели, загрузки датасета и метрик.

Использование:
    python test_smoke.py
"""

import os
import sys
import tempfile
import shutil

import numpy as np
import pandas as pd
import torch
from PIL import Image

# Убедиться, что корень проекта находится в пути
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from models.fake_detector import FakeDetector
from utils import compute_metrics


def test_model_forward():
    """Прямой проход FakeDetector со случайными тензорами — проверка формы выхода."""
    print("[тест] Прямой проход модели … ", end="")
    model = FakeDetector(freeze_clip=True)
    model.eval()

    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 224, 224)
    input_ids = torch.randint(0, 49408, (batch_size, 77))
    attention_mask = torch.ones(batch_size, 77, dtype=torch.long)

    with torch.no_grad():
        logits = model(pixel_values, input_ids, attention_mask)

    assert logits.shape == (batch_size, config.NUM_CLASSES), (
        f"Ожидалось ({batch_size}, {config.NUM_CLASSES}), получено {logits.shape}"
    )
    print(f"OK  shape={logits.shape}")


def test_metrics():
    """compute_metrics возвращает ожидаемые значения для известных входных данных."""
    print("[тест] Метрики … ", end="")
    preds  = [1, 1, 0, 0, 1]
    labels = [1, 0, 0, 1, 1]

    m = compute_metrics(preds, labels)
    assert 0 < m["accuracy"] < 1
    assert 0 < m["f1"] < 1
    print(f"OK  acc={m['accuracy']:.2f}  f1={m['f1']:.2f}")


def test_dataset_getitem():
    """Создать крошечный фиктивный датасет и проверить выход __getitem__."""
    print("[тест] Датасет __getitem__ … ", end="")
    from data.dataset import FakedditDataset

    tmpdir = tempfile.mkdtemp()
    try:
        img_dir = os.path.join(tmpdir, "images")
        os.makedirs(img_dir, exist_ok=True)

        # Создать фиктивное изображение
        img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        img.save(os.path.join(img_dir, "test001.jpg"))

        # Создать фиктивный CSV
        df = pd.DataFrame({
            "id": ["test001"],
            "title": ["Красивая квартира с отличным видом"],
            "image_path": ["test001.jpg"],
            "label": [0],
        })
        csv_path = os.path.join(tmpdir, "test.csv")
        df.to_csv(csv_path, index=False)

        ds = FakedditDataset(csv_path=csv_path, images_dir=img_dir)
        sample = ds[0]

        assert "pixel_values" in sample and sample["pixel_values"].shape[0] == 3
        assert "input_ids" in sample
        assert "attention_mask" in sample
        assert "label" in sample
        print(f"OK  pixel_values={sample['pixel_values'].shape}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    print("=" * 50)
    print("  Детектор Фейковых Постов — Смоук Тесты")
    print("=" * 50)

    test_model_forward()
    test_metrics()
    test_dataset_getitem()

    print("\nВсе смоук-тесты пройдены!")
