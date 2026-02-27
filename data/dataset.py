"""
FakedditDataset — PyTorch Dataset для мультимодального датасета Fakeddit.

Каждый пример возвращает:
    pixel_values  : (3, 224, 224)  — предобработанное изображение для CLIP
    input_ids     : (seq_len,)     — токенизированный заголовок
    attention_mask : (seq_len,)
    label         : int (0 = реал, 1 = фейк)
"""

import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import CLIPProcessor

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class FakedditDataset(Dataset):
    """Загружает пары изображение–текст из очищенного CSV датасета Fakeddit."""

    def __init__(
        self,
        csv_path: str = config.CSV_PATH,
        images_dir: str = config.IMAGES_DIR,
        processor: CLIPProcessor = None,
        max_length: int = config.MAX_TEXT_LENGTH,
    ):
        self.df = pd.read_csv(csv_path)
        self.images_dir = images_dir
        self.max_length = max_length

        if processor is None:
            self.processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
        else:
            self.processor = processor

        # Предварительная фильтрация: оставить только те строки, для которых существует файл изображения
        self.df["full_path"] = self.df["image_path"].apply(
            lambda p: os.path.join(self.images_dir, p) if not os.path.isabs(p) else p
        )
        self.df = self.df[self.df["full_path"].apply(os.path.exists)].reset_index(drop=True)

        print(f"[FakedditDataset] Загружено {len(self.df)} валидных примеров из {csv_path}")

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.df)

    # ------------------------------------------------------------------
    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # ── Изображение ─────────────────────────────────────────────────────
        try:
            image = Image.open(row["full_path"]).convert("RGB")
        except Exception:
            # Поврежденное изображение → вернуть следующий валидный пример
            return self.__getitem__((idx + 1) % len(self))

        # ── Текст ──────────────────────────────────────────────────────
        title = str(row["title"]) if pd.notna(row["title"]) else ""

        # ── Предобработка через процессор CLIP ─────────────────────────────
        encoding = self.processor(
            text=title,
            images=image,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
        )

        return {
            "pixel_values": encoding["pixel_values"].squeeze(0),      # (3, 224, 224)
            "input_ids": encoding["input_ids"].squeeze(0),             # (seq_len,)
            "attention_mask": encoding["attention_mask"].squeeze(0),    # (seq_len,)
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
        }
