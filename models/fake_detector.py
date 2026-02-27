"""
FakeDetector — мультимодальный детектор фейков на основе CLIP.

Архитектура:
    Изображение ──► энкодер изображений CLIP ──► image_emb (512d) ──┐
                                                                    ├──► [Слияние] ──► [Классификатор] ──► фейк / реал
    Текст       ──► текстовый энкодер CLIP   ──► text_emb  (512d) ──┘

Слияние (Fusion) использует конкатенацию image_emb, text_emb и их косинусного сходства
(всего 1025d), чтобы классификатор явно видел кросс-модальное соответствие.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


class FakeDetector(nn.Module):
    """Мультимодальный детектор фейковых постов на основе замороженного бэкенда CLIP."""

    def __init__(
        self,
        clip_model_name: str = config.CLIP_MODEL_NAME,
        freeze_clip: bool = config.FREEZE_CLIP,
        hidden1: int = config.HIDDEN_DIM_1,
        hidden2: int = config.HIDDEN_DIM_2,
        num_classes: int = config.NUM_CLASSES,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()

        # ── Бэкенд CLIP ────────────────────────────────────────────────
        self.clip = CLIPModel.from_pretrained(clip_model_name)

        if freeze_clip:
            for param in self.clip.parameters():
                param.requires_grad = False

        embed_dim = self.clip.config.projection_dim  # 512 для базовой модели

        # ── Классификационная голова ──────────────────────────────────────────
        # Вход: image_emb (512) + text_emb (512) + cosine_sim (1) = 1025
        fusion_dim = embed_dim * 2 + 1

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, num_classes),
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _to_tensor(x):
        """Извлекает сырой тензор из выхода CLIP (совместимость с transformers ≥ 5.x)."""
        if isinstance(x, torch.Tensor):
            return x
        # BaseModelOutputWithPooling или похожий датакласс
        if hasattr(x, "pooler_output") and x.pooler_output is not None:
            return x.pooler_output
        if hasattr(x, "last_hidden_state"):
            return x.last_hidden_state[:, 0]
        raise TypeError(f"Неожиданный тип выхода CLIP: {type(x)}")

    # ------------------------------------------------------------------
    def forward(self, pixel_values, input_ids, attention_mask):
        """
        Аргументы:
            pixel_values : (B, 3, 224, 224) предобработанный тензор изображения
            input_ids    : (B, seq_len) токенизированный текст
            attention_mask: (B, seq_len)
        Возвращает:
            logits : (B, num_classes)
        """
        # Извлекаем и нормализуем эмбеддинги (как задумано в CLIP)
        image_emb = self._to_tensor(
            self.clip.get_image_features(pixel_values=pixel_values)
        )
        text_emb = self._to_tensor(
            self.clip.get_text_features(
                input_ids=input_ids, attention_mask=attention_mask
            )
        )

        image_emb = F.normalize(image_emb, dim=-1)
        text_emb = F.normalize(text_emb, dim=-1)

        # Косинусное сходство — явный сигнал кросс-модального совпадения
        similarity = F.cosine_similarity(image_emb, text_emb).unsqueeze(1)  # (B, 1)

        # Слияние: конкатенация всех признаков
        fused = torch.cat([image_emb, text_emb, similarity], dim=-1)  # (B, 1025)

        return self.classifier(fused)
