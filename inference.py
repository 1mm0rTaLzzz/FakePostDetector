"""
CLI-интерфейс для предсказания одного примера с помощью Детектора Фейковых Постов.

Использование:
    python inference.py --image photo.jpg --text "Уютная светлая студия в центре города"
    python inference.py --image photo.jpg --text "Уютная светлая студия" --checkpoint checkpoints/best_model.pt
"""

import argparse
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPProcessor

import config
from models.fake_detector import FakeDetector
from utils import load_checkpoint


LABEL_MAP = {0: "✅ REAL (текст соответствует фото)", 1: "🚨 FAKE (текст НЕ соответствует фото)"}


def predict(model, processor, image_path: str, text: str, device):
    """Выполнить предсказание. Возвращает (метка, уверенность, сходство)."""
    image = Image.open(image_path).convert("RGB")

    encoding = processor(
        text=text,
        images=image,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=config.MAX_TEXT_LENGTH,
    )

    pixel_values = encoding["pixel_values"].to(device)
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(pixel_values, input_ids, attention_mask)
        probs = F.softmax(logits, dim=-1)
        pred = probs.argmax(dim=-1).item()
        confidence = probs[0, pred].item()

        # Вычисляем сырое косинусное сходство CLIP для интерпретируемости
        image_emb = FakeDetector._to_tensor(
            model.clip.get_image_features(pixel_values=pixel_values)
        )
        text_emb = FakeDetector._to_tensor(
            model.clip.get_text_features(
                input_ids=input_ids, attention_mask=attention_mask
            )
        )
        image_emb = F.normalize(image_emb, dim=-1)
        text_emb = F.normalize(text_emb, dim=-1)
        similarity = F.cosine_similarity(image_emb, text_emb).item()

    return pred, confidence, similarity


def main():
    parser = argparse.ArgumentParser(description="Инференс детектирования фейков")
    parser.add_argument("--image", type=str, required=True, help="Путь к изображению")
    parser.add_argument("--text", type=str, required=True, help="Текст объявления")
    parser.add_argument("--checkpoint", type=str, default=config.BEST_MODEL_PATH)
    args = parser.parse_args()

    device = config.DEVICE
    print(f"Устройство: {device}")

    # Загрузка модели
    model = FakeDetector(freeze_clip=True).to(device)
    load_checkpoint(model, args.checkpoint, device=device)
    model.eval()

    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)

    # Предсказание
    label, confidence, similarity = predict(
        model, processor, args.image, args.text, device
    )

    print(f"\n{'='*50}")
    print(f"  Изображение: {args.image}")
    print(f"  Текст:       {args.text}")
    print(f"{'='*50}")
    print(f"  Результат:   {LABEL_MAP[label]}")
    print(f"  Уверенность: {confidence:.1%}")
    print(f"  Сходство CLIP (фото ↔ текст): {similarity:.3f}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
