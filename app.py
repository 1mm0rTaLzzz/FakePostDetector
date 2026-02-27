"""
Интерактивное демо на Gradio для Детектора Фейковых Постов.

Использование:
    python app.py
    python app.py --checkpoint checkpoints/best_model.pt --port 7860
"""

import argparse
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPProcessor
import gradio as gr

import config
from models.fake_detector import FakeDetector
from utils import load_checkpoint


# Глобальные переменные
model = None
processor = None
device = None


def load_model(checkpoint_path: str):
    """Загрузить модель FakeDetector из чекпоинта."""
    global model, processor, device
    device = config.DEVICE

    model = FakeDetector(freeze_clip=True).to(device)
    load_checkpoint(model, checkpoint_path, device=device)
    model.eval()

    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
    print(f"Модель загружена на {device}")


def predict(image: Image.Image, text: str):
    """
    Функция предсказания для Gradio.

    Возвращает:
        label_output : dict  — {метка: уверенность} для gr.Label
        info_text    : str   — дополнительная информация (сходство CLIP и т.д.)
    """
    if image is None or not text.strip():
        return {"Ошибка": 1.0}, "Пожалуйста, загрузите фото и введите текст объявления."

    image = image.convert("RGB")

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
        probs = F.softmax(logits, dim=-1)[0]

        # Сходство CLIP
        image_emb = F.normalize(FakeDetector._to_tensor(
            model.clip.get_image_features(pixel_values=pixel_values)
        ), dim=-1)
        text_emb = F.normalize(FakeDetector._to_tensor(
            model.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        ), dim=-1)
        similarity = F.cosine_similarity(image_emb, text_emb).item()

    label_dict = {
        "✅ Настоящее (Real)": float(probs[0]),
        "🚨 Фейк (Fake)": float(probs[1]),
    }

    info = (
        f"**CLIP-сходство** (изображение ↔ текст): `{similarity:.3f}`\n\n"
        f"Чем ниже CLIP-сходство, тем сильнее расхождение между фото и текстом."
    )

    return label_dict, info


def build_interface():
    """Сборка интерфейса Gradio Blocks."""
    with gr.Blocks(
        title="🔍 Детектор фейковых объявлений",
        theme=gr.themes.Soft(),
    ) as demo:

        gr.Markdown(
            "# 🔍 Детектор фейковых объявлений\n"
            "Загрузите **фото** квартиры / товара и вставьте **текст** объявления.\n"
            "Модель проверит, соответствует ли одно другому."
        )

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="📷 Фото объявления")
                text_input = gr.Textbox(
                    label="📝 Текст объявления",
                    placeholder="Уютная светлая студия в центре города…",
                    lines=3,
                )
                submit_btn = gr.Button("🔍 Проверить", variant="primary")

            with gr.Column(scale=1):
                label_output = gr.Label(label="Результат", num_top_classes=2)
                info_output = gr.Markdown(label="Подробности")

        submit_btn.click(
            fn=predict,
            inputs=[image_input, text_input],
            outputs=[label_output, info_output],
        )

        gr.Examples(
            examples=[
                ["examples/real_apartment.jpg", "Spacious two-bedroom apartment with natural light"],
                ["examples/dark_room.jpg", "Bright cozy studio in the city center"],
            ],
            inputs=[image_input, text_input],
            label="Примеры",
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="Демо Gradio для Детектора Фейковых Постов")
    parser.add_argument("--checkpoint", type=str, default=config.BEST_MODEL_PATH)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Создать публичную ссылку")
    args = parser.parse_args()

    load_model(args.checkpoint)
    demo = build_interface()
    demo.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
