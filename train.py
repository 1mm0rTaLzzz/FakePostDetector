"""
Скрипт обучения для Детектора Фейковых Постов.

Использование:
    python train.py                          # настройки по умолчанию из config.py
    python train.py --epochs 5 --batch_size 16 --lr 1e-3
    python train.py --unfreeze_clip          # дообучать в том числе и CLIP
"""

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from transformers import CLIPProcessor
from tqdm import tqdm

import config
from data.dataset import FakedditDataset
from models.fake_detector import FakeDetector
from utils import compute_metrics, save_checkpoint, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Обучение Детектора Фейковых Постов")
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch_size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=config.CLASSIFIER_LR)
    p.add_argument("--clip_lr", type=float, default=config.CLIP_LR)
    p.add_argument("--unfreeze_clip", action="store_true",
                    help="Дообучать бэкенд CLIP (по умолчанию: заморожен)")
    p.add_argument("--num_workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--seed", type=int, default=config.SEED)
    return p.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in tqdm(loader, desc="  обучение", leave=False):
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad()
        logits = model(pixel_values, input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(all_preds, all_labels)
    return avg_loss, metrics


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in tqdm(loader, desc="  валид.  ", leave=False):
        pixel_values = batch["pixel_values"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        logits = model(pixel_values, input_ids, attention_mask)
        loss = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_metrics(all_preds, all_labels)
    return avg_loss, metrics


def main():
    args = parse_args()
    set_seed(args.seed)
    device = config.DEVICE
    print(f"Устройство: {device}")

    # Датасет и загрузчики данных
    processor = CLIPProcessor.from_pretrained(config.CLIP_MODEL_NAME)
    dataset = FakedditDataset(
        csv_path=config.CSV_PATH,
        images_dir=config.IMAGES_DIR,
        processor=processor,
    )

    val_size = int(len(dataset) * config.VAL_SPLIT)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    print(f"Обучение: {train_size}  |  Валидация: {val_size}")

    # Модель
    freeze_clip = not args.unfreeze_clip
    model = FakeDetector(freeze_clip=freeze_clip).to(device)

    # Оптимизатор — две группы параметров
    classifier_params = list(model.classifier.parameters())
    if freeze_clip:
        optimizer = torch.optim.AdamW(
            classifier_params, lr=args.lr, weight_decay=config.WEIGHT_DECAY
        )
    else:
        clip_params = list(model.clip.parameters())
        optimizer = torch.optim.AdamW([
            {"params": clip_params, "lr": args.clip_lr},
            {"params": classifier_params, "lr": args.lr},
        ], weight_decay=config.WEIGHT_DECAY)

    criterion = nn.CrossEntropyLoss()

    # Цикл обучения
    best_val_loss = float("inf")
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Обучение на {args.epochs} эпох  |  CLIP заморожен: {freeze_clip}")
    print(f"{'='*60}\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_m = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_m = validate(model, val_loader, criterion, device)

        elapsed = time.time() - t0
        improved = "★" if val_loss < best_val_loss else " "

        print(
            f"Эпоха {epoch:02d}/{args.epochs} ({elapsed:.0f}с) {improved} │ "
            f"Обуч   loss {train_loss:.4f}  acc {train_m['accuracy']:.3f}  f1 {train_m['f1']:.3f} │ "
            f"Валид. loss {val_loss:.4f}  acc {val_m['accuracy']:.3f}  f1 {val_m['f1']:.3f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, config.BEST_MODEL_PATH)

    print(f"\n✓ Обучение завершено.  Лучший val loss: {best_val_loss:.4f}")
    print(f"  Чекпоинт: {config.BEST_MODEL_PATH}")


if __name__ == "__main__":
    main()
