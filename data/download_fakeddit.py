"""
Скачивание и подготовка чистого подмножества датасета Fakeddit.

Шаги:
    1. Скачать файл Fakeddit TSV с Google Drive (через gdown).
    2. Отфильтровать для бинарной классификации (реал=0 / фейк=1) с валидными URL.
    3. Скачать изображения параллельно.
    4. Сохранить очищенный CSV → data/fakeddit_clean.csv

Использование:
    python data/download_fakeddit.py                  # по умолчанию 50k примеров
    python data/download_fakeddit.py --n_samples 5000 # меньшее подмножество
"""

import argparse
import os
import sys
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config

# Источник Fakeddit TSV
# Публичный multimodal_train.tsv из репозитория Fakeddit GitHub
FAKEDDIT_TSV_URL = (
    "https://raw.githubusercontent.com/entitize/Fakeddit/master/public_data/"
    "multimodal_train.tsv"
)

# Куда скачивать сырой TSV
RAW_TSV_PATH = os.path.join(config.DATA_DIR, "multimodal_train.tsv")


def download_file(dest: str):
    """Скачать файл Fakeddit TSV с Google Drive с помощью gdown."""
    if os.path.exists(dest):
        print(f"[пропуск] {dest} уже существует")
        return
    
    file_id = "1XsOkD3yhxgWu8URMes0S9LVSwuFJ4pT6"  # ID для multimodal_train.tsv
    print(f"[загрузка] ID файла Google Drive: {file_id}")
    
    try:
        import gdown
        gdown.download(id=file_id, output=dest, quiet=False)
    except ImportError:
        print("\n[ошибка] для скачивания датасета требуется 'gdown'.")
        print("Пожалуйста, выполните: pip install gdown")
        sys.exit(1)


def download_image(row_tuple):
    """Скачать одно изображение. Возвращает (id, success)."""
    idx, row = row_tuple
    img_id = str(row["id"])
    url = row.get("image_url", "")
    if not url or not isinstance(url, str):
        # Запасной вариант: собрать URL изображения Reddit по id
        url = f"https://i.redd.it/{img_id}.jpg"

    dest = os.path.join(config.IMAGES_DIR, f"{img_id}.jpg")
    if os.path.exists(dest):
        return img_id, True
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200 and len(resp.content) > 1000:
            with open(dest, "wb") as f:
                f.write(resp.content)
            return img_id, True
    except Exception:
        pass
    return img_id, False


def main():
    parser = argparse.ArgumentParser(description="Скачать подмножество Fakeddit")
    parser.add_argument(
        "--n_samples",
        type=int,
        default=config.FAKEDDIT_SUBSET_SIZE,
        help="Количество примеров для сохранения",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Потоки параллельного скачивания",
    )
    args = parser.parse_args()

    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.IMAGES_DIR, exist_ok=True)

    # Скачиваем сырой TSV
    download_file(RAW_TSV_PATH)

    # Загружаем и отфильтровываем
    print("[загрузка] Чтение TSV …")
    df = pd.read_csv(RAW_TSV_PATH, sep="\t", low_memory=False)
    print(f"  Сырых строк: {len(df)}")

    # Оставляем только строки с заголовком и бинарной меткой фейка (2_way_label)
    required_cols = {"id", "clean_title", "2_way_label"}
    if not required_cols.issubset(df.columns):
        print(f"Доступные колонки: {list(df.columns)}")
        raise RuntimeError(f"Отсутствуют колонки: {required_cols - set(df.columns)}")

    if "title" in df.columns and "clean_title" in df.columns:
        df = df.drop(columns=["title"])
    
    df = df.rename(columns={"clean_title": "title", "2_way_label": "label"})
    df = df[df["title"].notna() & (df["title"].str.len() > 5)]
    df = df[df["label"].isin([0, 1])]

    # Балансировка классов
    n_per_class = args.n_samples // 2
    df_real = df[df["label"] == 0].sample(n=min(n_per_class, len(df[df["label"] == 0])), random_state=config.SEED)
    df_fake = df[df["label"] == 1].sample(n=min(n_per_class, len(df[df["label"] == 1])), random_state=config.SEED)
    df = pd.concat([df_real, df_fake]).sample(frac=1, random_state=config.SEED).reset_index(drop=True)
    print(f"  Отфильтрованное подмножество: {len(df)} строк  (реал={len(df_real)}, фейк={len(df_fake)})")

    # Скачивание изображений
    print(f"[картинки] Скачивание до {len(df)} изображений в {args.workers} потоков …")
    successes = []
    failures = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_image, (i, row)): i for i, row in df.iterrows()}
        for future in tqdm(as_completed(futures), total=len(futures)):
            img_id, ok = future.result()
            if ok:
                successes.append(img_id)
            else:
                failures += 1

    print(f"  Скачано: {len(successes)}  |  Ошибок: {failures}")

    # Оставляем строки только со скачанными изображениями
    success_set = set(successes)
    df["image_path"] = df["id"].apply(lambda x: f"{x}.jpg")
    df = df[df["id"].apply(lambda x: str(x) in success_set)].reset_index(drop=True)

    # Сохраняем очищенный CSV
    df[["id", "title", "image_path", "label"]].to_csv(config.CSV_PATH, index=False)
    print(f"[готово] Сохранено {len(df)} примеров → {config.CSV_PATH}")


if __name__ == "__main__":
    main()
