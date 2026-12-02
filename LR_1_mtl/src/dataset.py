"""
Multi-Task Dataset для Avito:
1) category_name -> label (0..7)
2) deal_probability -> float [0, 1]
3) price -> нормализованный log1p(price) + маска валидности price_mask
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import BertTokenizerFast
from torchvision import transforms
from sklearn.model_selection import train_test_split

DATA_DIR = Path("/mnt/storage/pelse/avito-demand-prediction")
IMAGES_DIR = Path("/mnt/storage/pelse/images")
CSV_PATH = DATA_DIR / "train.csv"

TARGET_CATEGORIES = [
    "Оборудование для бизнеса",
    "Ремонт и строительство",
    "Мебель и интерьер",
    "Красота и здоровье",
    "Бытовая техника",
    "Товары для компьютера",
    "Ноутбуки",
    "Посуда и товары для кухни",
]

NUM_CLASSES = len(TARGET_CATEGORIES)
CAT_TO_ID = {cat: i for i, cat in enumerate(TARGET_CATEGORIES)}
ID_TO_CAT = {i: cat for i, cat in enumerate(TARGET_CATEGORIES)}

MAX_TEXT_LEN = 128
IMAGE_SIZE = 224

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def _get_image_transform():
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def build_image_index(images_dir: Path = IMAGES_DIR) -> dict[str, Path]:
    print(f"Индексирую картинки в {images_dir} ...")
    index = {p.stem: p for p in images_dir.rglob("*.jpg")}
    print(f"  Найдено файлов .jpg на диске: {len(index):_}")
    return index


def load_mtl_dataframe(
    csv_path: Path = CSV_PATH,
    image_index: Optional[dict[str, Path]] = None,
) -> pd.DataFrame:
    print(f"Читаю {csv_path} ...")
    df = pd.read_csv(csv_path)

    df = df[df["category_name"].isin(TARGET_CATEGORIES)].copy()
    df = df[df["image"].notna()].copy()
    df["image"] = df["image"].astype(str)

    if image_index is not None:
        df["image_path"] = df["image"].map(image_index)
        df = df[df["image_path"].notna()].copy()

    df["label"] = df["category_name"].map(CAT_TO_ID)
    df["text"] = df["title"].fillna("") + " . " + df["description"].fillna("")
    df = df[df["text"].str.strip().ne("")].copy()

    # --- Таргет 2: deal_probability ---
    df["deal_probability"] = df["deal_probability"].fillna(0.0).astype(np.float32)

    # --- Таргет 3: price (логарифмируем; где NaN или <=0, ставим маску 0) ---
    valid_price = df["price"].notna() & (df["price"] > 0)
    df["price_mask"] = valid_price.astype(np.float32)
    df["log_price"] = np.where(valid_price, np.log1p(df["price"].clip(lower=0)), 0.0).astype(np.float32)

    print(f"  Итого для MTL: {len(df):_} объявлений (с валидной ценой: {valid_price.mean():.1%})")
    return df.reset_index(drop=True)


class AvitoMTLDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, transform):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        try:
            image = Image.open(row["image_path"]).convert("RGB")
        except Exception:
            image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
        image = self.transform(image)

        encoding = self.tokenizer(
            row["text"],
            max_length=MAX_TEXT_LEN,
            padding="max_length",
            truncation=True,
            return_tensors=None,
        )

        return {
            "image": image,
            "input_ids": torch.tensor(encoding["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoding["attention_mask"], dtype=torch.long),
            "label": torch.tensor(row["label"], dtype=torch.long),
            "deal_prob": torch.tensor(row["deal_probability"], dtype=torch.float32),
            "log_price": torch.tensor(row["log_price"], dtype=torch.float32),
            "price_mask": torch.tensor(row["price_mask"], dtype=torch.float32),
        }


def make_mtl_dataloaders(
    batch_size: int = 64,
    num_workers: int = 4,
    val_fraction: float = 0.1,
    max_samples: Optional[int] = None,
    seed: int = 42,
):
    transform = _get_image_transform()
    tokenizer = BertTokenizerFast.from_pretrained("ai-forever/ruBert-base")

    image_index = build_image_index(IMAGES_DIR)
    df = load_mtl_dataframe(CSV_PATH, image_index=image_index)

    if max_samples is not None and len(df) > max_samples:
        df, _ = train_test_split(
            df, train_size=max_samples, random_state=seed, stratify=df["label"]
        )
        df = df.reset_index(drop=True)
        print(f"  Ограничено до max_samples={len(df):_}")

    train_df, val_df = train_test_split(
        df, test_size=val_fraction, random_state=seed, stratify=df["label"]
    )

    # Нормализуем log_price строго по статистикам train (без утечки данных!)
    valid_train_prices = train_df.loc[train_df["price_mask"] > 0, "log_price"]
    price_mean = float(valid_train_prices.mean())
    price_std = float(valid_train_prices.std())

    for part in (train_df, val_df):
        part["log_price"] = np.where(
            part["price_mask"] > 0,
            (part["log_price"] - price_mean) / price_std,
            0.0,
        ).astype(np.float32)

    print(f"Train: {len(train_df):_} | Val: {len(val_df):_} | log_price mean={price_mean:.2f}, std={price_std:.2f}")

    train_ds = AvitoMTLDataset(train_df, tokenizer, transform)
    val_ds = AvitoMTLDataset(val_df, tokenizer, transform)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    price_stats = {"mean": price_mean, "std": price_std}
    return train_loader, val_loader, price_stats
