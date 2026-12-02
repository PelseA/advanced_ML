"""
Dataset для задачи классификации категории объявления Авито.
"""

from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
from transformers import BertTokenizerFast
from torchvision import transforms
from sklearn.model_selection import train_test_split

# === Конфигурация ===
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

NUM_CLASSES = len(TARGET_CATEGORIES)                               # количество выходных нейронов (категории, которые модель должна различат)
CAT_TO_ID = {cat: i for i, cat in enumerate(TARGET_CATEGORIES)}
ID_TO_CAT = {i: cat for i, cat in enumerate(TARGET_CATEGORIES)}

MAX_TEXT_LEN = 128         # текст обрезаем/дополняем до 128 токенов (BERT window)
IMAGE_SIZE = 224           # CLIP ожидает вход 224×224, CLIP ViT обучался на картинках размером ровно 224×224 пикселя


"""
Это среднее и стандартное отклонение по каналам R, G, B, вычисленные на обучающей выборке CLIP (LAION-400M). 
Зачем: CLIP обучался на данных, нормализованных именно этими значениями. Если мы подадим ему «сырые» пиксели (0–1), распределение будет другим и качество признаков упадёт. 
Нормализация `(x - mean) / std` приводит картинки к тому же масштабу, на котором CLIP «понимает» мир. 
Это фиксированные константы из [репозитория OpenAI CLIP](https://github.com/openai/CLIP/blob/main/clip/model.py) — их не считают заново.
"""
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]    
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def _get_image_transform():
    return transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.CenterCrop(IMAGE_SIZE),    # вырезать из центра (не искажает пропорции, не растягивает )
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),  # нормализация как в CLIP
    ])


def build_image_index(images_dir: Path = IMAGES_DIR) -> dict[str, Path]:
    """Один раз сканирует папку с картинками и строит словарь {image_id: Path}."""
    print(f"Индексирую картинки в {images_dir} ...")
    index = {p.stem: p for p in images_dir.rglob("*.jpg")}
    print(f"  Найдено файлов .jpg на диске: {len(index):_}")
    return index


def load_dataframe(
    csv_path: Path = CSV_PATH,
    image_index: Optional[dict[str, Path]] = None,
) -> pd.DataFrame:
    """Загружает train.csv и оставляет только строки с реальными фото и текстом."""
    print(f"Читаю {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"  Всего строк: {len(df):_}")

    df = df[df["category_name"].isin(TARGET_CATEGORIES)].copy()              # только 8 категорий
    print(f"  После фильтра по 8 категориям: {len(df):_}")

    df = df[df["image"].notna()].copy()                                      # только с картинкой
    df["image"] = df["image"].astype(str)

    # Оставляем ТОЛЬКО объявления, чьи картинки реально распакованы на диск
    if image_index is not None:
        df["image_path"] = df["image"].map(image_index)                      # сопоставляем id → путь на диске
        df = df[df["image_path"].notna()].copy()                             # оставляем только существующие файлы
        print(f"  С реальным файлом картинки на диске: {len(df):_}")

    df["label"] = df["category_name"].map(CAT_TO_ID)                             # строка → int
    df["text"] = df["title"].fillna("") + " . " + df["description"].fillna("")   # склеиваем заголовок+описание
    df = df[df["text"].str.strip().ne("")]                                       # убираем пустой текст
    print(f"  С непустым текстом: {len(df):_}")

    return df.reset_index(drop=True)


class AvitoFusionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, transform):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer           # RuBERTa tokenizer
        self.transform = transform           

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = row["image_path"]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))

        image = self.transform(image)

        encoding = self.tokenizer(
            row["text"],
            max_length=MAX_TEXT_LEN,
            padding="max_length",      # дополняем до 128 токенов
            truncation=True,           # длиннее — обрезаем
            return_tensors=None,
        )
        input_ids = torch.tensor(encoding["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(encoding["attention_mask"], dtype=torch.long)
        label = torch.tensor(row["label"], dtype=torch.long)

        return image, input_ids, attention_mask, label


def make_dataloaders(
    batch_size: int = 32,
    num_workers: int = 4,
    val_fraction: float = 0.1,            # 10% - val
    max_samples: Optional[int] = None,
    seed: int = 42,
):
    """
    Строит train/val DataLoaders.
    Если задан max_samples (например, 5000), стратифицированно ограничивает выборку.
    """
    transform = _get_image_transform()
    tokenizer = BertTokenizerFast.from_pretrained("ai-forever/ruBert-base")

    image_index = build_image_index(IMAGES_DIR)
    df = load_dataframe(CSV_PATH, image_index=image_index)

    if max_samples is not None and len(df) > max_samples:
        df, _ = train_test_split(
            df,
            train_size=max_samples,
            random_state=seed,
            stratify=df["label"],
        )
        df = df.reset_index(drop=True)
        print(f"  Ограничено до max_samples={len(df):_} (стратифицированно)")

    # Split train/val 90/10, стратифицированно (чтобы в каждом сплите были все 8 категорий)
    train_df, val_df = train_test_split(
        df, test_size=val_fraction, random_state=seed, stratify=df["label"]
    )
    print(f"\nTrain: {len(train_df):_} | Val: {len(val_df):_}")

    train_ds = AvitoFusionDataset(train_df, tokenizer, transform)
    val_ds = AvitoFusionDataset(val_df, tokenizer, transform)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, val_loader, tokenizer, transform
