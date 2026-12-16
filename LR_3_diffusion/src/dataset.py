"""Загрузка Fashion-MNIST и подготовка DataLoader-ов в диапазоне [-1, 1]."""
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATA_DIR = Path("/mnt/storage/pelse/fashion_mnist")

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

def get_dataloaders(
    data_dir: Path = DATA_DIR,
    batch_size: int = 256,                  # 256 картинок за шаг обучения
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """
    Возвращает train_loader и test_loader.
    Изображения переводятся из [0, 1] в [-1, 1], что является стандартом для DDPM.
    """
    # transforms.Compose - конвейер последовательной обработки каждой картинки перед подачей в нейросеть
    transform = transforms.Compose([
        transforms.ToTensor(),       # из формата PIL (пиксели 0..255, размер (28, 28)) в тензор PyTorch формата (1, 28, 28) с значениями в диапазоне [0.0, 1.0]
        transforms.Normalize((0.5,), (0.5,)),  # перевод диапазон значений из [0, 1] в [-1, 1]
    ])

    train_ds = datasets.FashionMNIST(root=str(data_dir), train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root=str(data_dir), train=False, download=True, transform=transform)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,                 # перемешивает примеры на каждой эпохе, чтобы батчи были разнообразными и градиентный спуск не зацикливался
        num_workers=num_workers,      # параллельно подготавливает следующие батчи в 2 фоновых потоках CPU, пока GPU занят вычислениями
        pin_memory=True,              # размещает батчи в закреплённой (page-locked) оперативной памяти, ускоряя их копирование на видеокарту GTX 1080 Ti
        drop_last=True,               # отбрасывает последний неполный батч (если 60 000 не делится нацело на 256), чтобы все батчи имели одинаковый размер
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader
