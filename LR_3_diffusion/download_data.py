"""Скачивает датасет Fashion-MNIST в /mnt/storage/pelse/fashion_mnist."""
from pathlib import Path
from torchvision import datasets

DATA_DIR = Path("/mnt/storage/pelse/fashion_mnist")
DATA_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

def main():
    train_ds = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True)
    test_ds = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True)
    print(f"Датасет Fashion-MNIST готов в {DATA_DIR}")
    print(f"Train: {len(train_ds)} | Test: {len(test_ds)} | Классов: {len(CLASS_NAMES)}")
    print("Классы:", dict(enumerate(CLASS_NAMES)))

if __name__ == "__main__":
    main()
