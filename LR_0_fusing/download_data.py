"""Скачивает нужные файлы Avito Demand Prediction в /mnt/storage/pelse/."""
import subprocess
from pathlib import Path

DATA_DIR = Path("/mnt/storage/pelse")
DATA_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "train.csv",
    "train_jpg_0.zip",
]

for fname in FILES:
    target = DATA_DIR / fname
    if target.exists():
        print(f"Уже есть: {target}")
        continue
    print(f"Скачиваю {fname}...")
    subprocess.run(
        ["kaggle", "competitions", "download",
         "-c", "avito-demand-prediction",
         "-f", fname,
         "-p", str(DATA_DIR)],
        check=True,
    )
    print(f"Готово: {target}")

print("\nВсе файлы на месте.")