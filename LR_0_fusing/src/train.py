"""
Обучение модели фузирования и бейзлайнов.

Запуск:
    python -m src.train --epochs 3 --batch_size 32
    python -m src.train --model fusion|image_only|text_only
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, f1_score, accuracy_score

from src.dataset import make_dataloaders, NUM_CLASSES
from src.model import FusionModel, ImageOnlyBaseline, TextOnlyBaseline


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    n_batches = 0

    for images, input_ids, attention_mask, labels in loader:
        images = images.to(device)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images, input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    for images, input_ids, attention_mask, labels in loader:
        images = images.to(device)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)

        logits = model(images, input_ids, attention_mask)
        preds = logits.argmax(dim=-1).cpu()

        all_preds.extend(preds.tolist())
        all_labels.extend(labels.tolist())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="macro")
    report = classification_report(
        all_labels, all_preds,
        target_names=[f"class_{i}" for i in range(NUM_CLASSES)],
        digits=3,
    )

    return acc, f1, report


def run_training(
    model_name: str = "fusion",
    epochs: int = 3,
    batch_size: int = 32,
    lr: float = 1e-3,
    num_workers: int = 4,
    output_dir: Path = Path("output"),
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # === Data ===
    train_loader, val_loader, tokenizer, transform = make_dataloaders(
        batch_size=batch_size, num_workers=num_workers
    )

    # === Model ===
    if model_name == "fusion":
        model = FusionModel(num_classes=NUM_CLASSES, d_model=256, n_heads=8, n_layers=1)
    elif model_name == "image_only":
        model = ImageOnlyBaseline(num_classes=NUM_CLASSES)
    elif model_name == "text_only":
        model = TextOnlyBaseline(num_classes=NUM_CLASSES)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    model = model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"Model: {model_name} | Trainable params: {n_trainable:,}")

    # === Optimizer & Loss ===
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    # === Training loop ===
    output_dir.mkdir(parents=True, exist_ok=True)
    best_f1 = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_acc, val_f1, report = evaluate(model, val_loader, device)
        elapsed = time.time() - t0

        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{epochs} | {elapsed:.0f}s")
        print(f"  Train loss: {train_loss:.4f}")
        print(f"  Val Acc:    {val_acc:.4f}")
        print(f"  Val F1:     {val_f1:.4f}")
        print(report)

        # Сохраняем лучшую модель
        if val_f1 > best_f1:
            best_f1 = val_f1
            save_path = output_dir / f"{model_name}_best.pt"
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_f1": val_f1,
                "val_acc": val_acc,
            }, save_path)
            print(f"  ★ Saved best model → {save_path}")

    print(f"\nDone. Best F1: {best_f1:.4f}")
    return best_f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="fusion",
                        choices=["fusion", "image_only", "text_only"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    run_training(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
    )
