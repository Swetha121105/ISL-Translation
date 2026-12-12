
from pathlib import Path
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset import create_dataloader, SPLIT_ROOT
from model import LandmarkCNNViT


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs" / "cnn_vit"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

NUM_CLASSES = 49
BATCH_SIZE = 16
EPOCHS = 50
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001
PATIENCE = 8
SEED = 42
NUM_WORKERS = 0

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# METRICS
# ============================================================

def run_epoch(model, loader, criterion, optimizer=None):
    """Run one training or validation epoch."""

    is_training = optimizer is not None
    model.train(is_training)

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for pose, hands, labels in loader:
        pose = pose.to(DEVICE)
        hands = hands.to(DEVICE)
        labels = labels.to(DEVICE)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            logits = model(pose, hands)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()

                # Helps avoid unusually large gradients.
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0,
                )

                optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (
            logits.argmax(dim=1) == labels
        ).sum().item()
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("DataLoader returned no samples.")

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples

    return average_loss, accuracy


# ============================================================
# MAIN TRAINING
# ============================================================

def main():
    set_seed()

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("CNN + VISION TRANSFORMER - ISL TRAINING")
    print("=" * 65)
    print(f"Device        : {DEVICE}")
    print(f"Epochs        : {EPOCHS}")
    print(f"Batch size    : {BATCH_SIZE}")
    print(f"Learning rate : {LEARNING_RATE}")
    print(f"Random seed   : {SEED}")

    if not SPLIT_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset split folder not found: {SPLIT_ROOT}"
        )

    with (SPLIT_ROOT / "class_mapping.json").open(
        "r",
        encoding="utf-8",
    ) as file:
        class_mapping = json.load(file)

    actual_num_classes = len(class_mapping)

    if actual_num_classes != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} classes, "
            f"but mapping contains {actual_num_classes}."
        )

    train_loader = create_dataloader(
        "train",
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )

    validation_loader = create_dataloader(
        "validation",
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    model = LandmarkCNNViT(
        num_classes=NUM_CLASSES,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer=optimizer,
        )

        validation_loss, validation_accuracy = run_epoch(
            model,
            validation_loader,
            criterion,
            optimizer=None,
        )

        scheduler.step(validation_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_seconds = time.time() - epoch_start

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
                "learning_rate": current_lr,
                "epoch_seconds": epoch_seconds,
            }
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train acc: {train_accuracy:.4f} | "
            f"Val loss: {validation_loss:.4f} | "
            f"Val acc: {validation_accuracy:.4f} | "
            f"LR: {current_lr:.6g} | "
            f"Time: {epoch_seconds:.1f}s"
        )

        # Save a checkpoint whenever validation loss improves.
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_validation_loss": best_validation_loss,
                "validation_accuracy": validation_accuracy,
                "class_mapping": class_mapping,
                "config": {
                    "num_classes": NUM_CLASSES,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "seed": SEED,
                },
            }

            torch.save(
                checkpoint,
                CHECKPOINT_DIR / "best_model.pt",
            )

            print("  -> Saved new best checkpoint.")

        else:
            epochs_without_improvement += 1

        # Save history after every epoch so progress is not lost.
        pd.DataFrame(history).to_csv(
            OUTPUT_DIR / "training_history.csv",
            index=False,
        )

        if epochs_without_improvement >= PATIENCE:
            print(
                f"\nEarly stopping: validation loss did not improve "
                f"for {PATIENCE} consecutive epochs."
            )
            break

    elapsed_minutes = (time.time() - start_time) / 60

    summary = {
        "device": str(DEVICE),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "elapsed_minutes": elapsed_minutes,
        "checkpoint": str(
            CHECKPOINT_DIR / "best_model.pt"
        ),
    }

    with (OUTPUT_DIR / "training_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n" + "=" * 65)
    print("TRAINING FINISHED")
    print("=" * 65)
    print(f"Epochs completed     : {len(history)}")
    print(f"Best epoch           : {best_epoch}")
    print(f"Best validation loss : {best_validation_loss:.4f}")
    print(f"Elapsed time         : {elapsed_minutes:.2f} minutes")
    print(f"Best model           : {CHECKPOINT_DIR / 'best_model.pt'}")
    print(f"Training history     : {OUTPUT_DIR / 'training_history.csv'}")
    print("=" * 65)


if __name__ == "__main__":
    main()
