
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs" / "cnn_vit"
HISTORY_PATH = OUTPUT_DIR / "training_history.csv"


def main():
    if not HISTORY_PATH.exists():
        raise FileNotFoundError(
            f"Training history not found: {HISTORY_PATH}"
        )

    history = pd.read_csv(HISTORY_PATH)

    required_columns = {
        "epoch",
        "train_loss",
        "train_accuracy",
        "validation_loss",
        "validation_accuracy",
    }

    missing = required_columns - set(history.columns)

    if missing:
        raise ValueError(
            f"Missing columns in training_history.csv: {missing}\n"
            f"Available columns: {list(history.columns)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    epochs = history["epoch"]

    # Graph 1: Training and validation accuracy
    plt.figure(figsize=(9, 5))
    plt.plot(
        epochs,
        history["train_accuracy"] * 100,
        label="Training Accuracy",
    )
    plt.plot(
        epochs,
        history["validation_accuracy"] * 100,
        label="Validation Accuracy",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    accuracy_path = OUTPUT_DIR / "accuracy_curve.png"
    plt.savefig(accuracy_path, dpi=200)
    plt.close()

    # Graph 2: Training and validation loss
    plt.figure(figsize=(9, 5))
    plt.plot(
        epochs,
        history["train_loss"],
        label="Training Loss",
    )
    plt.plot(
        epochs,
        history["validation_loss"],
        label="Validation Loss",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    loss_path = OUTPUT_DIR / "loss_curve.png"
    plt.savefig(loss_path, dpi=200)
    plt.close()

    print("=" * 55)
    print("TRAINING GRAPHS CREATED SUCCESSFULLY")
    print("=" * 55)
    print(f"Accuracy graph: {accuracy_path}")
    print(f"Loss graph    : {loss_path}")
    print(f"Epochs plotted: {len(history)}")
    print("=" * 55)


if __name__ == "__main__":
    main()
