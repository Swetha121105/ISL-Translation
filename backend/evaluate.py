
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
import matplotlib.pyplot as plt

from dataset import create_dataloader, SPLIT_ROOT
from model import LandmarkCNNViT


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs" / "cnn_vit"
CHECKPOINT_PATH = (
    OUTPUT_DIR / "checkpoints" / "best_model.pt"
)
BATCH_SIZE = 16

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def get_class_names(mapping, num_classes):
    """Support either label-to-index or index-to-label mappings."""
    if all(isinstance(v, int) for v in mapping.values()):
        names = {
            int(index): str(label)
            for label, index in mapping.items()
        }
    else:
        names = {
            int(index): str(label)
            for index, label in mapping.items()
        }

    missing = set(range(num_classes)) - set(names)
    if missing:
        raise ValueError(
            f"Class mapping is missing indices: {sorted(missing)}"
        )

    return [names[i] for i in range(num_classes)]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Best checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("=" * 65)
    print("CNN + TRANSFORMER - TEST SET EVALUATION")
    print("=" * 65)
    print(f"Device: {DEVICE}")
    print("Loading the best saved model...")

    # Load the checkpoint created by our own training script.
    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=False,
        )
    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
        )

    class_mapping = checkpoint["class_mapping"]
    num_classes = len(class_mapping)
    class_names = get_class_names(
        class_mapping, num_classes
    )

    model = LandmarkCNNViT(
        num_classes=num_classes
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    print(f"Best training epoch: {checkpoint['epoch']}")
    print(f"Number of classes: {num_classes}")
    print("Loading the test dataset...")

    # The test split is used only for final evaluation.
    test_loader = create_dataloader(
        "test",
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for batch_index, (pose, hands, labels) in enumerate(
            test_loader, start=1
        ):
            pose = pose.to(DEVICE)
            hands = hands.to(DEVICE)

            logits = model(pose, hands)
            predictions = torch.argmax(logits, dim=1)

            all_labels.extend(labels.cpu().numpy().tolist())
            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

            print(
                f"\rEvaluated batches: {batch_index}",
                end="",
                flush=True,
            )

    print()

    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.asarray(all_predictions, dtype=int)

    if len(y_true) == 0:
        raise RuntimeError("The test dataset is empty.")

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, average="macro", zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, average="macro", zero_division=0
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
    )

    # Save the numerical confusion matrix.
    cm_df = pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names,
    )
    cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    # Save a visual confusion matrix.
    fig, ax = plt.subplots(figsize=(20, 18))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title("Confusion Matrix - ISL Test Dataset")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    tick_positions = np.arange(num_classes)
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(
        class_names, rotation=90, fontsize=7
    )
    ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Save overall test metrics.
    metrics = {
        "test_samples": int(len(y_true)),
        "number_of_classes": int(num_classes),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "test_accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1_score": float(f1),
    }

    with (
        OUTPUT_DIR / "test_metrics.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Save predictions for later error analysis.
    predictions_df = pd.DataFrame({
        "actual_index": y_true,
        "actual_label": [class_names[i] for i in y_true],
        "predicted_index": y_pred,
        "predicted_label": [class_names[i] for i in y_pred],
        "correct": y_true == y_pred,
    })
    predictions_df.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 65)
    print("TEST EVALUATION COMPLETE")
    print("=" * 65)
    print(f"Test samples       : {len(y_true)}")
    print(f"Best checkpoint   : Epoch {checkpoint['epoch']}")
    print(f"Test accuracy     : {accuracy * 100:.2f}%")
    print(f"Macro precision   : {precision * 100:.2f}%")
    print(f"Macro recall      : {recall * 100:.2f}%")
    print(f"Macro F1-score    : {f1 * 100:.2f}%")
    print("\nSaved files:")
    print(f"  {OUTPUT_DIR / 'test_metrics.json'}")
    print(f"  {OUTPUT_DIR / 'classification_report.csv'}")
    print(f"  {OUTPUT_DIR / 'confusion_matrix.csv'}")
    print(f"  {OUTPUT_DIR / 'confusion_matrix.png'}")
    print(f"  {OUTPUT_DIR / 'test_predictions.csv'}")
    print("=" * 65)


if __name__ == "__main__":
    main()
