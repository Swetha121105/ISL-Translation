
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parent.parent
SPLIT_ROOT = ROOT / "dataset" / "processed" / "splits"
DEFAULT_BATCH_SIZE = 16


class ISLLandmarkDataset(Dataset):
    """Load pose and hand landmarks for ISL word classification."""

    def __init__(self, csv_path, class_mapping_path=None):
        self.csv_path = Path(csv_path)

        if not self.csv_path.is_absolute():
            self.csv_path = ROOT / self.csv_path

        self.data = pd.read_csv(self.csv_path)

        if class_mapping_path is None:
            class_mapping_path = SPLIT_ROOT / "class_mapping.json"
        else:
            class_mapping_path = Path(class_mapping_path)
            if not class_mapping_path.is_absolute():
                class_mapping_path = ROOT / class_mapping_path

        with open(class_mapping_path, "r", encoding="utf-8") as file:
            self.class_mapping = json.load(file)

        required_columns = {"landmark_path", "label"}
        missing_columns = required_columns - set(self.data.columns)

        if missing_columns:
            raise ValueError(
                f"Missing CSV columns: {sorted(missing_columns)}"
            )

        unknown_labels = set(self.data["label"]) - set(self.class_mapping)

        if unknown_labels:
            raise ValueError(
                f"Labels missing from class mapping: {sorted(unknown_labels)}"
            )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]

        landmark_path = ROOT / str(row["landmark_path"])
        label = str(row["label"])

        if not landmark_path.is_file():
            raise FileNotFoundError(
                f"Landmark file not found: {landmark_path}"
            )

        with np.load(landmark_path, allow_pickle=False) as data:
            pose = data["pose"].astype(np.float32)
            hands = data["hands"].astype(np.float32)

        if pose.shape != (32, 33, 5):
            raise ValueError(
                f"Unexpected pose shape in {landmark_path}: {pose.shape}"
            )

        if hands.shape != (32, 2, 21, 3):
            raise ValueError(
                f"Unexpected hand shape in {landmark_path}: {hands.shape}"
            )

        # Reject invalid numerical values instead of silently training on them.
        if not np.isfinite(pose).all() or not np.isfinite(hands).all():
            raise ValueError(
                f"Non-finite landmark values in {landmark_path}"
            )

        # Missing detections are already represented by zeros.
        # Keep these zeros; do not invent hand coordinates.
        pose_tensor = torch.from_numpy(pose)
        hands_tensor = torch.from_numpy(hands)

        target = torch.tensor(
            self.class_mapping[label],
            dtype=torch.long,
        )

        return pose_tensor, hands_tensor, target


def create_dataloader(
    split_name,
    batch_size=DEFAULT_BATCH_SIZE,
    shuffle=None,
    num_workers=0,
):
    """Create a DataLoader for train, validation, or test."""

    if split_name not in {"train", "validation", "test"}:
        raise ValueError(
            "split_name must be 'train', 'validation', or 'test'"
        )

    csv_path = SPLIT_ROOT / f"{split_name}.csv"
    dataset = ISLLandmarkDataset(csv_path)

    if shuffle is None:
        shuffle = split_name == "train"

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )

    return loader


if __name__ == "__main__":
    print("Testing ISL landmark data loader...")

    for split_name in ("train", "validation", "test"):
        loader = create_dataloader(
            split_name,
            batch_size=4,
            num_workers=0,
        )

        print(f"\n{split_name.title()} samples: {len(loader.dataset)}")

        pose, hands, labels = next(iter(loader))

        print("Pose batch shape :", tuple(pose.shape))
        print("Hands batch shape:", tuple(hands.shape))
        print("Labels shape     :", tuple(labels.shape))
        print("Label IDs        :", labels.tolist())

    print("\nData loader test successful.")
