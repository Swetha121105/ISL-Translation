
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = ROOT / "dataset" / "amrita_slr"
LANDMARK_ROOT = (
    ROOT / "dataset" / "processed" / "landmarks_complete"
)
OUTPUT_ROOT = ROOT / "dataset" / "processed" / "splits"

RANDOM_SEED = 42

# Approximate proportions: 70% training, 15% validation, 15% test.
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".m4v"}

LABEL_CORRECTIONS = {
    "tommorow": "tomorrow",
    "umberlla": "umbrella",
}


# ============================================================
# HELPERS
# ============================================================

def get_label(video_path):
    """Get the class name from a numbered class directory."""

    import re

    for parent in video_path.parents:
        if parent == DATASET_ROOT.parent:
            break

        match = re.match(
            r"^\s*\d+\s*[._-]\s*(.+?)\s*$",
            parent.name,
        )

        if match:
            label = match.group(1).strip().lower()
            return LABEL_CORRECTIONS.get(label, label)

        if parent == DATASET_ROOT:
            break

    label = video_path.parent.name.strip().lower()
    return LABEL_CORRECTIONS.get(label, label)


def get_landmark_path(video_path):
    """Match each video to its unique extracted NPZ file."""

    relative_path = video_path.relative_to(DATASET_ROOT)

    return LANDMARK_ROOT / Path(
        str(relative_path) + ".npz"
    )


def has_detected_landmarks(array):
    """Return True if at least one landmark value is nonzero."""

    return bool(np.any(array != 0))


# ============================================================
# BUILD METADATA
# ============================================================

def build_metadata():
    videos = sorted(
        [
            path
            for path in DATASET_ROOT.rglob("*")
            if path.is_file()
            and path.suffix.lower() in VIDEO_EXTENSIONS
        ],
        key=lambda path: str(path).lower(),
    )

    if not videos:
        raise RuntimeError(
            f"No source videos found in {DATASET_ROOT}"
        )

    records = []
    missing_files = []
    invalid_files = []

    print(f"Source videos found: {len(videos)}")
    print("Reading extracted landmarks...")

    for index, video_path in enumerate(videos, start=1):
        relative_video = video_path.relative_to(
            DATASET_ROOT
        ).as_posix()

        label = get_label(video_path)
        landmark_path = get_landmark_path(video_path)

        if not landmark_path.is_file():
            missing_files.append(relative_video)
            continue

        try:
            with np.load(
                landmark_path,
                allow_pickle=False,
            ) as data:
                pose = data["pose"]
                hands = data["hands"]

                if pose.shape != (32, 33, 5):
                    raise ValueError(
                        f"Unexpected pose shape: {pose.shape}"
                    )

                if hands.shape != (32, 2, 21, 3):
                    raise ValueError(
                        f"Unexpected hand shape: {hands.shape}"
                    )

                if not np.isfinite(pose).all():
                    raise ValueError(
                        "Pose contains NaN or infinity"
                    )

                if not np.isfinite(hands).all():
                    raise ValueError(
                        "Hands contain NaN or infinity"
                    )

                pose_detected = has_detected_landmarks(pose)
                hands_detected = has_detected_landmarks(hands)

                records.append(
                    {
                        "video_path": relative_video,
                        "landmark_path": landmark_path.relative_to(
                            ROOT
                        ).as_posix(),
                        "label": label,
                        "pose_available": pose_detected,
                        "hands_available": hands_detected,
                    }
                )

        except Exception as error:
            invalid_files.append(
                f"{relative_video}: {error}"
            )

        if index % 100 == 0:
            print(f"Checked {index}/{len(videos)} videos")

    if missing_files or invalid_files:
        print("\nDATA QUALITY ERRORS")

        for item in missing_files[:10]:
            print(f"Missing landmark file: {item}")

        for item in invalid_files[:10]:
            print(f"Invalid landmark file: {item}")

        raise RuntimeError(
            "Dataset preparation stopped because some files "
            "are missing or invalid. Resolve these errors first."
        )

    metadata = pd.DataFrame(records)

    if len(metadata) != len(videos):
        raise RuntimeError(
            f"Expected {len(videos)} records, "
            f"but created {len(metadata)}."
        )

    return metadata


# ============================================================
# CREATE STRATIFIED SPLITS
# ============================================================

def create_splits(metadata):
    """
    Split videos while preserving class proportions.

    Each class must have enough videos for stratification.
    The random seed makes the split reproducible.
    """

    class_counts = metadata["label"].value_counts()

    if (class_counts < 3).any():
        small_classes = class_counts[class_counts < 3]

        raise RuntimeError(
            "Some classes have fewer than three videos:\n"
            f"{small_classes.to_string()}"
        )

    train_validation, test = train_test_split(
        metadata,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=metadata["label"],
    )

    # Adjust validation fraction relative to the remaining data.
    validation_fraction_of_remaining = (
        VALIDATION_SIZE / (1.0 - TEST_SIZE)
    )

    train, validation = train_test_split(
        train_validation,
        test_size=validation_fraction_of_remaining,
        random_state=RANDOM_SEED,
        stratify=train_validation["label"],
    )

    train = train.copy()
    validation = validation.copy()
    test = test.copy()

    train["split"] = "train"
    validation["split"] = "validation"
    test["split"] = "test"

    # Verify that a source video appears in only one split.
    combined = pd.concat(
        [train, validation, test],
        ignore_index=True,
    )

    if combined["video_path"].duplicated().any():
        raise RuntimeError(
            "Data leakage detected: a video appears in multiple splits."
        )

    if len(combined) != len(metadata):
        raise RuntimeError(
            "Split totals do not match metadata totals."
        )

    return train, validation, test, combined


# ============================================================
# SAVE OUTPUTS
# ============================================================

def main():
    print("=" * 65)
    print("AMRITA SLR DATASET PREPARATION")
    print("=" * 65)

    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_ROOT}"
        )

    if not LANDMARK_ROOT.is_dir():
        raise FileNotFoundError(
            f"Landmark folder not found: {LANDMARK_ROOT}"
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = build_metadata()

    print(f"\nValidated records: {len(metadata)}")

    train, validation, test, combined = create_splits(
        metadata
    )

    # Save metadata and each split.
    metadata.to_csv(
        OUTPUT_ROOT / "metadata.csv",
        index=False,
    )

    train.to_csv(
        OUTPUT_ROOT / "train.csv",
        index=False,
    )

    validation.to_csv(
        OUTPUT_ROOT / "validation.csv",
        index=False,
    )

    test.to_csv(
        OUTPUT_ROOT / "test.csv",
        index=False,
    )

    combined.to_csv(
        OUTPUT_ROOT / "all_splits.csv",
        index=False,
    )

    # Create a stable class-to-index mapping.
    classes = sorted(metadata["label"].unique())

    class_mapping = {
        label: index
        for index, label in enumerate(classes)
    }

    with (
        OUTPUT_ROOT / "class_mapping.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            class_mapping,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # Save a dataset summary.
    summary = {
        "total_videos": int(len(metadata)),
        "number_of_classes": int(len(classes)),
        "train_videos": int(len(train)),
        "validation_videos": int(len(validation)),
        "test_videos": int(len(test)),
        "videos_with_pose": int(
            metadata["pose_available"].sum()
        ),
        "videos_with_hands": int(
            metadata["hands_available"].sum()
        ),
        "videos_without_hands": int(
            (~metadata["hands_available"]).sum()
        ),
        "random_seed": RANDOM_SEED,
        "class_mapping": class_mapping,
    }

    with (
        OUTPUT_ROOT / "dataset_summary.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 65)

    print(f"Total videos       : {len(metadata)}")
    print(f"Number of classes  : {len(classes)}")
    print(f"Training videos    : {len(train)}")
    print(f"Validation videos  : {len(validation)}")
    print(f"Test videos        : {len(test)}")

    print(
        "Videos with hands  : "
        f"{int(metadata['hands_available'].sum())}"
    )

    print(
        "Videos without hands: "
        f"{int((~metadata['hands_available']).sum())}"
    )

    print("\nVideos per class:")
    print(
        metadata["label"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nSaved files:")
    for filename in [
        "metadata.csv",
        "train.csv",
        "validation.csv",
        "test.csv",
        "all_splits.csv",
        "class_mapping.json",
        "dataset_summary.json",
    ]:
        print(f"  {OUTPUT_ROOT / filename}")

    print("\nNote: splits are stratified by class at video level.")
    print("If signer identities are available, use signer-level")
    print("splitting for a stronger generalization evaluation.")
    print("=" * 65)


if __name__ == "__main__":
    main()
