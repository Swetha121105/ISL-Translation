
from pathlib import Path
import argparse
import json

import numpy as np
import torch

from model import LandmarkCNNViT
from dataset import SPLIT_ROOT


ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = (
    ROOT / "outputs" / "cnn_vit" /
    "checkpoints" / "best_model.pt"
)
LANDMARK_DIR = (
    ROOT / "dataset" / "processed" /
    "landmarks_complete"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def get_class_names(mapping, num_classes):
    """Convert either mapping orientation into index-ordered names."""
    if all(isinstance(value, int) for value in mapping.values()):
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
            f"Missing class indices in mapping: {sorted(missing)}"
        )

    return [names[index] for index in range(num_classes)]


def load_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=False,
        )
    except TypeError:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
        )

    mapping = checkpoint["class_mapping"]
    num_classes = len(mapping)

    model = LandmarkCNNViT(
        num_classes=num_classes
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    names = get_class_names(mapping, num_classes)
    return model, names, checkpoint


def load_landmarks(video_path):
    """
    Find the pre-extracted landmarks corresponding to a dataset video.
    The extractor retained the original extension in each NPZ filename.
    """
    video_path = Path(video_path)

    candidates = [
        LANDMARK_DIR / f"{video_path.name}.npz",
        LANDMARK_DIR / f"{video_path.stem}.npz",
    ]

    landmark_path = next(
        (path for path in candidates if path.exists()),
        None,
    )

    if landmark_path is None:
        raise FileNotFoundError(
            "No matching landmark file was found.\n"
            f"Video: {video_path}\n"
            f"Checked: {candidates[0]}\n"
            f"Checked: {candidates[1]}"
        )

    with np.load(landmark_path, allow_pickle=False) as data:
        available_keys = set(data.files)

        if "pose" not in available_keys or "hands" not in available_keys:
            raise ValueError(
                f"Expected 'pose' and 'hands' arrays in {landmark_path}. "
                f"Found: {sorted(available_keys)}"
            )

        pose = np.asarray(data["pose"], dtype=np.float32)
        hands = np.asarray(data["hands"], dtype=np.float32)

    if pose.shape != (32, 33, 5):
        raise ValueError(
            f"Unexpected pose shape {pose.shape}; "
            "expected (32, 33, 5)."
        )

    if hands.shape != (32, 2, 21, 3):
        raise ValueError(
            f"Unexpected hands shape {hands.shape}; "
            "expected (32, 2, 21, 3)."
        )

    if not np.isfinite(pose).all() or not np.isfinite(hands).all():
        raise ValueError("Landmark data contains NaN or infinite values.")

    return pose, hands, landmark_path


def predict(video_path):
    model, class_names, checkpoint = load_model()
    pose, hands, landmark_path = load_landmarks(video_path)

    pose_tensor = torch.from_numpy(pose).unsqueeze(0).to(DEVICE)
    hands_tensor = torch.from_numpy(hands).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(pose_tensor, hands_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

    top_count = min(5, len(class_names))
    top_probabilities, top_indices = torch.topk(
        probabilities, k=top_count
    )

    predicted_index = int(top_indices[0].item())
    predicted_label = class_names[predicted_index]
    confidence = float(top_probabilities[0].item()) * 100

    print("\n" + "=" * 55)
    print("INDIAN SIGN LANGUAGE VIDEO PREDICTION")
    print("=" * 55)
    print(f"Video             : {video_path}")
    print(f"Landmark file     : {landmark_path}")
    print(f"Model checkpoint  : epoch {checkpoint['epoch']}")
    print(f"Predicted sign    : {predicted_label}")
    print(f"Confidence score  : {confidence:.2f}%")
    print("\nTop predictions:")

    for rank, (probability, index) in enumerate(
        zip(top_probabilities.tolist(), top_indices.tolist()),
        start=1,
    ):
        print(
            f"{rank}. {class_names[index]:<20} "
            f"{probability * 100:.2f}%"
        )

    print("=" * 55)

    return predicted_label, confidence


def main():
    parser = argparse.ArgumentParser(
        description="Predict an ISL word from a video with pre-extracted landmarks."
    )
    parser.add_argument(
        "video",
        help="Path to a source video from the processed Amrita SLR dataset.",
    )
    args = parser.parse_args()

    video_path = Path(args.video)

    if not video_path.is_absolute():
        video_path = ROOT / video_path

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    predict(video_path)


if __name__ == "__main__":
    main()
