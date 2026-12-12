
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = ROOT / "dataset" / "amrita_slr"
LANDMARK_ROOT = ROOT / "dataset" / "processed" / "landmarks_complete"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".m4v"}
EXPECTED_FRAMES = 32
EXPECTED_POSE_SHAPE = (32, 33, 5)
EXPECTED_HANDS_SHAPE = (32, 2, 21, 3)


def get_label(video_path):
    import re

    for parent in video_path.parents:
        if parent == DATASET_ROOT.parent:
            break

        match = re.match(
            r"^\s*\d+\s*[._-]\s*(.+?)\s*$",
            parent.name,
        )

        if match:
            return match.group(1).strip().lower()

        if parent == DATASET_ROOT:
            break

    return video_path.parent.name.strip().lower()


def expected_output_path(video_path):
    relative_path = video_path.relative_to(DATASET_ROOT)
    return LANDMARK_ROOT / Path(str(relative_path) + ".npz")


def main():
    videos = sorted(
        [
            p for p in DATASET_ROOT.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        ],
        key=lambda p: str(p).lower(),
    )

    output_files = list(LANDMARK_ROOT.rglob("*.npz"))

    missing = []
    invalid = []
    no_pose = []
    no_hands = []

    class_counts = Counter()
    pose_frame_total = 0
    hand_frame_total = 0
    valid_count = 0

    print("=" * 65)
    print("AMRITA SLR LANDMARK VALIDATION")
    print("=" * 65)
    print(f"Original videos : {len(videos)}")
    print(f"NPZ files found : {len(output_files)}")
    print()

    for index, video_path in enumerate(videos, start=1):
        output_path = expected_output_path(video_path)
        relative_path = video_path.relative_to(DATASET_ROOT)

        if not output_path.is_file():
            missing.append(str(relative_path))
            continue

        try:
            with np.load(output_path, allow_pickle=False) as data:
                if "pose" not in data or "hands" not in data:
                    raise ValueError("Missing pose or hands array")

                pose = data["pose"]
                hands = data["hands"]

                if pose.shape != EXPECTED_POSE_SHAPE:
                    raise ValueError(
                        f"Unexpected pose shape: {pose.shape}"
                    )

                if hands.shape != EXPECTED_HANDS_SHAPE:
                    raise ValueError(
                        f"Unexpected hands shape: {hands.shape}"
                    )

                if not np.isfinite(pose).all():
                    raise ValueError("Pose contains NaN or infinity")

                if not np.isfinite(hands).all():
                    raise ValueError("Hands contain NaN or infinity")

                label = (
                    str(data["label"].item())
                    if "label" in data
                    else get_label(video_path)
                )

                pose_detected = np.any(pose != 0, axis=(1, 2))
                hands_detected = np.any(hands != 0, axis=(1, 2, 3))

                pose_frames = int(pose_detected.sum())
                hand_frames = int(hands_detected.sum())

                pose_frame_total += pose_frames
                hand_frame_total += hand_frames
                class_counts[label] += 1
                valid_count += 1

                if pose_frames == 0:
                    no_pose.append(str(relative_path))

                if hand_frames == 0:
                    no_hands.append(str(relative_path))

        except Exception as error:
            invalid.append(
                f"{relative_path} -> {type(error).__name__}: {error}"
            )

        if index % 100 == 0:
            print(f"Checked {index}/{len(videos)} videos...")

    # Count files that do not correspond to a source video.
    expected_paths = {
        expected_output_path(video).resolve()
        for video in videos
    }

    extra_outputs = [
        str(path)
        for path in output_files
        if path.resolve() not in expected_paths
    ]

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)
    print(f"Original videos              : {len(videos)}")
    print(f"NPZ files found              : {len(output_files)}")
    print(f"Valid landmark files         : {valid_count}")
    print(f"Missing outputs              : {len(missing)}")
    print(f"Invalid/corrupted files      : {len(invalid)}")
    print(f"Extra/unmatched NPZ files    : {len(extra_outputs)}")
    print(f"Videos with no pose detected : {len(no_pose)}")
    print(f"Videos with no hands detected: {len(no_hands)}")
    print(f"Detected pose frames total   : {pose_frame_total}")
    print(f"Detected hand frames total   : {hand_frame_total}")
    print(f"Classes represented          : {len(class_counts)}")

    print("\nVIDEOS PER CLASS")
    for label, count in sorted(class_counts.items()):
        print(f"  {label}: {count}")

    if missing:
        print("\nFIRST MISSING OUTPUTS")
        for item in missing[:10]:
            print(f"  {item}")

    if invalid:
        print("\nINVALID FILES")
        for item in invalid[:10]:
            print(f"  {item}")

    if no_pose:
        print("\nFIRST VIDEOS WITH NO POSE LANDMARKS")
        for item in no_pose[:10]:
            print(f"  {item}")

    if no_hands:
        print("\nFIRST VIDEOS WITH NO HAND LANDMARKS")
        for item in no_hands[:10]:
            print(f"  {item}")

    print("\n" + "=" * 65)

    if (
        len(videos) == valid_count
        and not missing
        and not invalid
        and not extra_outputs
    ):
        print("RESULT: All source videos have valid landmark files.")
    else:
        print("RESULT: Review the missing, invalid, or extra files above.")

    print("=" * 65)


if __name__ == "__main__":
    main()
