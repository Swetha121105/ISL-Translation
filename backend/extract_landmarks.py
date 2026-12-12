
import csv
import re
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = ROOT / "dataset" / "amrita_slr"
PROCESSED_ROOT = ROOT / "dataset" / "processed"

# Use a NEW folder to preserve your previous extraction results.
OUTPUT_ROOT = PROCESSED_ROOT / "landmarks_complete"

POSE_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
HAND_MODEL = ROOT / "models" / "hand_landmarker.task"

MANIFEST_PATH = PROCESSED_ROOT / "landmark_manifest.csv"
ERROR_LOG = PROCESSED_ROOT / "landmark_errors.txt"

NUM_FRAMES = 32

# First test a few videos. Change to False after the test succeeds.
TEST_MODE = False
TEST_VIDEO_COUNT = 5

# Supported source video formats.
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".m4v"}

# One video gets a separate timestamp range for MediaPipe.
TIMESTAMP_STEP_PER_VIDEO = NUM_FRAMES + 1


# ============================================================
# MEDIAPIPE SETUP
# ============================================================

mp_image = mp.Image
mp_image_format = mp.ImageFormat


def create_pose_landmarker():
    """Create the MediaPipe pose detector."""

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(POSE_MODEL)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        output_segmentation_masks=False,
    )

    return vision.PoseLandmarker.create_from_options(options)


def create_hand_landmarker():
    """Create the MediaPipe hand detector."""

    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(HAND_MODEL)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    return vision.HandLandmarker.create_from_options(options)


# ============================================================
# DATASET HELPERS
# ============================================================

def find_videos():
    """Find all supported videos under the dataset directory."""

    videos = [
        path
        for path in DATASET_ROOT.rglob("*")
        if path.is_file()
        and path.suffix.lower() in VIDEO_EXTENSIONS
    ]

    return sorted(videos, key=lambda path: str(path).lower())


def get_label(video_path):
    """
    Find the nearest parent directory named like '1.bird'
    and return the class name, such as 'bird'.
    """

    for parent in video_path.parents:
        if parent == DATASET_ROOT.parent:
            break

        match = re.match(r"^\s*\d+\s*[._-]\s*(.+?)\s*$", parent.name)

        if match:
            return match.group(1).strip().lower()

        if parent == DATASET_ROOT:
            break

    # Fallback if the directory does not contain a numbered class name.
    return video_path.parent.name.strip().lower()


def relative_video_path(video_path):
    """Return the video path relative to the dataset root."""

    return video_path.relative_to(DATASET_ROOT).as_posix()


def output_path_for(video_path):
    """
    Preserve the original extension in the output filename.

    Example:
        Name1.mov -> Name1.mov.npz
        Name1.mp4 -> Name1.mp4.npz

    This prevents files with the same stem from overwriting each other.
    """

    relative_path = video_path.relative_to(DATASET_ROOT)
    output_relative = Path(str(relative_path) + ".npz")

    return OUTPUT_ROOT / output_relative


# ============================================================
# MANIFEST AND ERROR LOG
# ============================================================

MANIFEST_FIELDS = [
    "relative_path",
    "label",
    "status",
    "output_file",
    "pose_frames",
    "hand_frames",
    "error",
]


def write_manifest_row(
    relative_path,
    label,
    status,
    output_file="",
    pose_frames=0,
    hand_frames=0,
    error="",
):
    """Append one extraction result to the manifest CSV."""

    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)

    file_exists = MANIFEST_PATH.exists()

    with MANIFEST_PATH.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=MANIFEST_FIELDS,
        )

        if not file_exists or MANIFEST_PATH.stat().st_size == 0:
            writer.writeheader()

        writer.writerow(
            {
                "relative_path": relative_path,
                "label": label,
                "status": status,
                "output_file": str(output_file),
                "pose_frames": pose_frames,
                "hand_frames": hand_frames,
                "error": error,
            }
        )


def log_error(relative_path, error):
    """Append an error message to the text log."""

    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)

    with ERROR_LOG.open("a", encoding="utf-8") as file:
        file.write(f"{relative_path}: {error}\n")


def load_completed():
    """
    Return videos already successfully extracted into OUTPUT_ROOT.

    Older successful manifest entries do not count unless their
    corresponding files exist in the new output folder.
    """

    if not MANIFEST_PATH.exists():
        return set()

    latest_status = {}

    with MANIFEST_PATH.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            relative_path = row.get("relative_path", "")

            if relative_path:
                latest_status[relative_path] = row

    completed = set()

    for relative_path, row in latest_status.items():
        if row.get("status") != "success":
            continue

        expected_output = OUTPUT_ROOT / Path(
            relative_path + ".npz"
        )

        if expected_output.is_file():
            completed.add(relative_path)

    return completed


# ============================================================
# VIDEO FRAME SAMPLING
# ============================================================

def sample_video_frames(video_path, num_frames=NUM_FRAMES):
    """
    Sample a fixed number of frames evenly across a video.

    Returns:
        frames: list of RGB frames
        frame_count: original video frame count
    """

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open video.")

    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if frame_count <= 0:
            raise RuntimeError("Video has no readable frames.")

        frame_indices = np.linspace(
            0,
            max(frame_count - 1, 0),
            num=num_frames,
            dtype=np.int64,
        )

        frames = []

        for frame_index in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
            success, frame = cap.read()

            if not success or frame is None:
                # Retry by reading sequentially from the requested point.
                continue

            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            frames.append(frame_rgb)

        if not frames:
            raise RuntimeError("Could not read any video frames.")

        # Ensure the output always contains exactly num_frames frames.
        if len(frames) < num_frames:
            last_frame = frames[-1]

            while len(frames) < num_frames:
                frames.append(last_frame.copy())

        elif len(frames) > num_frames:
            frames = frames[:num_frames]

        return frames, frame_count

    finally:
        cap.release()


# ============================================================
# LANDMARK EXTRACTION
# ============================================================

def extract_pose(pose_result):
    """
    Pose shape: (33, 5)
    Values: x, y, z, visibility, presence
    """

    pose_array = np.zeros((33, 5), dtype=np.float32)

    if not pose_result.pose_landmarks:
        return pose_array, False

    landmarks = pose_result.pose_landmarks[0]

    for index, landmark in enumerate(landmarks[:33]):
        pose_array[index] = [
            landmark.x,
            landmark.y,
            landmark.z,
            getattr(landmark, "visibility", 0.0),
            getattr(landmark, "presence", 0.0),
        ]

    return pose_array, True


def extract_hands(hand_result):
    """
    Hand shape: (2, 21, 3)

    Index 0 = left hand
    Index 1 = right hand

    Values: x, y, z
    """

    hands_array = np.zeros((2, 21, 3), dtype=np.float32)
    found_hand = False

    landmarks_per_hand = hand_result.hand_landmarks
    handedness_per_hand = hand_result.handedness

    for hand_index, landmarks in enumerate(landmarks_per_hand):
        if not landmarks:
            continue

        hand_name = None

        if hand_index < len(handedness_per_hand):
            categories = handedness_per_hand[hand_index]

            if categories:
                hand_name = categories[0].category_name

        if hand_name:
            hand_name = hand_name.lower()

        if hand_name == "left":
            destination_index = 0
        elif hand_name == "right":
            destination_index = 1
        else:
            # Fallback if MediaPipe does not return a hand label.
            destination_index = hand_index

        if destination_index not in (0, 1):
            continue

        for landmark_index, landmark in enumerate(landmarks[:21]):
            hands_array[destination_index, landmark_index] = [
                landmark.x,
                landmark.y,
                landmark.z,
            ]

        found_hand = True

    return hands_array, found_hand


def process_video(
    video_path,
    pose_detector,
    hand_detector,
    timestamp_offset,
):
    """
    Extract landmarks and save one NPZ file for a source video.
    """

    relative_path = relative_video_path(video_path)
    label = get_label(video_path)
    output_path = output_path_for(video_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frames, _ = sample_video_frames(video_path)

    pose_sequence = []
    hand_sequence = []

    pose_frames_detected = 0
    hand_frames_detected = 0

    for frame_index, frame_rgb in enumerate(frames):
        image = mp_image(
            image_format=mp_image_format.SRGB,
            data=np.ascontiguousarray(frame_rgb),
        )

        # Timestamps increase across videos, not just within one video.
        timestamp_ms = (
            timestamp_offset + frame_index
        )

        pose_result = pose_detector.detect_for_video(
            image,
            timestamp_ms,
        )

        hand_result = hand_detector.detect_for_video(
            image,
            timestamp_ms,
        )

        pose_array, pose_found = extract_pose(pose_result)
        hand_array, hand_found = extract_hands(hand_result)

        pose_sequence.append(pose_array)
        hand_sequence.append(hand_array)

        if pose_found:
            pose_frames_detected += 1

        if hand_found:
            hand_frames_detected += 1

    pose_sequence = np.asarray(
        pose_sequence,
        dtype=np.float32,
    )

    hand_sequence = np.asarray(
        hand_sequence,
        dtype=np.float32,
    )

    # Save labels and source metadata with the landmark arrays.
    np.savez_compressed(
        output_path,
        pose=pose_sequence,
        hands=hand_sequence,
        label=np.asarray(label),
        relative_path=np.asarray(relative_path),
    )

    return {
        "relative_path": relative_path,
        "label": label,
        "output_path": output_path,
        "pose_frames": pose_frames_detected,
        "hand_frames": hand_frames_detected,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    start_time = time.time()

    print("=" * 65)
    print("AMRITA SLR - LANDMARK EXTRACTION")
    print("=" * 65)

    # Validate required paths.
    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATASET_ROOT}"
        )

    if not POSE_MODEL.is_file():
        raise FileNotFoundError(
            f"Pose model not found: {POSE_MODEL}"
        )

    if not HAND_MODEL.is_file():
        raise FileNotFoundError(
            f"Hand model not found: {HAND_MODEL}"
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    PROCESSED_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    videos = find_videos()

    print(f"Dataset directory : {DATASET_ROOT}")
    print(f"Output directory  : {OUTPUT_ROOT}")
    print(f"Videos discovered : {len(videos)}")
    print(f"Test mode         : {TEST_MODE}")

    if not videos:
        print("No supported videos were found.")
        return

    completed = load_completed()

    if completed:
        print(
            "Previously completed videos in the new output folder: "
            f"{len(completed)}"
        )

    if TEST_MODE:
        # Test a small selection first.
        videos_to_process = videos[:TEST_VIDEO_COUNT]
        print(
            f"\nTEST MODE: processing at most "
            f"{len(videos_to_process)} videos."
        )
    else:
        videos_to_process = videos
        print("\nFULL MODE: processing the complete dataset.")

    pose_detector = None
    hand_detector = None

    success_count = 0
    skipped_count = 0
    failed_count = 0

    timestamp_offset = 0

    try:
        pose_detector = create_pose_landmarker()
        hand_detector = create_hand_landmarker()

        total = len(videos_to_process)

        for index, video_path in enumerate(
            videos_to_process,
            start=1,
        ):
            relative_path = relative_video_path(video_path)
            label = get_label(video_path)
            output_path = output_path_for(video_path)

            # Advance the timestamp range for every source video,
            # including videos skipped or failed.
            current_timestamp_offset = timestamp_offset
            timestamp_offset += TIMESTAMP_STEP_PER_VIDEO

            if (
                relative_path in completed
                and output_path.is_file()
            ):
                skipped_count += 1

                print(
                    f"[{index}/{total}] SKIP: {relative_path}"
                )
                continue

            print(
                f"[{index}/{total}] Processing: {relative_path}"
            )

            try:
                result = process_video(
                    video_path=video_path,
                    pose_detector=pose_detector,
                    hand_detector=hand_detector,
                    timestamp_offset=current_timestamp_offset,
                )

                write_manifest_row(
                    relative_path=result["relative_path"],
                    label=result["label"],
                    status="success",
                    output_file=result["output_path"],
                    pose_frames=result["pose_frames"],
                    hand_frames=result["hand_frames"],
                )

                success_count += 1

                print(
                    f"    Saved: {result['output_path'].relative_to(ROOT)}"
                )
                print(
                    f"    Pose frames: {result['pose_frames']}/{NUM_FRAMES}, "
                    f"Hand frames: {result['hand_frames']}/{NUM_FRAMES}"
                )

            except Exception as error:
                failed_count += 1
                error_message = f"{type(error).__name__}: {error}"

                write_manifest_row(
                    relative_path=relative_path,
                    label=label,
                    status="failed",
                    output_file=output_path,
                    error=error_message,
                )

                log_error(
                    relative_path,
                    error_message,
                )

                print(f"    ERROR: {error_message}")

    finally:
        if pose_detector is not None:
            pose_detector.close()

        if hand_detector is not None:
            hand_detector.close()

    elapsed_minutes = (time.time() - start_time) / 60

    print("\n" + "=" * 65)
    print("EXTRACTION SUMMARY")
    print("=" * 65)
    print(f"Videos discovered        : {len(videos)}")
    print(f"Successful this run      : {success_count}")
    print(f"Skipped                  : {skipped_count}")
    print(f"Failed this run          : {failed_count}")
    print(f"Elapsed time             : {elapsed_minutes:.2f} minutes")
    print(f"Output directory         : {OUTPUT_ROOT}")
    print(f"Manifest                 : {MANIFEST_PATH}")
    print(f"Error log                : {ERROR_LOG}")
    print("=" * 65)

    if TEST_MODE:
        print(
            "\nTest run finished. If the saved files and shapes look correct, "
            "set TEST_MODE = False and run the script again."
        )


if __name__ == "__main__":
    main()
