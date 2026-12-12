
import cv2
import json
import time
import inspect
import numpy as np
import mediapipe as mp
import torch

from pathlib import Path
from collections import deque
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from model import LandmarkCNNViT


# ============================================================
# PATHS AND SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    ROOT / "outputs" / "cnn_vit" / "checkpoints" / "best_model.pt"
)

POSE_MODEL_PATH = ROOT / "models" / "pose_landmarker_lite.task"
HAND_MODEL_PATH = ROOT / "models" / "hand_landmarker.task"

CLASS_MAPPING_PATHS = [
    ROOT / "dataset" / "processed" / "splits" / "class_mapping.json",
    ROOT / "dataset" / "processed" / "class_mapping.json",
]

NUM_FRAMES = 32
CAPTURE_DURATION_SECONDS = 2.0
MIN_CONFIDENCE = 60.0

CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# IMPORTANT: MONOTONIC MEDIA PIPE TIMESTAMPS
# ============================================================

# Pose and hand detectors maintain separate video timelines.
# Each detector must receive a strictly increasing timestamp.

LAST_POSE_TIMESTAMP_MS = -1
LAST_HAND_TIMESTAMP_MS = -1


def get_pose_timestamp():
    """Return a timestamp greater than the previous pose timestamp."""
    global LAST_POSE_TIMESTAMP_MS

    now_ms = time.monotonic_ns() // 1_000_000

    timestamp_ms = max(
        now_ms,
        LAST_POSE_TIMESTAMP_MS + 1,
    )

    LAST_POSE_TIMESTAMP_MS = timestamp_ms
    return timestamp_ms


def get_hand_timestamp():
    """Return a timestamp greater than the previous hand timestamp."""
    global LAST_HAND_TIMESTAMP_MS

    now_ms = time.monotonic_ns() // 1_000_000

    timestamp_ms = max(
        now_ms,
        LAST_HAND_TIMESTAMP_MS + 1,
    )

    LAST_HAND_TIMESTAMP_MS = timestamp_ms
    return timestamp_ms


# ============================================================
# CLASS NAMES
# ============================================================

def load_class_names(checkpoint):
    """
    Load class names from the checkpoint when available.
    Otherwise, use the dataset's class_mapping.json.
    """

    for key in ("class_names", "classes", "labels"):
        value = checkpoint.get(key) if isinstance(checkpoint, dict) else None

        if isinstance(value, (list, tuple)):
            return [str(item) for item in value]

        if isinstance(value, dict):
            try:
                return [
                    str(name)
                    for name, index in sorted(
                        value.items(),
                        key=lambda item: int(item[1]),
                    )
                ]
            except (TypeError, ValueError):
                pass

    for mapping_path in CLASS_MAPPING_PATHS:
        if not mapping_path.exists():
            continue

        with open(mapping_path, "r", encoding="utf-8") as file:
            mapping = json.load(file)

        if isinstance(mapping, list):
            return [str(name) for name in mapping]

        if isinstance(mapping, dict):
            # Format: {"word": 0, "another_word": 1}
            try:
                if all(
                    isinstance(value, (int, float))
                    for value in mapping.values()
                ):
                    return [
                        str(name)
                        for name, index in sorted(
                            mapping.items(),
                            key=lambda item: int(item[1]),
                        )
                    ]
            except (TypeError, ValueError):
                pass

            # Format: {"0": "word", "1": "another_word"}
            try:
                if all(
                    str(key).isdigit()
                    for key in mapping.keys()
                ):
                    return [
                        str(mapping[key])
                        for key in sorted(
                            mapping.keys(),
                            key=lambda key: int(key),
                        )
                    ]
            except (TypeError, ValueError):
                pass

    raise RuntimeError(
        "Could not load the class names. Check the checkpoint and "
        "dataset/processed/splits/class_mapping.json."
    )


# ============================================================
# MODEL LOADING
# ============================================================

def load_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found:\n{CHECKPOINT_PATH}"
        )

    print("Loading trained CNN-Transformer model...")
    print(f"Device: {DEVICE}")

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

    if not isinstance(checkpoint, dict):
        raise RuntimeError("Unexpected checkpoint format.")

    class_names = load_class_names(checkpoint)
    num_classes = len(class_names)

    # Support common checkpoint formats.
    state_dict = checkpoint.get(
        "model_state_dict",
        checkpoint.get(
            "state_dict",
            checkpoint.get("model", checkpoint),
        ),
    )

    if not isinstance(state_dict, dict):
        raise RuntimeError(
            "Could not find the model state dictionary in the checkpoint."
        )

    # Remove DataParallel prefixes if present.
    cleaned_state_dict = {}

    for key, value in state_dict.items():
        if not isinstance(key, str):
            continue

        cleaned_key = (
            key[len("module."):]
            if key.startswith("module.")
            else key
        )

        cleaned_state_dict[cleaned_key] = value

    # Use the model's supported num_classes argument.
    signature = inspect.signature(LandmarkCNNViT)

    if "num_classes" in signature.parameters:
        model = LandmarkCNNViT(num_classes=num_classes)
    else:
        model = LandmarkCNNViT(num_classes)

    model.load_state_dict(cleaned_state_dict)
    model.to(DEVICE)
    model.eval()

    print(f"Model loaded successfully.")
    print(f"Number of classes: {num_classes}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    return model, class_names


# ============================================================
# MEDIAPIPE DETECTORS
# ============================================================

def create_detectors():
    if not POSE_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Pose model not found:\n{POSE_MODEL_PATH}"
        )

    if not HAND_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Hand model not found:\n{HAND_MODEL_PATH}"
        )

    pose_options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(POSE_MODEL_PATH)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )

    hand_options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(HAND_MODEL_PATH)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )

    pose_detector = vision.PoseLandmarker.create_from_options(
        pose_options
    )

    hand_detector = vision.HandLandmarker.create_from_options(
        hand_options
    )

    return pose_detector, hand_detector


# ============================================================
# LANDMARK EXTRACTION
# ============================================================

def extract_frame_landmarks(
    frame,
    pose_detector,
    hand_detector,
):
    """
    Extract one frame's landmarks.

    Pose shape:  (33, 5)
    Hand shape:  (2, 21, 3)

    The frame is passed to MediaPipe without mirroring, matching
    the dataset extraction approach.
    """

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame,
    )

    # IMPORTANT FIX:
    # Never reuse a frame index such as 0, 1, 2... across calls.
    # Use a strictly increasing timestamp for every detector call.
    pose_timestamp_ms = get_pose_timestamp()

    pose_result = pose_detector.detect_for_video(
        mp_image,
        pose_timestamp_ms,
    )

    hand_timestamp_ms = get_hand_timestamp()

    hand_result = hand_detector.detect_for_video(
        mp_image,
        hand_timestamp_ms,
    )

    # --------------------------------------------------------
    # POSE: 33 landmarks x [x, y, z, visibility, presence]
    # --------------------------------------------------------

    pose = np.zeros((33, 5), dtype=np.float32)

    if pose_result.pose_landmarks:
        pose_landmarks = pose_result.pose_landmarks[0]

        for index, landmark in enumerate(pose_landmarks):
            pose[index] = [
                float(landmark.x),
                float(landmark.y),
                float(landmark.z),
                float(getattr(landmark, "visibility", 0.0) or 0.0),
                float(getattr(landmark, "presence", 0.0) or 0.0),
            ]

    # --------------------------------------------------------
    # HANDS: 2 hands x 21 landmarks x [x, y, z]
    #
    # Slot 0 = Left
    # Slot 1 = Right
    # --------------------------------------------------------

    hands = np.zeros((2, 21, 3), dtype=np.float32)

    if hand_result.hand_landmarks:
        for hand_index, hand_landmarks in enumerate(
            hand_result.hand_landmarks
        ):
            slot = hand_index

            # Use MediaPipe handedness when available.
            if (
                hand_result.handedness
                and hand_index < len(hand_result.handedness)
                and hand_result.handedness[hand_index]
            ):
                category = hand_result.handedness[hand_index][0]

                handedness_name = (
                    getattr(category, "category_name", None)
                    or getattr(category, "display_name", None)
                    or ""
                ).lower()

                if handedness_name == "left":
                    slot = 0
                elif handedness_name == "right":
                    slot = 1

            for landmark_index, landmark in enumerate(hand_landmarks):
                hands[slot, landmark_index] = [
                    float(landmark.x),
                    float(landmark.y),
                    float(landmark.z),
                ]

    return pose, hands


# ============================================================
# CAPTURE 32 FRAMES
# ============================================================

def capture_sign_frames(cap):
    """
    Capture 32 frames distributed across a 2-second interval.
    The user performs the sign while the frames are captured.
    """

    captured_frames = []

    start_time = time.monotonic()

    sample_interval = (
        CAPTURE_DURATION_SECONDS / (NUM_FRAMES - 1)
    )

    next_sample_time = 0.0

    print()
    print(f"Capturing {NUM_FRAMES} frames over "
          f"{CAPTURE_DURATION_SECONDS:.1f} seconds.")
    print("Perform the sign and keep it visible.")

    while True:
        elapsed = time.monotonic() - start_time

        if elapsed > CAPTURE_DURATION_SECONDS:
            break

        ret, frame = cap.read()

        if not ret:
            continue

        display_frame = cv2.flip(frame, 1)

        # Capture a frame when the next sampling point is reached.
        if (
            len(captured_frames) < NUM_FRAMES
            and elapsed >= next_sample_time
        ):
            captured_frames.append(frame.copy())

            next_sample_time = (
                len(captured_frames) * sample_interval
            )

        progress = min(
            len(captured_frames) / NUM_FRAMES,
            1.0,
        )

        cv2.putText(
            display_frame,
            f"Capturing sign: {len(captured_frames)}/{NUM_FRAMES}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        bar_width = 300
        filled_width = int(bar_width * progress)

        cv2.rectangle(
            display_frame,
            (20, 65),
            (20 + bar_width, 85),
            (180, 180, 180),
            2,
        )

        cv2.rectangle(
            display_frame,
            (20, 65),
            (20 + filled_width, 85),
            (0, 255, 0),
            -1,
        )

        cv2.putText(
            display_frame,
            "Keep performing the sign...",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow("ISL Word Recognition", display_frame)
        cv2.waitKey(1)

    if not captured_frames:
        raise RuntimeError(
            "No frames were captured. Check your webcam."
        )

    # Ensure the model always receives exactly 32 frames.
    # If camera timing skipped a sampling point, select evenly
    # from the available frames instead of changing tensor shape.
    if len(captured_frames) != NUM_FRAMES:
        indices = np.linspace(
            0,
            len(captured_frames) - 1,
            NUM_FRAMES,
        ).round().astype(int)

        captured_frames = [
            captured_frames[index]
            for index in indices
        ]

    print("\nCapture complete. Predicting...")

    return captured_frames


# ============================================================
# PREDICT THE CAPTURED SIGN
# ============================================================

def predict_captured_sign(
    frames,
    pose_detector,
    hand_detector,
    model,
    class_names,
):
    print("\nExtracting landmarks...")

    pose_sequence = []
    hand_sequence = []

    for frame in frames:
        pose, hands = extract_frame_landmarks(
            frame,
            pose_detector,
            hand_detector,
        )

        pose_sequence.append(pose)
        hand_sequence.append(hands)

    # Expected shapes:
    # Pose:  (32, 33, 5)
    # Hands: (32, 2, 21, 3)

    pose_array = np.asarray(
        pose_sequence,
        dtype=np.float32,
    )

    hand_array = np.asarray(
        hand_sequence,
        dtype=np.float32,
    )

    if pose_array.shape != (NUM_FRAMES, 33, 5):
        raise RuntimeError(
            f"Unexpected pose shape: {pose_array.shape}"
        )

    if hand_array.shape != (NUM_FRAMES, 2, 21, 3):
        raise RuntimeError(
            f"Unexpected hand shape: {hand_array.shape}"
        )

    pose_tensor = torch.from_numpy(
        pose_array
    ).unsqueeze(0).to(DEVICE)

    hand_tensor = torch.from_numpy(
        hand_array
    ).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(pose_tensor, hand_tensor)

        # Allow models that return (logits, auxiliary_output).
        if isinstance(output, (tuple, list)):
            output = output[0]

        probabilities = torch.softmax(
            output,
            dim=1,
        )[0]

    top_count = min(3, len(class_names))

    top_values, top_indices = torch.topk(
        probabilities,
        k=top_count,
    )

    top_predictions = []

    for score, index in zip(
        top_values.cpu().tolist(),
        top_indices.cpu().tolist(),
    ):
        if index >= len(class_names):
            continue

        top_predictions.append(
            (class_names[index], float(score) * 100.0)
        )

    if not top_predictions:
        raise RuntimeError(
            "The model did not return any valid class predictions."
        )

    predicted_word, confidence = top_predictions[0]

    if confidence < MIN_CONFIDENCE:
        displayed_word = "Uncertain - try again"
    else:
        displayed_word = predicted_word

    return displayed_word, confidence, top_predictions


# ============================================================
# DRAW PREDICTION ON THE WEBCAM
# ============================================================

def draw_prediction(
    frame,
    displayed_word,
    confidence,
    top_predictions,
    status_message="",
):
    display_frame = cv2.flip(frame, 1)

    cv2.rectangle(
        display_frame,
        (10, 10),
        (650, 225),
        (25, 25, 25),
        -1,
    )

    cv2.putText(
        display_frame,
        "ISL WORD RECOGNITION",
        (25, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2,
    )

    cv2.putText(
        display_frame,
        f"Prediction: {displayed_word}",
        (25, 82),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0) if displayed_word != "Uncertain - try again"
        else (0, 165, 255),
        2,
    )

    cv2.putText(
        display_frame,
        f"Top prediction confidence: {confidence:.2f}%",
        (25, 117),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )

    for index, (word, score) in enumerate(
        top_predictions[:3]
    ):
        cv2.putText(
            display_frame,
            f"{index + 1}. {word}: {score:.2f}%",
            (25, 150 + index * 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (220, 220, 220),
            1,
        )

    if status_message:
        cv2.putText(
            display_frame,
            status_message,
            (25, display_frame.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
    else:
        cv2.putText(
            display_frame,
            "SPACE: Capture | C: Clear | Q: Quit",
            (25, display_frame.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )

    return display_frame


# ============================================================
# MAIN WEBCAM LOOP
# ============================================================

def main():
    model = None
    pose_detector = None
    hand_detector = None
    cap = None

    displayed_word = "No prediction yet"
    confidence = 0.0
    top_predictions = []

    try:
        model, class_names = load_model()

        pose_detector, hand_detector = create_detectors()

        cap = cv2.VideoCapture(CAMERA_INDEX)

        if not cap.isOpened():
            raise RuntimeError(
                "Could not open the webcam. Check CAMERA_INDEX "
                "and make sure another application is not using it."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        print("\nWebcam started successfully.")
        print("Press SPACE to capture and predict a sign.")
        print("Press C to clear the previous prediction.")
        print("Press Q to quit.")

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Warning: Could not read a webcam frame.")
                continue

            display_frame = draw_prediction(
                frame,
                displayed_word,
                confidence,
                top_predictions,
            )

            cv2.imshow(
                "ISL Word Recognition",
                display_frame,
            )

            key = cv2.waitKey(1) & 0xFF

            # SPACE: capture and predict one sign.
            if key == ord(" "):
                frames = capture_sign_frames(cap)

                (
                    displayed_word,
                    confidence,
                    top_predictions,
                ) = predict_captured_sign(
                    frames,
                    pose_detector,
                    hand_detector,
                    model,
                    class_names,
                )

                print("\nPrediction:", displayed_word)
                print(f"Confidence: {confidence:.2f}%")
                print("Top predictions:")

                for word, score in top_predictions:
                    print(f"  {word}: {score:.2f}%")

            # C: clear the previous prediction.
            elif key in (ord("c"), ord("C")):
                displayed_word = "No prediction yet"
                confidence = 0.0
                top_predictions = []

                print("\nPrevious prediction cleared.")

            # Q: quit.
            elif key in (ord("q"), ord("Q"), 27):
                break

    finally:
        if cap is not None:
            cap.release()

        cv2.destroyAllWindows()

        if pose_detector is not None:
            pose_detector.close()

        if hand_detector is not None:
            hand_detector.close()

        print("Webcam closed.")


if __name__ == "__main__":
    main()
