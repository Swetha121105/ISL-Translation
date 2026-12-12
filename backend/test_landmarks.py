
from pathlib import Path
import cv2
import mediapipe as mp

DATASET_ROOT = Path("dataset/amrita_slr")
POSE_MODEL = Path("models/pose_landmarker_lite.task")
HAND_MODEL = Path("models/hand_landmarker.task")

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

for path in (POSE_MODEL, HAND_MODEL):
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path.resolve()}")

videos = sorted(
    path for path in DATASET_ROOT.rglob("*")
    if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
)

if not videos:
    raise RuntimeError(f"No videos found in {DATASET_ROOT.resolve()}")

video_path = videos[0]
print("Testing video:", video_path)

BaseOptions = mp.tasks.BaseOptions
RunningMode = mp.tasks.vision.RunningMode

pose_options = mp.tasks.vision.PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(POSE_MODEL.resolve())),
    running_mode=RunningMode.VIDEO,
    num_poses=1,
)

hand_options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(HAND_MODEL.resolve())),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
)

pose_detector = mp.tasks.vision.PoseLandmarker.create_from_options(
    pose_options
)
hand_detector = mp.tasks.vision.HandLandmarker.create_from_options(
    hand_options
)

capture = cv2.VideoCapture(str(video_path))

if not capture.isOpened():
    pose_detector.close()
    hand_detector.close()
    raise RuntimeError(f"Could not open video: {video_path}")

fps = capture.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    fps = 30.0

frame_count = 0
pose_detected_frames = 0
hand_detected_frames = 0

try:
    while frame_count < 20:
        success, frame = capture.read()
        if not success:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame,
        )

        timestamp_ms = int(frame_count * 1000 / fps)

        pose_result = pose_detector.detect_for_video(
            mp_image, timestamp_ms
        )
        hand_result = hand_detector.detect_for_video(
            mp_image, timestamp_ms
        )

        if pose_result.pose_landmarks:
            pose_detected_frames += 1

        if hand_result.hand_landmarks:
            hand_detected_frames += 1

        frame_count += 1

finally:
    capture.release()
    pose_detector.close()
    hand_detector.close()

print("\n========== LANDMARK TEST ==========")
print("Frames processed:", frame_count)
print("Frames with pose detected:", pose_detected_frames)
print("Frames with hands detected:", hand_detected_frames)

if frame_count == 0:
    raise RuntimeError("No frames could be processed.")

if pose_detected_frames == 0 and hand_detected_frames == 0:
    print(
        "WARNING: No landmarks detected. We should inspect the video "
        "and adjust detection settings before dataset processing."
    )
else:
    print("SUCCESS: MediaPipe detected landmarks.")
