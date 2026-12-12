
from pathlib import Path
import cv2

DATASET_ROOT = Path("dataset/amrita_slr")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

videos = sorted(
    path for path in DATASET_ROOT.rglob("*")
    if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
)

if not videos:
    raise RuntimeError(
        f"No videos found inside {DATASET_ROOT.resolve()}"
    )

print(f"Videos discovered: {len(videos)}")

tested = 0
failed = []

for video_path in videos[:5]:
    print(f"\nTesting: {video_path.relative_to(DATASET_ROOT)}")

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        print("ERROR: Could not open video.")
        failed.append(str(video_path))
        capture.release()
        continue

    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    success, frame = capture.read()
    capture.release()

    if not success or frame is None:
        print("ERROR: Could not read the first frame.")
        failed.append(str(video_path))
        continue

    print(f"Resolution: {width} x {height}")
    print(f"FPS: {fps:.2f}")
    print(f"Frame count: {frame_count}")
    print("First frame decoded successfully.")

    tested += 1

print("\n========== TEST SUMMARY ==========")
print(f"Videos successfully tested: {tested}/5")
print(f"Failed videos: {len(failed)}")

for item in failed:
    print("FAILED:", item)

if tested == 0:
    raise RuntimeError("None of the five test videos could be decoded.")
