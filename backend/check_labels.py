
from pathlib import Path
from collections import Counter
import json

DATASET_ROOT = Path("dataset/amrita_slr")
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

if not DATASET_ROOT.exists():
    raise FileNotFoundError(
        f"Dataset folder not found: {DATASET_ROOT.resolve()}"
    )

# Count videos directly inside each immediate subfolder.
label_counts = Counter()
examples = {}

for video in DATASET_ROOT.rglob("*"):
    if not video.is_file() or video.suffix.lower() not in VIDEO_EXTENSIONS:
        continue

    # Use the folder directly containing the video as the candidate label.
    folder_name = video.parent.name
    label_counts[folder_name] += 1
    examples.setdefault(folder_name, video.name)

print("========== DATASET LABEL REPORT ==========")
print("Candidate classes:", len(label_counts))
print("Total videos:", sum(label_counts.values()))

for label in sorted(label_counts):
    print(
        f"{label:30} | "
        f"Videos: {label_counts[label]:3} | "
        f"Example: {examples[label]}"
    )

report_path = Path("dataset/processed/label_report.json")
report_path.parent.mkdir(parents=True, exist_ok=True)

report = {
    "dataset_root": str(DATASET_ROOT),
    "candidate_class_count": len(label_counts),
    "total_videos": sum(label_counts.values()),
    "candidate_labels": [
        {
            "folder_name": label,
            "video_count": label_counts[label],
            "example_video": examples[label],
        }
        for label in sorted(label_counts)
    ],
}

report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\nReport saved to: {report_path.resolve()}")
