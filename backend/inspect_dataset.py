
from pathlib import Path
from collections import Counter
import json
import csv

ROOT = Path("dataset/amrita_slr")
OUTPUT = Path("dataset/processed")

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpeg", ".mpg"
}
METADATA_EXTENSIONS = {
    ".csv", ".tsv", ".json", ".jsonl", ".txt"
}


def main():
    if not ROOT.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {ROOT.resolve()}"
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    videos = sorted(
        p for p in ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    metadata = sorted(
        p for p in ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in METADATA_EXTENSIONS
    )

    print("\n========== DATASET SUMMARY ==========")
    print("Dataset:", ROOT.resolve())
    print("Total video files:", len(videos))

    print("\nVideo extensions:")
    for ext, count in Counter(
        p.suffix.lower() for p in videos
    ).most_common():
        print(f"{ext or '[no extension]'}: {count}")

    print("\nFirst 40 video paths:")
    for path in videos[:40]:
        print(path.relative_to(ROOT))

    print("\nMetadata files:")
    for path in metadata[:40]:
        print(path.relative_to(ROOT))

    print("\nCandidate folder counts:")
    folder_counts = Counter(p.parent.name for p in videos)
    for folder, count in folder_counts.most_common(60):
        print(f"{folder}: {count}")

    manifest = OUTPUT / "video_manifest.csv"

    with manifest.open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "relative_path",
                "candidate_label",
                "label_verified",
                "split",
                "signer_id",
            ],
        )
        writer.writeheader()

        for path in videos:
            writer.writerow({
                "relative_path": path.relative_to(ROOT).as_posix(),
                "candidate_label": path.parent.name,
                "label_verified": "NO",
                "split": "",
                "signer_id": "",
            })

    report = {
        "dataset_root": str(ROOT.resolve()),
        "video_count": len(videos),
        "extension_counts": dict(
            Counter(p.suffix.lower() for p in videos)
        ),
        "metadata_files": [
            p.relative_to(ROOT).as_posix() for p in metadata
        ],
        "labels_verified": False,
        "splits_verified": False,
    }

    (OUTPUT / "dataset_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nManifest saved to:", manifest.resolve())
    print("Report saved to:", (OUTPUT / "dataset_report.json").resolve())
    print("\nFolder names are only candidate labels.")
    print("Verify official metadata before training.")


if __name__ == "__main__":
    main()
