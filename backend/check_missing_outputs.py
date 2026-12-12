
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = ROOT / "dataset" / "amrita_slr"
OUTPUT_ROOT = ROOT / "dataset" / "processed" / "landmarks"

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def main():
    videos = sorted(
        [
            p for p in DATASET_ROOT.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        ]
    )

    destinations = defaultdict(list)
    missing = []

    for video in videos:
        relative = video.relative_to(DATASET_ROOT)
        output = (OUTPUT_ROOT / relative).with_suffix(".npz")
        destinations[output].append(video)

        if not output.is_file():
            missing.append(video)

    collisions = {
        output: sources
        for output, sources in destinations.items()
        if len(sources) > 1
    }

    actual_outputs = list(OUTPUT_ROOT.rglob("*.npz"))

    print("=" * 55)
    print("VIDEO-TO-LANDMARK RECONCILIATION")
    print("=" * 55)
    print(f"Original video files: {len(videos)}")
    print(f"Unique expected output paths: {len(destinations)}")
    print(f"Actual .npz files: {len(actual_outputs)}")
    print(f"Videos without an output file: {len(missing)}")
    print(f"Output-path collisions: {len(collisions)}")

    if collisions:
        print("\nCOLLISIONS (multiple videos map to one output):")
        for output, sources in sorted(collisions.items()):
            print(f"\nOutput: {output.relative_to(ROOT)}")
            for source in sources:
                print(f"  Source: {source.relative_to(ROOT)}")

    if missing:
        print("\nVIDEOS WITHOUT OUTPUTS (first 40):")
        for video in missing[:40]:
            print(f"  {video.relative_to(ROOT)}")

    print("\nCheck complete. No files were changed.")


if __name__ == "__main__":
    main()
