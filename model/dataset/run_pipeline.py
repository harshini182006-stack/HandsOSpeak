import argparse
from pathlib import Path
import sys

from extract_landmarks import extract
from signs import ALL_LABELS
from train_model import train

DATASET_DIR = Path(__file__).parent
RAW_DIR = DATASET_DIR / "raw"


def main():
    parser = argparse.ArgumentParser(
        description="Extract real recordings and retrain the sign classifier."
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=10,
        help="Approximate frames per second to extract from each clip (default: 10).",
    )
    args = parser.parse_args()

    for label in ALL_LABELS:
        (RAW_DIR / label).mkdir(parents=True, exist_ok=True)

    try:
        print("Extracting landmarks from collected real videos...")
        extract(args.sample_fps)
        print("\nTraining the model from the extracted dataset...")
        train()
    except (OSError, ValueError) as error:
        print(f"Pipeline stopped: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
