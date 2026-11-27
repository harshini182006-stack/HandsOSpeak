from pathlib import Path
import sys

DATASET_DIR = Path(__file__).parent / "dataset"
sys.path.insert(0, str(DATASET_DIR))

from extract_landmarks import main


if __name__ == "__main__":
    main()
