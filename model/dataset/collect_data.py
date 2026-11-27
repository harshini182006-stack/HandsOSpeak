import argparse
import cv2
from pathlib import Path
from datetime import datetime
import time

from signs import ALL_LABELS, RECOMMENDED_CLIPS_PER_LABEL

DATASET_PATH = Path(__file__).parent / "raw"
CLIP_SECONDS = 3


def prepare_dataset():
    for label in ALL_LABELS:
        (DATASET_PATH / label).mkdir(parents=True, exist_ok=True)


def collect(label):
    save_folder = DATASET_PATH / label
    save_folder.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Camera could not be opened.")

    print(f"Collecting '{label}' samples in {save_folder}")
    print(f"Aim for at least {RECOMMENDED_CLIPS_PER_LABEL} different clips per label.")
    print("Press R to record a 3-second sample; press Q to quit.")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the camera.")

            cv2.imshow("Hands O Speak - Data Collection", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            if key != ord("r"):
                continue

            filename = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".mp4"
            filepath = save_folder / filename
            height, width = frame.shape[:2]
            fps = camera.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                fps = 20

            writer = cv2.VideoWriter(
                str(filepath),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Could not create video file: {filepath}")

            print("Recording...")
            started_at = time.monotonic()
            try:
                while time.monotonic() - started_at < CLIP_SECONDS:
                    success, frame = camera.read()
                    if not success:
                        raise RuntimeError("Could not read a frame while recording.")
                    writer.write(frame)
                    cv2.imshow("Hands O Speak - Data Collection", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            finally:
                writer.release()

            if filepath.exists() and filepath.stat().st_size:
                print("Saved:", filepath)
            else:
                filepath.unlink(missing_ok=True)
                print("No clip was saved.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Collect genuine sign-language video samples.")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Create an empty raw-data folder for every supported label and exit.",
    )
    args = parser.parse_args()

    prepare_dataset()
    if args.prepare:
        print(f"Created collection folders under {DATASET_PATH}")
        print("Record real examples; no sample data is generated automatically.")
        return

    print("Available labels:", ", ".join(ALL_LABELS))
    label = input("Enter a label exactly as listed above: ").strip().lower()
    if label not in ALL_LABELS:
        raise SystemExit(f"Unknown label '{label}'. Choose one of the listed labels.")

    try:
        collect(label)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()