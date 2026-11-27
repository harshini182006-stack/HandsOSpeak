import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp

from signs import ALL_LABELS, FEATURE_COLUMNS

BASE_DIR = Path(__file__).parent
RAW_DIRS = (BASE_DIR / "raw", BASE_DIR / "dataset" / "raw")
OUTPUT_PATH = BASE_DIR / "processed" / "landmarks.csv"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def extract(sample_fps):
    if sample_fps <= 0:
        raise ValueError("sample-fps must be greater than zero.")

    videos = []
    for raw_dir in RAW_DIRS:
        if not raw_dir.exists():
            continue
        for label_dir in sorted(raw_dir.iterdir()):
            if not label_dir.is_dir():
                continue
            if label_dir.name not in ALL_LABELS:
                raise ValueError(
                    f"Unknown label folder '{label_dir.name}' in {raw_dir}. "
                    "Use collect_data.py to choose a supported label."
                )
            videos.extend(
                (label_dir.name, video_path)
                for video_path in sorted(label_dir.iterdir())
                if video_path.suffix.lower() in VIDEO_EXTENSIONS
            )

    if not videos:
        raise ValueError(f"No supported videos found under: {', '.join(map(str, RAW_DIRS))}")

    output_rows = []
    video_counts = {}
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(BASE_DIR.parent / "assets" / "hand_landmarker.task")
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for label, video_path in videos:
            camera = cv2.VideoCapture(str(video_path))
            if not camera.isOpened():
                print(f"Skipping unreadable video: {video_path}")
                continue

            fps = camera.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0:
                fps = 30
            frame_stride = max(1, round(fps / sample_fps))
            frame_number = 0
            found = 0
            try:
                while True:
                    success, frame = camera.read()
                    if not success:
                        break
                    if frame_number % frame_stride == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        image = mp.Image(
                            image_format=mp.ImageFormat.SRGB,
                            data=rgb,
                        )
                        result = landmarker.detect(image)
                        for hand_index, hand in enumerate(result.hand_landmarks):
                            handedness = "unknown"
                            if result.handedness and hand_index < len(result.handedness):
                                handedness = result.handedness[hand_index][0].category_name

                            row = [
                                label,
                                str(video_path.relative_to(BASE_DIR)),
                                frame_number,
                                handedness,
                            ]
                            for point in hand:
                                row.extend((point.x, point.y, point.z))
                            output_rows.append(row)
                            found += 1
                    frame_number += 1
            finally:
                camera.release()

            video_counts[label] = video_counts.get(label, 0) + 1
            print(f"Processed {video_path}: {found} hand frames")

    if not output_rows:
        raise ValueError("No hand landmarks were found; existing CSV was left unchanged.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = OUTPUT_PATH.with_suffix(".csv.tmp")
    header = ["label", "video", "frame", "handedness", *FEATURE_COLUMNS]
    with temporary_path.open("w", newline="") as output_file:
        writer = csv.writer(output_file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(output_rows)
    temporary_path.replace(OUTPUT_PATH)

    print(f"\nSaved {len(output_rows)} hand frames to {OUTPUT_PATH}")
    print("Recordings processed by label:")
    for label in sorted(video_counts):
        print(f"  {label}: {video_counts[label]}")


def main():
    parser = argparse.ArgumentParser(description="Extract 63 MediaPipe hand features from recordings.")
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=10,
        help="Maximum approximate frames per second to extract from each clip (default: 10).",
    )
    args = parser.parse_args()
    extract(args.sample_fps)


if __name__ == "__main__":
    main()
