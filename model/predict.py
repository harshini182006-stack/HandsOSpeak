from pathlib import Path

import cv2
import mediapipe as mp

from recognition import (
    DEMO_LABELS,
    is_model_ready,
    load_recognition_model,
    score_landmarks,
    score_legacy_hello,
)

ASSET_PATH = Path(__file__).parent / "assets" / "hand_landmarker.task"
STABLE_FRAMES = 4


def main():
    model_bundle, is_multiclass_bundle = load_recognition_model()
    if model_bundle is None:
        raise SystemExit(
            "No trained model found. Collect sign and 'other' samples, then train the model."
        )

    ready = is_model_ready(model_bundle, is_multiclass_bundle)
    legacy_hello_available = model_bundle.get("hello_reference") is not None
    if not ready and not legacy_hello_available:
        print(
            "The available model is not ready. Collect genuine sign and 'other' "
            "samples, then train model/sign_model.joblib."
        )

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ASSET_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Camera could not be opened.")

    candidate = None
    candidate_count = 0
    displayed_text = (
        "SHOW HELLO"
        if legacy_hello_available and not ready
        else "DEMO MODEL NOT READY"
        if not ready
        else "SHOW HELLO OR OKAY"
    )

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the camera.")

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect(image)

                if not result.hand_landmarks:
                    candidate = None
                    candidate_count = 0
                    displayed_text = "NO HAND DETECTED"
                else:
                    features = [
                        coordinate
                        for point in result.hand_landmarks[0]
                        for coordinate in (point.x, point.y, point.z)
                    ]
                    if ready:
                        label, confidence = score_landmarks(model_bundle, features)
                        accepted = confidence >= float(
                            model_bundle["confidence_threshold"]
                        )
                        accepted = accepted and label in DEMO_LABELS
                    else:
                        accepted, confidence, _ = score_legacy_hello(
                            model_bundle, features
                        )
                        label = "hello"

                    if not accepted:
                        candidate = None
                        candidate_count = 0
                        displayed_text = "SHOW HELLO OR OKAY"
                    else:
                        if label == candidate:
                            candidate_count += 1
                        else:
                            candidate = label
                            candidate_count = 1

                        if candidate_count >= STABLE_FRAMES:
                            displayed_text = (
                                "OTHER GESTURE"
                                if label == "other"
                                else label.replace("_", " ").upper()
                            )
                        else:
                            displayed_text = "RECOGNIZING..."

                cv2.putText(
                    frame,
                    displayed_text,
                    (30, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Hands O Speak", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
