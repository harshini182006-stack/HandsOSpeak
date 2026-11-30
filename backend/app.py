
from pathlib import Path
import os
import sys

from flask import Flask, jsonify, redirect, request, send_from_directory
from flask_cors import CORS
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from model.dataset.signs import ALL_LABELS
from model.recognition import (
    DEMO_LABELS,
    LEGACY_MODEL_PATH,
    MODEL_PATH,
    is_model_ready,
    load_hello_okay_model,
    load_recognition_model,
    score_demo_landmarks,
    score_legacy_hello,
)

app = Flask(__name__)
cors_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
CORS(app, origins=cors_origins)

FRONTEND_DIR = PROJECT_DIR / "frontend"
ASSET_DIR = PROJECT_DIR / "model" / "assets"
CANONICAL_RAW_DIR = PROJECT_DIR / "model" / "dataset" / "raw"
HELLO_OKAY_MODEL_PATH = PROJECT_DIR / "model" / "hello_okay_model.joblib"
model_bundle = None
is_multiclass_bundle = False
model_ready = False
model_source = None
model_modified = None
hello_okay_bundle = None


def refresh_model():
    global is_multiclass_bundle, model_bundle, model_modified, model_ready
    global model_source, hello_okay_bundle
    source = MODEL_PATH if MODEL_PATH.is_file() else LEGACY_MODEL_PATH
    if not source.is_file():
        source = None
        modified = None
    else:
        modified = source.stat().st_mtime_ns

    if source == model_source and modified == model_modified:
        return

    model_bundle, is_multiclass_bundle = load_recognition_model()
    hello_okay_bundle = load_hello_okay_model()
    model_ready = (
        hello_okay_bundle is not None
        and model_bundle is not None
        and set(DEMO_LABELS).issubset(
            set(model_bundle["classifier"].classes_.tolist())
        )
    )
    model_source = source
    model_modified = modified


def get_recordings_by_label():
    video_extensions = {".mp4", ".mov", ".avi", ".mkv"}
    recordings = {label: 0 for label in ALL_LABELS}
    for label in ALL_LABELS:
        label_dir = CANONICAL_RAW_DIR / label
        if label_dir.is_dir():
            recordings[label] = sum(
                1
                for path in label_dir.iterdir()
                if path.is_file() and path.suffix.lower() in video_extensions
            )
    return recordings


refresh_model()


@app.route("/")
def home():
    return redirect("/frontend/index.html")


@app.route("/frontend/<path:filename>")
def frontend(filename):
    return send_from_directory(FRONTEND_DIR, filename)


@app.route("/model/assets/<path:filename>")
def model_asset(filename):
    return send_from_directory(ASSET_DIR, filename)


@app.route("/api")
def api_status():
    return jsonify({
        "message": "Hands O Speak Backend is running!"
    })


@app.route("/health")
def health():
    refresh_model()
    classifier = model_bundle["classifier"] if model_bundle else None
    trained_classes = classifier.classes_.tolist() if classifier is not None else []
    demo_classes = [label for label in DEMO_LABELS if label in trained_classes]
    recordings = get_recordings_by_label()
    recorded_labels = [label for label, count in recordings.items() if count > 0]
    return jsonify({
        "status": "success",
        "project": "Hands O Speak",
        "model_loaded": model_bundle is not None,
        "model_ready": model_ready,
        "model_mode": (
            "restricted_demo"
            if model_ready
            else "hello_limited"
            if model_bundle and model_bundle.get("hello_reference") is not None
            else "not_ready"
        ),
        "hello_okay_validation": (
            {
                "accuracy": hello_okay_bundle["validation_accuracy"],
                "metrics": hello_okay_bundle["validation_metrics"],
                "recording_counts": hello_okay_bundle["recording_counts"],
            }
            if hello_okay_bundle
            else None
        ),
        "hello_reference_available": bool(
            model_bundle and model_bundle.get("hello_reference") is not None
        ),
        "classes": demo_classes if model_ready else [],
        "demo_classes": demo_classes,
        "trained_classes": trained_classes,
        "recordings_by_label": recordings,
        "recorded_labels": recorded_labels,
        "labels_needing_videos": [
            label for label, count in recordings.items() if count == 0
        ],
        "labels_needing_training": [
            label for label in recorded_labels if label not in trained_classes
        ],
    })


@app.route("/predict", methods=["POST"])
def predict():
    refresh_model()
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object"}), 400

    landmarks = data.get("landmarks")
    if not isinstance(landmarks, list):
        return jsonify({"error": "landmarks must be a list"}), 400

    if len(landmarks) != 63:
        return jsonify({
            "error": "landmarks must contain 63 values (21 points with x, y, z)"
        }), 400

    try:
        features = np.asarray(landmarks, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return jsonify({"error": "landmarks must contain numeric values"}), 400

    if features.size != 63:
        return jsonify({
            "error": "landmarks must contain exactly 63 numeric values"
        }), 400

    if not np.isfinite(features).all():
        return jsonify({"error": "landmarks must contain finite values"}), 400

    if not model_ready or hello_okay_bundle is None:
        return jsonify({
            "status": "model_not_ready",
            "prediction": "uncertain",
            "text": "A model containing HELLO and OKAY is required for this demo.",
            "confidence": None,
            "accepted": False,
        }), 503

    candidate, confidence, distance_override = score_demo_landmarks(
        model_bundle,
        hello_okay_bundle,
        features,
    )
    threshold_bundle = (
        hello_okay_bundle if candidate in ("hello", "okay") else model_bundle
    )
    accepted = (
        candidate in DEMO_LABELS
        and (
            (candidate == "hello" and distance_override)
            or confidence >= float(threshold_bundle["confidence_threshold"])
        )
    )
    if not accepted:
        prediction = "uncertain"
        text = "Uncertain. Hold the sign steady and try again."
    else:
        prediction = candidate
        text = candidate.replace("_", " ").upper()

    return jsonify({
        "status": "ok" if accepted else "uncertain",
        "prediction": prediction,
        "candidate": candidate,
        "text": text,
        "confidence": confidence,
        "accepted": accepted,
    })


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "").lower() == "true",
    )
