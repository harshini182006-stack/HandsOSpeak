from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

MODEL_DIR = Path(__file__).resolve().parent
MODEL_PATH = MODEL_DIR / "sign_model.joblib"
LEGACY_MODEL_PATH = MODEL_DIR / "hello_model.pkl"
FEATURE_NAMES = [
    f"{axis}{index}"
    for index in range(21)
    for axis in ("x", "y", "z")
]
HELLO_OKAY_LABELS = ("hello", "okay")
MULTICLASS_DEMO_LABELS = (
    "go",
    "understand",
    "water",
    "eat",
    "help",
)
DEMO_LABELS = HELLO_OKAY_LABELS + MULTICLASS_DEMO_LABELS
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
LEGACY_HELLO_CSV = MODEL_DIR / "dataset" / "processed" / "landmarks.csv"
HELLO_OKAY_MODEL_PATH = MODEL_DIR / "hello_okay_model.joblib"
DEMO_CONFIDENCE_THRESHOLD = 0.65
RANDOM_STATE = 42


def load_hello_okay_model():
    if not HELLO_OKAY_MODEL_PATH.is_file():
        return None

    bundle = joblib.load(HELLO_OKAY_MODEL_PATH)
    if (
        not isinstance(bundle, dict)
        or bundle.get("format_version") != 1
        or bundle.get("feature_names") != FEATURE_NAMES
        or "classifier" not in bundle
    ):
        raise ValueError(f"Unsupported HELLO/OKAY model format: {HELLO_OKAY_MODEL_PATH}")

    classifier = bundle["classifier"]
    if (
        classifier.n_features_in_ != len(FEATURE_NAMES)
        or set(classifier.classes_.tolist()) != set(HELLO_OKAY_LABELS)
    ):
        raise ValueError(f"Incompatible HELLO/OKAY model: {HELLO_OKAY_MODEL_PATH}")

    return bundle


def load_recognition_model():
    if MODEL_PATH.is_file():
        bundle = joblib.load(MODEL_PATH)
        if (
            not isinstance(bundle, dict)
            or bundle.get("format_version") != 1
            or "classifier" not in bundle
            or bundle.get("feature_names") != FEATURE_NAMES
        ):
            raise ValueError(f"Unsupported recognition model format: {MODEL_PATH}")
        return bundle, True

    if LEGACY_MODEL_PATH.is_file():
        bundle = {
            "classifier": joblib.load(LEGACY_MODEL_PATH),
            "feature_names": FEATURE_NAMES,
            "confidence_threshold": DEFAULT_CONFIDENCE_THRESHOLD,
            "labels": ["hello"],
        }
        bundle["hello_reference"] = load_legacy_hello_reference()
        return bundle, False

    return None, False


def is_model_ready(bundle, is_multiclass_bundle):
    if bundle is None or not is_multiclass_bundle:
        return False
    classes = set(bundle["classifier"].classes_.tolist())
    return set(DEMO_LABELS).issubset(classes)


def score_landmarks(bundle, landmarks):
    features = np.asarray(landmarks, dtype=float).reshape(1, -1)
    feature_frame = pd.DataFrame(features, columns=bundle["feature_names"])
    probabilities = bundle["classifier"].predict_proba(feature_frame)[0]
    best_index = int(np.argmax(probabilities))
    classes = bundle["classifier"].classes_
    return str(classes[best_index]), float(probabilities[best_index])


def score_hello_okay(bundle, landmarks):
    candidate, confidence = score_landmarks(bundle, landmarks)
    if candidate not in HELLO_OKAY_LABELS:
        return "uncertain", confidence
    accepted = confidence >= float(bundle["confidence_threshold"])
    return (candidate if accepted else "uncertain"), confidence


def score_demo_landmarks(multiclass_bundle, hello_okay_bundle, landmarks):
    candidate, confidence = score_landmarks(multiclass_bundle, landmarks)
    if candidate in HELLO_OKAY_LABELS:
        candidate, confidence = score_landmarks(
            hello_okay_bundle,
            landmarks,
        )
        return candidate, confidence

    if candidate not in MULTICLASS_DEMO_LABELS:
        return "uncertain", confidence

    return candidate, confidence


def load_legacy_hello_reference():
    if not LEGACY_HELLO_CSV.is_file():
        return None

    data = pd.read_csv(LEGACY_HELLO_CSV)
    if not {"label", "video", *FEATURE_NAMES}.issubset(data.columns):
        return None

    hello = data[data["label"].astype(str).str.lower() == "hello"]
    recordings = hello["video"].dropna().unique()
    if len(recordings) < 2:
        return None

    features = hello[FEATURE_NAMES].apply(pd.to_numeric, errors="coerce").to_numpy()
    if not len(features) or not np.isfinite(features).all():
        return None

    validation_distances = []
    for recording in recordings:
        held_out = hello["video"].to_numpy() == recording
        training_features = features[~held_out]
        held_out_features = features[held_out]
        scaler = StandardScaler().fit(training_features)
        neighbors = NearestNeighbors(n_neighbors=1).fit(
            scaler.transform(training_features)
        )
        distances = neighbors.kneighbors(
            scaler.transform(held_out_features),
            return_distance=True,
        )[0][:, 0]
        validation_distances.extend(distances.tolist())

    threshold = float(np.quantile(validation_distances, 0.9))
    if not np.isfinite(threshold) or threshold <= 0:
        return None

    scaler = StandardScaler().fit(features)
    neighbors = NearestNeighbors(n_neighbors=1).fit(scaler.transform(features))
    return {
        "scaler": scaler,
        "neighbors": neighbors,
        "threshold": threshold,
    }


def score_legacy_hello(bundle, landmarks):
    reference = bundle.get("hello_reference")
    if reference is None:
        return False, 0.0, float("inf")

    features = np.asarray(landmarks, dtype=float).reshape(1, -1)
    scaled = reference["scaler"].transform(features)
    distance = float(reference["neighbors"].kneighbors(scaled)[0][0, 0])
    threshold = reference["threshold"]
    confidence = max(0.0, 1.0 - distance / threshold)
    return distance <= threshold, confidence, distance
