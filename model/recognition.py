from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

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
    "please",
    "eat",
    "help",
    "water",
    "go",
    "love",
    "understand",
    "yes",
    "sorry",
    "thank_you",
)
DEMO_LABELS = HELLO_OKAY_LABELS + MULTICLASS_DEMO_LABELS
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
LEGACY_HELLO_CSV = MODEL_DIR / "dataset" / "processed" / "landmarks.csv"
HELLO_OKAY_MODEL_PATH = MODEL_DIR / "hello_okay_model.joblib"
DEMO_CONFIDENCE_THRESHOLD = 0.65
RANDOM_STATE = 42


def load_hello_okay_model():
    if not LEGACY_HELLO_CSV.is_file():
        return None

    data = pd.read_csv(LEGACY_HELLO_CSV)
    required = {"label", "video", *FEATURE_NAMES}
    if not required.issubset(data.columns):
        return None

    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data = data[data["label"].isin(HELLO_OKAY_LABELS)].copy()
    data = data.dropna(subset=["label", "video"])
    if data.empty:
        return None

    features = data[FEATURE_NAMES].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(features.to_numpy()).all():
        return None
    data[FEATURE_NAMES] = features

    train_indices = []
    test_indices = []
    rng = np.random.default_rng(RANDOM_STATE)
    recording_counts = {}
    for label in HELLO_OKAY_LABELS:
        label_data = data[data["label"] == label]
        recordings = label_data["video"].drop_duplicates().to_numpy()
        recording_counts[label] = len(recordings)
        if len(recordings) < 2:
            return None
        shuffled = rng.permutation(recordings)
        test_count = max(1, round(len(shuffled) * 0.2))
        test_count = min(test_count, len(shuffled) - 1)
        test_recordings = set(shuffled[:test_count])
        test_indices.extend(label_data.index[label_data["video"].isin(test_recordings)])
        train_indices.extend(label_data.index[~label_data["video"].isin(test_recordings)])

    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    classifier.fit(
        data.loc[train_indices, FEATURE_NAMES],
        data.loc[train_indices, "label"],
    )
    predictions = classifier.predict(data.loc[test_indices, FEATURE_NAMES])
    test_labels = data.loc[test_indices, "label"]
    accuracy = accuracy_score(test_labels, predictions)
    validation_metrics = {}
    for label in HELLO_OKAY_LABELS:
        label_mask = test_labels == label
        held_out_frames = int(label_mask.sum())
        correct_frames = int((predictions[label_mask.to_numpy()] == label).sum())
        held_out_videos = sorted(
            data.loc[test_indices][label_mask]["video"].unique().tolist()
        )
        validation_metrics[label] = {
            "held_out_recordings": held_out_videos,
            "held_out_frame_accuracy": (
                correct_frames / held_out_frames if held_out_frames else 0.0
            ),
            "correct_frames": correct_frames,
            "held_out_frames": held_out_frames,
        }

    classifier.fit(data[FEATURE_NAMES], data["label"])
    bundle = {
        "format_version": 1,
        "classifier": classifier,
        "feature_names": FEATURE_NAMES,
        "confidence_threshold": DEMO_CONFIDENCE_THRESHOLD,
        "labels": sorted(classifier.classes_.tolist()),
        "validation_accuracy": float(accuracy),
        "validation_metrics": validation_metrics,
        "validation_recordings": {
            label: len(
                data.loc[test_indices][data.loc[test_indices, "label"] == label]["video"].unique()
            )
            for label in HELLO_OKAY_LABELS
        },
        "recording_counts": recording_counts,
    }
    joblib.dump(bundle, HELLO_OKAY_MODEL_PATH)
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


def score_landmark_class(bundle, landmarks, label):
    features = np.asarray(landmarks, dtype=float).reshape(1, -1)
    feature_frame = pd.DataFrame(features, columns=bundle["feature_names"])
    probabilities = bundle["classifier"].predict_proba(feature_frame)[0]
    classes = bundle["classifier"].classes_
    label_index = np.flatnonzero(classes == label)
    if not len(label_index):
        raise ValueError(f"Model does not contain class: {label}")
    return float(probabilities[int(label_index[0])])


def score_hello_okay(bundle, landmarks):
    candidate, confidence = score_landmarks(bundle, landmarks)
    if candidate not in HELLO_OKAY_LABELS:
        return "uncertain", confidence
    accepted = confidence >= float(bundle["confidence_threshold"])
    return (candidate if accepted else "uncertain"), confidence


def score_demo_landmarks(multiclass_bundle, hello_okay_bundle, landmarks):
    distance_override = False
    binary_candidate, binary_confidence = score_landmarks(
        hello_okay_bundle,
        landmarks,
    )
    binary_threshold = float(hello_okay_bundle["confidence_threshold"])
    if binary_candidate in HELLO_OKAY_LABELS:
        if binary_confidence >= binary_threshold:
            return binary_candidate, binary_confidence, distance_override

        reference = load_hello_okay_distance_reference()
        if reference is not None:
            features = np.asarray(landmarks, dtype=float).reshape(1, -1)
            scaled = reference["scaler"].transform(features)
            hello_distance = float(
                reference["neighbors"].kneighbors(scaled)[0][0, 0]
            )
            okay_distance = float(
                reference["okay_neighbors"].kneighbors(scaled)[0][0, 0]
            )
            if (
                hello_distance <= reference["threshold"]
                and hello_distance < okay_distance
            ):
                return (
                    "hello",
                    score_landmark_class(hello_okay_bundle, landmarks, "hello"),
                    True,
                )

    candidate, confidence = score_landmarks(multiclass_bundle, landmarks)
    if candidate not in MULTICLASS_DEMO_LABELS:
        return "uncertain", confidence, distance_override

    accepted = confidence >= float(multiclass_bundle["confidence_threshold"])
    return (candidate if accepted else "uncertain"), confidence, distance_override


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


@lru_cache(maxsize=1)
def load_hello_okay_distance_reference():
    reference = load_legacy_hello_reference()
    if reference is None:
        return None

    data = pd.read_csv(LEGACY_HELLO_CSV)
    okay = data[data["label"].astype(str).str.strip().str.lower() == "okay"]
    if okay.empty:
        return None

    okay_features = okay[FEATURE_NAMES].apply(
        pd.to_numeric,
        errors="coerce",
    ).to_numpy()
    if not np.isfinite(okay_features).all():
        return None

    reference["okay_neighbors"] = NearestNeighbors(n_neighbors=1).fit(
        reference["scaler"].transform(okay_features)
    )
    return reference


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
