from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from signs import ALL_LABELS, FEATURE_COLUMNS

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "processed" / "landmarks.csv"
MODEL_PATH = BASE_DIR.parent / "sign_model.joblib"
MIN_RECORDINGS_PER_LABEL = 2
RECOMMENDED_RECORDINGS_PER_LABEL = 3
CONFIDENCE_THRESHOLD = 0.65
RANDOM_STATE = 42


def split_by_recording(data):
    train_indices = []
    test_indices = []
    rng = np.random.default_rng(RANDOM_STATE)

    for label in sorted(data["label"].unique()):
        label_data = data[data["label"] == label]
        recordings = label_data["video"].drop_duplicates().to_numpy()
        if len(recordings) < MIN_RECORDINGS_PER_LABEL:
            raise ValueError(
                f"'{label}' has {len(recordings)} recording(s); at least "
                f"{MIN_RECORDINGS_PER_LABEL} distinct recordings are required "
                "to keep the test set separate from training."
            )

        shuffled = rng.permutation(recordings)
        test_count = max(1, round(len(shuffled) * 0.2))
        test_count = min(test_count, len(shuffled) - 1)
        test_recordings = set(shuffled[:test_count])

        test_indices.extend(label_data.index[label_data["video"].isin(test_recordings)])
        train_indices.extend(label_data.index[~label_data["video"].isin(test_recordings)])

    return train_indices, test_indices


def train():
    if not CSV_PATH.is_file():
        raise ValueError(
            f"Landmark CSV not found at {CSV_PATH}. Run the extraction script first."
        )

    data = pd.read_csv(CSV_PATH)
    required_columns = {"label", "video", *FEATURE_COLUMNS}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "Landmark CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if data.empty:
        raise ValueError("Landmark CSV has no samples.")

    data = data.dropna(subset=["label", "video"]).copy()
    data["label"] = data["label"].astype(str).str.strip().str.lower()
    unknown_labels = sorted(set(data["label"]) - set(ALL_LABELS))
    if unknown_labels:
        raise ValueError("Unsupported labels in CSV: " + ", ".join(unknown_labels))

    present_labels = set(data["label"])
    if len(present_labels) < 2:
        raise ValueError(
            "Training requires at least two labels with genuine landmark samples."
        )

    numeric_features = data[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(numeric_features.to_numpy()).all():
        raise ValueError("Landmark features must all be finite numeric values.")
    data[FEATURE_COLUMNS] = numeric_features

    recording_counts = data.groupby("label")["video"].nunique().sort_index()
    insufficient = recording_counts[recording_counts < MIN_RECORDINGS_PER_LABEL]
    if not insufficient.empty:
        details = ", ".join(f"{label}: {count}" for label, count in insufficient.items())
        raise ValueError(
            f"At least {MIN_RECORDINGS_PER_LABEL} distinct recordings are required "
            f"for each included label ({details})."
        )

    train_indices, test_indices = split_by_recording(data)
    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    classifier.fit(
        data.loc[train_indices, FEATURE_COLUMNS],
        data.loc[train_indices, "label"],
    )

    test_features = data.loc[test_indices, FEATURE_COLUMNS]
    test_labels = data.loc[test_indices, "label"]
    predictions = classifier.predict(test_features)
    test_confidences = classifier.predict_proba(test_features).max(axis=1)
    accuracy = accuracy_score(test_labels, predictions)
    hello_mask = test_labels.to_numpy() == "hello"

    print("Held-out-recording accuracy:")
    print(f"  overall: {accuracy:.3f}")
    if hello_mask.any():
        hello_videos = sorted(data.loc[test_indices].loc[hello_mask, "video"].unique())
        hello_predictions = predictions[hello_mask]
        hello_confidences = test_confidences[hello_mask]
        hello_correct = hello_predictions == "hello"
        hello_accepted = hello_correct & (hello_confidences >= CONFIDENCE_THRESHOLD)
        print(
            "  HELLO: "
            f"{int(hello_correct.sum())}/{int(hello_mask.sum())} correct "
            f"({hello_correct.mean():.3f}); "
            f"{int(hello_accepted.sum())}/{int(hello_mask.sum())} accepted "
            f"at confidence >= {CONFIDENCE_THRESHOLD:.2f}"
        )
        print("  HELLO held-out recording(s): " + ", ".join(hello_videos))

    print("Held-out classification report:")
    print(classification_report(test_labels, predictions, zero_division=0))

    classifier.fit(data[FEATURE_COLUMNS], data["label"])
    bundle = {
        "format_version": 1,
        "classifier": classifier,
        "feature_names": FEATURE_COLUMNS,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "labels": sorted(classifier.classes_.tolist()),
    }
    temporary_model_path = MODEL_PATH.with_suffix(".joblib.tmp")
    joblib.dump(bundle, temporary_model_path)
    temporary_model_path.replace(MODEL_PATH)

    print("Model trained using genuine landmark recordings.")
    print(f"Labels: {', '.join(bundle['labels'])}")
    print("Recordings per label:")
    for label, count in recording_counts.items():
        marker = (
            f" (recommended: {RECOMMENDED_RECORDINGS_PER_LABEL})"
            if count < RECOMMENDED_RECORDINGS_PER_LABEL
            else ""
        )
        print(f"  {label}: {count}{marker}")
    print(
        f"Deployment classifier refit on all {len(data)} real landmark frames "
        "after evaluation."
    )
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    try:
        train()
    except (OSError, ValueError) as error:
        print(f"Training failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
