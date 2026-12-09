"""Module 8: train an AI model to classify landslide-related states."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
)

from core.paths import OUTPUT_DIR
from modules.module_07_virtual_pwp.module import load_best_model, predict_pore_pressure
from modules.module_08_landslide_prediction.model import build_classifiers

DATA_DIR = OUTPUT_DIR / "module_06" / "dataset_B_landslide"
OUTPUT_PATH = OUTPUT_DIR / "module_08" / "landslide_prediction"
DATASET_NAME = "dataset_B_landslide"
LABEL_COL = "landslide_state"
MOISTURE_COL = "feature_soil_moisture_percent"
SIMULATED_PWP_COL = "feature_pore_pressure_kpa"
PREDICTED_PWP_COL = "predicted_pore_pressure_kpa"
CLASS_ORDER = ["Normal", "Disturbance", "Pre-sliding", "Sliding"]
SPLITS = ("train", "validation", "test")


def _load_data():
    frames = {}
    for split in SPLITS:
        path = DATA_DIR / f"{DATASET_NAME}_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Thiếu {path}. Hãy chạy Module 6 trước.")
        df = pd.read_csv(path)
        required = {MOISTURE_COL, SIMULATED_PWP_COL, LABEL_COL, "scenario_id", "split"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Dataset {split} thiếu cột: {sorted(missing)}")
        if df[list(required - {"scenario_id", "split"})].isna().any().any():
            raise ValueError(f"Dataset {split} có giá trị thiếu ở đầu vào/nhãn.")
        unknown = set(df[LABEL_COL].unique()) - set(CLASS_ORDER)
        if unknown:
            raise ValueError(f"Nhãn không hợp lệ trong {split}: {sorted(unknown)}")
        frames[split] = df
    return frames


def _feature_columns(df):
    # Keep only moisture, AI1-predicted PWP and the engineered MPU6050 features.
    # Exclude timestamps, phase/state metadata, original Module 3 PWP and labels to avoid leakage.
    mpu_cols = [c for c in df.columns if c.startswith(("acc_", "gyro_"))]
    features = [MOISTURE_COL, PREDICTED_PWP_COL, *mpu_cols]
    if len(mpu_cols) == 0:
        raise ValueError("Không tìm thấy đặc trưng MPU6050 trong Dataset B.")
    return features


def _metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def _add_ai1_predictions(frames, pwp_model):
    result = {}
    for split, df in frames.items():
        out = df.copy()
        # Use the same saved AI1 model for every split, matching the inference pipeline.
        out[PREDICTED_PWP_COL] = np.maximum(
            pwp_model.predict(out[[MOISTURE_COL]]), 0.0
        )
        result[split] = out
    return result


def run_module():
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    frames = _load_data()
    pwp_model = load_best_model()
    frames = _add_ai1_predictions(frames, pwp_model)

    feature_cols = _feature_columns(frames["train"])
    for split, df in frames.items():
        missing = set(feature_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Dataset {split} thiếu feature: {sorted(missing)}")
        if not np.isfinite(df[feature_cols].to_numpy(dtype=float)).all():
            raise ValueError(f"Dataset {split} chứa NaN/Inf trong feature.")

    train, val, test = (frames[s] for s in SPLITS)
    X_train, y_train = train[feature_cols], train[LABEL_COL]
    X_val, y_val = val[feature_cols], val[LABEL_COL]

    candidates = {"dummy_most_frequent": DummyClassifier(strategy="most_frequent")}
    candidates.update(build_classifiers())
    fitted, rows = {}, []
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        pred = model.predict(X_val)
        rows.append({"model": name, **_metrics(y_val, pred)})

    comparison = pd.DataFrame(rows).sort_values(
        ["macro_f1", "balanced_accuracy"], ascending=False
    ).reset_index(drop=True)
    best_name = str(comparison.iloc[0]["model"])
    best_model = fitted[best_name]

    prediction_frames, metric_rows = [], []
    for split in SPLITS:
        df = frames[split]
        pred = best_model.predict(df[feature_cols])
        out = df[[c for c in ["scenario_id", "window_index", "time_s", "time_min", "rainfall_phase", "mpu_phase", MOISTURE_COL, SIMULATED_PWP_COL, PREDICTED_PWP_COL, LABEL_COL] if c in df.columns]].copy()
        out["predicted_landslide_state"] = pred
        out["is_correct"] = out[LABEL_COL] == pred
        out["split"] = split
        prediction_frames.append(out)
        metric_rows.append({"split": split, "model": best_name, **_metrics(df[LABEL_COL], pred)})

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metric_rows)
    labels_present = [label for label in CLASS_ORDER if label in set(test[LABEL_COL])]
    cm = confusion_matrix(test[LABEL_COL], best_model.predict(test[feature_cols]), labels=labels_present)
    cm_df = pd.DataFrame(cm, index=[f"actual_{x}" for x in labels_present], columns=[f"pred_{x}" for x in labels_present])
    report_dict = classification_report(
        test[LABEL_COL], best_model.predict(test[feature_cols]),
        labels=labels_present, output_dict=True, zero_division=0,
    )

    comparison.to_csv(OUTPUT_PATH / "model_comparison_validation.csv", index=False)
    metrics_df.to_csv(OUTPUT_PATH / "best_model_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_PATH / "predictions_all_splits.csv", index=False)
    cm_df.to_csv(OUTPUT_PATH / "test_confusion_matrix.csv")
    with open(OUTPUT_PATH / "test_classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": feature_cols,
        "class_order": CLASS_ORDER,
        "pwp_model_path": "../module_07/virtual_pwp/best_virtual_pwp_model.joblib",
    }
    joblib.dump(artifact, OUTPUT_PATH / "best_landslide_classifier.joblib")

    report = {
        "module": "Module 8 - AI Landslide Prediction",
        "selected_model": best_name,
        "selection_rule": "Highest validation macro-F1, then balanced accuracy; test split was not used for model selection.",
        "input_features": feature_cols,
        "input_feature_count": len(feature_cols),
        "label": LABEL_COL,
        "split_rows": {s: int(len(frames[s])) for s in SPLITS},
        "class_counts": {s: frames[s][LABEL_COL].value_counts().to_dict() for s in SPLITS},
        "pwp_input_source": "Module 7 AI-predicted PWP, not Module 3 simulated PWP feature column.",
        "limitations": [
            "Labels originate from synthetic state regimes in Module 4, not independently observed landslide events.",
            "The current split assigns one rainfall-duration scenario to each split; performance reflects transfer across these synthetic scenarios only.",
            "AI1 PWP predictions have weak validation/test performance in Module 7, so uncertainty in virtual PWP propagates into AI2.",
            "The current MPU6050 signals are simulated; real sensor noise, installation effects and mechanical movement must be validated experimentally.",
            "Do not interpret the classifier output as a calibrated real-world landslide probability or safety alarm threshold.",
        ],
        "artifacts": [
            "best_landslide_classifier.joblib", "model_comparison_validation.csv",
            "best_model_metrics.csv", "predictions_all_splits.csv",
            "test_confusion_matrix.csv", "test_classification_report.json",
        ],
    }
    with open(OUTPUT_PATH / "module_08_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n========== MODULE 8: AI LANDSLIDE PREDICTION ==========")
    print(f"Rows: train={len(train)}, validation={len(val)}, test={len(test)}")
    print(f"Features: {len(feature_cols)} (moisture + AI1 PWP + MPU6050)")
    print("\nValidation model comparison:")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSelected model: {best_name}")
    print("\nMetrics:")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nOutputs: {OUTPUT_PATH}")
    return best_model, comparison, metrics_df, predictions


def load_best_classifier(path: str | Path | None = None):
    model_path = Path(path) if path else OUTPUT_PATH / "best_landslide_classifier.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Chưa có classifier Module 8: {model_path}")
    return joblib.load(model_path)


def predict_landslide_state(artifact, soil_moisture_percent: float, mpu_features: dict):
    """Predict a state from one moisture reading and one engineered MPU window."""
    row = {MOISTURE_COL: float(soil_moisture_percent)}
    row[PREDICTED_PWP_COL] = predict_pore_pressure(
        load_best_model(), float(soil_moisture_percent)
    )
    row.update(mpu_features)
    expected = artifact["feature_columns"]
    missing = set(expected) - set(row)
    if missing:
        raise ValueError(f"Thiếu MPU6050 features: {sorted(missing)}")
    X = pd.DataFrame([{c: row[c] for c in expected}])
    prediction = artifact["model"].predict(X)[0]
    return str(prediction)
