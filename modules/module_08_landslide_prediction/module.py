"""Module 8: train AI2 to classify landslide-related states using AI1 virtual PWP."""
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
from modules.module_07_virtual_pwp.module import load_best_model
from modules.module_08_landslide_prediction.model import build_classifiers

DATA_DIR = OUTPUT_DIR / "module_06" / "dataset_B_landslide"
OUTPUT_PATH = OUTPUT_DIR / "module_08" / "landslide_prediction"
DATASET_NAME = "dataset_B_landslide"

LABEL_COL = "landslide_state"
MOISTURE_COL = "feature_soil_moisture_percent"
SIMULATED_PWP_COL = "feature_pore_pressure_kpa"  # retained only for result comparison
PREDICTED_PWP_COL = "predicted_pore_pressure_kpa"

# Explicit list prevents accidentally omitting tilt_reference_mean_deg.
MPU_FEATURE_COLS = [
    "acc_magnitude_mean_g",
    "dynamic_rms_g",
    "dynamic_variance_m_s4",
    "gyro_rms_deg_s",
    "tilt_reference_mean_deg",
]
CLASS_ORDER = ["Normal", "Warning", "Critical"]
SPLITS = ("train", "validation", "test")


def _load_data():
    frames = {}
    for split in SPLITS:
        path = DATA_DIR / f"{DATASET_NAME}_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Thiếu {path}. Hãy chạy Module 6 trước.")

        df = pd.read_csv(path)
        required = {MOISTURE_COL, LABEL_COL, "scenario_id", "split", *MPU_FEATURE_COLS}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Dataset {split} thiếu cột: {sorted(missing)}")

        if df[list(required - {"scenario_id", "split"})].isna().any().any():
            raise ValueError(f"Dataset {split} có giá trị thiếu ở đầu vào/nhãn.")

        if set(df[LABEL_COL].unique()) - set(CLASS_ORDER):
            unknown = sorted(set(df[LABEL_COL].unique()) - set(CLASS_ORDER))
            raise ValueError(f"Nhãn không hợp lệ trong {split}: {unknown}")

        if not df["split"].eq(split).all():
            raise ValueError(f"Cột split trong {path.name} không khớp tên file ({split}).")

        frames[split] = df

    return frames


def _feature_columns():
    return [MOISTURE_COL, PREDICTED_PWP_COL, *MPU_FEATURE_COLS]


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
    """Generate the AI2 PWP feature using the saved AI1 model for every split."""
    result = {}
    for split, df in frames.items():
        out = df.copy()
        moisture = out[[MOISTURE_COL]].astype(float)
        if not np.isfinite(moisture.to_numpy()).all():
            raise ValueError(f"Moisture chứa NaN/Inf trong {split}.")
        if ((moisture[MOISTURE_COL] < 0) | (moisture[MOISTURE_COL] > 100)).any():
            raise ValueError(f"Moisture ngoài miền 0–100% trong {split}.")

        out[PREDICTED_PWP_COL] = np.maximum(
            np.asarray(pwp_model.predict(moisture), dtype=float).reshape(-1), 0.0
        )
        result[split] = out

    return result


def run_module():
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    frames = _load_data()

    train_labels = set(frames["train"][LABEL_COL].unique())
    missing_train_labels = set(CLASS_ORDER) - train_labels
    if missing_train_labels:
        raise ValueError(
            "Tập train thiếu lớp: " + ", ".join(sorted(missing_train_labels))
            + ". Kiểm tra nhãn và cách chia dữ liệu ở Module 6."
        )

    # AI2 receives AI1-predicted PWP, never Module 3 PWP as a model input.
    pwp_model = load_best_model()
    frames = _add_ai1_predictions(frames, pwp_model)
    feature_cols = _feature_columns()

    for split, df in frames.items():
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
        rows.append({"model": name, **_metrics(y_val, model.predict(X_val))})

    comparison = pd.DataFrame(rows).sort_values(
        ["macro_f1", "balanced_accuracy"], ascending=False
    ).reset_index(drop=True)
    best_name = str(comparison.iloc[0]["model"])
    best_model = fitted[best_name]

    prediction_frames, metric_rows = [], []
    for split in SPLITS:
        df = frames[split]
        pred = best_model.predict(df[feature_cols])

        keep_cols = [
            "scenario_id", "window_index", "time_s", "time_min",
            "rainfall_phase", "mpu_phase", MOISTURE_COL,
            SIMULATED_PWP_COL, PREDICTED_PWP_COL, LABEL_COL,
        ]
        out = df[[c for c in keep_cols if c in df.columns]].copy()
        out["predicted_landslide_state"] = pred
        out["is_correct"] = out[LABEL_COL] == pred
        out["split"] = split
        prediction_frames.append(out)
        metric_rows.append({"split": split, "model": best_name, **_metrics(df[LABEL_COL], pred)})

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metric_rows)

    test_pred = best_model.predict(test[feature_cols])
    cm = confusion_matrix(test[LABEL_COL], test_pred, labels=CLASS_ORDER)
    cm_df = pd.DataFrame(
        cm,
        index=[f"actual_{label}" for label in CLASS_ORDER],
        columns=[f"pred_{label}" for label in CLASS_ORDER],
    )
    report_dict = classification_report(
        test[LABEL_COL], test_pred, labels=CLASS_ORDER,
        output_dict=True, zero_division=0,
    )

    comparison.to_csv(OUTPUT_PATH / "model_comparison_validation.csv", index=False)
    metrics_df.to_csv(OUTPUT_PATH / "best_model_metrics.csv", index=False)
    predictions.to_csv(OUTPUT_PATH / "predictions_all_splits.csv", index=False)
    cm_df.to_csv(OUTPUT_PATH / "test_confusion_matrix.csv")
    with open(OUTPUT_PATH / "test_classification_report.json", "w", encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    # Bundle AI1 with AI2 so deployment uses the exact same virtual-PWP model.
    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": feature_cols,
        "class_order": CLASS_ORDER,
        "pwp_model": pwp_model,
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
        "class_counts": {
            s: {str(k): int(v) for k, v in frames[s][LABEL_COL].value_counts().items()}
            for s in SPLITS
        },
        "pwp_input_source": "AI1 saved model from Module 7; Module 3 PWP is retained only for output comparison.",
        "class_mapping": {
            "Normal": ["normal"],
            "Warning": ["disturbance", "pre_sliding"],
            "Critical": ["sliding"],
        },
        "limitations": [
            "Labels originate from synthetic state regimes, not independently observed landslide events.",
            "AI1 PWP predictions are approximate and inherit the errors of Module 7.",
            "MPU6050 signals are simulated; real sensor noise, installation effects and mechanical movement require experimental validation.",
            "The classifier output is not a calibrated real-world landslide probability or a validated safety alarm threshold.",
            "The same saved AI1 model is used for train, validation, test and deployment. This assumes the AI1 training data are separate from Dataset B; if they overlap, use out-of-fold AI1 predictions for AI2 training.",
        ],
        "artifacts": [
            "best_landslide_classifier.joblib",
            "model_comparison_validation.csv",
            "best_model_metrics.csv",
            "predictions_all_splits.csv",
            "test_confusion_matrix.csv",
            "test_classification_report.json",
        ],
    }
    with open(OUTPUT_PATH / "module_08_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n========== MODULE 8: AI LANDSLIDE PREDICTION ==========")
    print(f"Rows: train={len(train)} | validation={len(val)} | test={len(test)}")
    print(f"Features ({len(feature_cols)}): {', '.join(feature_cols)}")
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
    """Predict Normal/Warning/Critical from moisture, AI1 PWP and MPU6050 features."""
    moisture = float(soil_moisture_percent)
    if not 0.0 <= moisture <= 100.0:
        raise ValueError("soil_moisture_percent phải nằm trong khoảng 0–100.")

    pwp_model = artifact.get("pwp_model")
    if pwp_model is None:
        # Backward compatibility with older Module 8 artifacts.
        pwp_model = load_best_model()

    row = {
        MOISTURE_COL: moisture,
        PREDICTED_PWP_COL: max(float(pwp_model.predict(pd.DataFrame(
            {MOISTURE_COL: [moisture]}
        ))[0]), 0.0),
    }
    row.update(mpu_features)

    expected = artifact["feature_columns"]
    missing = set(expected) - set(row)
    if missing:
        raise ValueError(f"Thiếu MPU6050 features: {sorted(missing)}")

    X = pd.DataFrame([{c: row[c] for c in expected}])
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Đầu vào AI2 chứa NaN/Inf.")

    return str(artifact["model"].predict(X)[0])
