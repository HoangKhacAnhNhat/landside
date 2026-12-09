"""Module 7: train and evaluate an AI virtual positive pore-water-pressure sensor."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from core.paths import OUTPUT_DIR
from modules.module_07_virtual_pwp.model import build_models

MODULE6_DATA_DIR = OUTPUT_DIR / "module_06" / "dataset_A_virtual_pwp"
MODULE7_OUTPUT_DIR = OUTPUT_DIR / "module_07" / "virtual_pwp"
DATASET_NAME = "dataset_A_virtual_pwp"
FEATURE_COL = "feature_soil_moisture_percent"
TARGET_COL = "target_pore_pressure_kpa"
REQUIRED_COLS = {"scenario_id", "time_min", "phase", FEATURE_COL, TARGET_COL, "split"}


def _metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "mae_kpa": float(mean_absolute_error(y_true, y_pred)),
        "rmse_kpa": rmse,
        # R2 is undefined for a single observation and unstable for tiny/near-constant sets.
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else None,
    }


def _load_splits():
    paths = {
        name: MODULE6_DATA_DIR / f"{DATASET_NAME}_{name}.csv"
        for name in ("train", "validation", "test")
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Không tìm thấy Dataset A. Hãy chạy Module 6 trước: " + ", ".join(missing)
        )
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    for name, frame in frames.items():
        absent = REQUIRED_COLS - set(frame.columns)
        if absent:
            raise ValueError(f"Dataset {name} thiếu cột: {sorted(absent)}")
        if frame[[FEATURE_COL, TARGET_COL]].isna().any().any():
            raise ValueError(f"Dataset {name} có giá trị thiếu ở feature/target.")
        if (frame[TARGET_COL] < 0).any():
            raise ValueError(f"Dataset {name} có PWP âm; Module 7 chỉ dự đoán PWP dương.")
    return frames


def _predict_frame(model, frame, split_name):
    result = frame[["scenario_id", "time_min", "phase", FEATURE_COL, TARGET_COL]].copy()
    result["predicted_pore_pressure_kpa"] = np.maximum(
        model.predict(frame[[FEATURE_COL]]), 0.0
    )
    result["residual_kpa"] = (
        result[TARGET_COL] - result["predicted_pore_pressure_kpa"]
    )
    result["split"] = split_name
    return result


def run_module():
    MODULE7_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = _load_splits()
    train_df, val_df, test_df = frames["train"], frames["validation"], frames["test"]
    X_train, y_train = train_df[[FEATURE_COL]], train_df[TARGET_COL]
    X_val, y_val = val_df[[FEATURE_COL]], val_df[TARGET_COL]
    X_test, y_test = test_df[[FEATURE_COL]], test_df[TARGET_COL]

    # Train candidates on train only. Validation chooses the model; test is kept untouched.
    candidate_rows = []
    fitted_models = {}
    for model_name, model in build_models().items():
        model.fit(X_train, y_train)
        fitted_models[model_name] = model
        val_pred = np.maximum(model.predict(X_val), 0.0)
        candidate_rows.append({"model": model_name, **_metrics(y_val, val_pred)})

    comparison = pd.DataFrame(candidate_rows).sort_values(
        ["mae_kpa", "rmse_kpa"], ascending=True
    ).reset_index(drop=True)
    best_name = str(comparison.iloc[0]["model"])
    best_model = fitted_models[best_name]

    prediction_frames = []
    metrics_rows = []
    for split_name, frame in frames.items():
        pred_frame = _predict_frame(best_model, frame, split_name)
        prediction_frames.append(pred_frame)
        metrics_rows.append({
            "split": split_name,
            "model": best_name,
            **_metrics(frame[TARGET_COL], pred_frame["predicted_pore_pressure_kpa"]),
        })

    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics_df = pd.DataFrame(metrics_rows)
    comparison.to_csv(MODULE7_OUTPUT_DIR / "model_comparison_validation.csv", index=False)
    metrics_df.to_csv(MODULE7_OUTPUT_DIR / "best_model_metrics.csv", index=False)
    predictions.to_csv(MODULE7_OUTPUT_DIR / "predictions_all_splits.csv", index=False)
    joblib.dump(best_model, MODULE7_OUTPUT_DIR / "best_virtual_pwp_model.joblib")

    train_x_min = float(X_train[FEATURE_COL].min())
    train_x_max = float(X_train[FEATURE_COL].max())
    val_outside = int(((X_val[FEATURE_COL] < train_x_min) | (X_val[FEATURE_COL] > train_x_max)).sum())
    test_outside = int(((X_test[FEATURE_COL] < train_x_min) | (X_test[FEATURE_COL] > train_x_max)).sum())
    report = {
        "module": "Module 7 - AI Virtual PWP Sensor",
        "feature": FEATURE_COL,
        "target": TARGET_COL,
        "selected_model": best_name,
        "selection_rule": "Lowest validation MAE; test split was not used for model selection.",
        "split_rows": {name: int(len(frame)) for name, frame in frames.items()},
        "training_feature_range_percent": [train_x_min, train_x_max],
        "training_target_range_kpa": [float(y_train.min()), float(y_train.max())],
        "validation_feature_values_outside_training_range": val_outside,
        "test_feature_values_outside_training_range": test_outside,
        "scientific_limitations": [
            "PWP labels are synthetic outputs from Module 3, not measured pore pressure.",
            "Only one input feature (soil moisture) is used; wetting/drainage hysteresis may make the mapping non-unique.",
            "Each split currently contains a different rainfall-duration scenario, so validation/test assess scenario transfer and may require extrapolation.",
            "Only one training scenario and 71 training rows are currently available; results are preliminary.",
        ],
        "model_file": "best_virtual_pwp_model.joblib",
    }
    with open(MODULE7_OUTPUT_DIR / "module_07_report.json", "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("\n========== MODULE 7: AI VIRTUAL PWP SENSOR ==========")
    print(f"Training rows: {len(train_df)} | Validation rows: {len(val_df)} | Test rows: {len(test_df)}")
    print("\nValidation model comparison:")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nSelected model: {best_name}")
    print("\nFinal metrics:")
    print(metrics_df.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"\nFeature range in train: {train_x_min:.3f}% - {train_x_max:.3f}%")
    print(f"Validation/test rows outside training range: {val_outside}/{len(val_df)} and {test_outside}/{len(test_df)}")
    print(f"Outputs: {MODULE7_OUTPUT_DIR}")
    return best_model, comparison, metrics_df, predictions


def predict_pore_pressure(model, soil_moisture_percent: float) -> float:
    """Predict non-negative PWP (kPa) for one soil-moisture value."""
    if not np.isfinite(soil_moisture_percent):
        raise ValueError("Soil moisture must be a finite number.")
    prediction = model.predict(pd.DataFrame({FEATURE_COL: [float(soil_moisture_percent)]}))[0]
    return float(max(0.0, prediction))


def load_best_model(path: str | Path | None = None):
    """Load the saved Module 7 model."""
    model_path = Path(path) if path else MODULE7_OUTPUT_DIR / "best_virtual_pwp_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Chưa có model Module 7: {model_path}")
    return joblib.load(model_path)
