"""Module 7: AI1 virtual PWP model trained across normalized 0-100% moisture range.
The sole predictor remains soil moisture. Labels are synthetic Module 3 outputs.
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from core.paths import OUTPUT_DIR
from modules.module_07_virtual_pwp.model import build_models

OUT_DIR = OUTPUT_DIR / "module_07" / "virtual_pwp"
DATA_PATH = OUT_DIR / "dataset_A_full_range.csv"
FEATURE = "feature_soil_moisture_percent"
TARGET = "target_pore_pressure_kpa"
REQUIRED = {"scenario_id", "time_min", "phase", FEATURE, TARGET, "initial_moisture_percent", "split"}


def _metrics(y, pred):
    return {
        "mae_kpa": float(mean_absolute_error(y, pred)),
        "rmse_kpa": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)) if len(y) > 1 else None,
    }


def _read_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Chưa có {DATA_PATH}. Chạy scripts/build_dataset_A_full_range.py trước.")
    df = pd.read_csv(DATA_PATH)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Dataset thiếu cột: {sorted(missing)}")
    if df.empty or df[[FEATURE, TARGET, "initial_moisture_percent"]].isna().any().any():
        raise ValueError("Dataset rỗng hoặc có giá trị thiếu.")
    if not df[FEATURE].between(0, 100).all():
        raise ValueError("Độ ẩm đầu vào phải nằm trong 0-100%.")
    if (df[TARGET] < 0).any():
        raise ValueError("Module 7 chỉ huấn luyện PWP dương.")
    return df


def run_module():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = _read_data()
    train = df[df.split == "train"].copy()
    val = df[df.split == "validation"].copy()
    test = df[df.split == "test"].copy()
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("Train/validation/test phải đều có dữ liệu.")

    rows, fitted = [], {}
    for name, model in build_models().items():
        model.fit(train[[FEATURE]], train[TARGET])
        pred = np.maximum(model.predict(val[[FEATURE]]), 0.0)
        rows.append({"model": name, **_metrics(val[TARGET], pred)})
        fitted[name] = model
    comparison = pd.DataFrame(rows).sort_values(["mae_kpa", "rmse_kpa"]).reset_index(drop=True)
    best_name = str(comparison.iloc[0].model)
    best = fitted[best_name]

    metric_rows, pred_frames = [], []
    for split_name, frame in (("train", train), ("validation", val), ("test", test)):
        pred = np.maximum(best.predict(frame[[FEATURE]]), 0.0)
        metric_rows.append({"split": split_name, "model": best_name, **_metrics(frame[TARGET], pred)})
        out = frame.copy()
        out["predicted_pore_pressure_kpa"] = pred
        out["residual_kpa"] = out[TARGET] - pred
        pred_frames.append(out)

    # Report test error by starting-moisture group to reveal weak regions.
    test_pred = np.maximum(best.predict(test[[FEATURE]]), 0.0)
    test_eval = test.copy()
    test_eval["prediction"] = test_pred
    by_level = []
    for level, group in test_eval.groupby("initial_moisture_percent"):
        by_level.append({"initial_moisture_percent": float(level), "rows": len(group), **_metrics(group[TARGET], group.prediction)})

    # Dense curve is for inspection only; it does not create new target labels.
    grid = pd.DataFrame({FEATURE: np.arange(0.0, 100.01, 1.0)})
    grid["predicted_pore_pressure_kpa"] = np.maximum(best.predict(grid[[FEATURE]]), 0.0)
    grid.to_csv(OUT_DIR / "ai1_prediction_curve_0_100.csv", index=False, encoding="utf-8-sig")
    comparison.to_csv(OUT_DIR / "model_comparison_validation.csv", index=False, encoding="utf-8-sig")
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUT_DIR / "best_model_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_level).to_csv(OUT_DIR / "test_metrics_by_initial_moisture.csv", index=False, encoding="utf-8-sig")
    pd.concat(pred_frames, ignore_index=True).to_csv(OUT_DIR / "predictions_all_splits.csv", index=False, encoding="utf-8-sig")
    joblib.dump(best, OUT_DIR / "best_virtual_pwp_model.joblib")

    report = {
        "module": "AI1 virtual PWP - full normalized moisture range",
        "feature": FEATURE,
        "target": TARGET,
        "selected_model": best_name,
        "rows": {"train": len(train), "validation": len(val), "test": len(test)},
        "initial_moisture_levels": sorted(df.initial_moisture_percent.unique().astype(float).tolist()),
        "feature_range_percent": [float(df[FEATURE].min()), float(df[FEATURE].max())],
        "split_initial_moisture_levels": {s: sorted(df.loc[df.split == s, "initial_moisture_percent"].unique().astype(float).tolist()) for s in ("train", "validation", "test")},
        "validation_comparison": comparison.to_dict(orient="records"),
        "metrics": metric_rows,
        "test_metrics_by_initial_moisture": by_level,
        "limitations": [
            "0-100% is a normalized sensor-input scale, not calibrated volumetric water content.",
            "PWP targets are synthetic outputs of unchanged Module 3, not physical sensor measurements.",
            "The only AI input is soil moisture. The same moisture may map to different PWP values because wetting/drainage history is not provided.",
            "The model is an approximate surrogate of the Module 3 label generator, not a validated physical PWP sensor.",
        ],
    }
    (OUT_DIR / "module_07_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n========== MODULE 7: AI VIRTUAL PWP (0-100%) ==========")
    print(f"Rows: train={len(train)} | validation={len(val)} | test={len(test)}")
    print("\nValidation comparison:")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nSelected model: {best_name}")
    print("\nFinal metrics:")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nFeature coverage: {df[FEATURE].min():.2f}% - {df[FEATURE].max():.2f}%")
    print(f"Outputs: {OUT_DIR}")
    return best, comparison, metrics


def predict_pore_pressure(model, soil_moisture_percent: float) -> float:
    value = float(soil_moisture_percent)
    if not np.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("Soil moisture input must be within 0-100%.")
    x = pd.DataFrame({FEATURE: [value]})
    return float(max(0.0, model.predict(x)[0]))


def load_best_model(path: str | Path | None = None):
    model_path = Path(path) if path else OUT_DIR / "best_virtual_pwp_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Chưa có model Module 7: {model_path}")
    return joblib.load(model_path)
