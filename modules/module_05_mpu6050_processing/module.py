"""Module 5: xử lý RAW MPU6050 và xuất 5 feature đồng bộ ESP32."""
import json
import pandas as pd
from config import settings
from core.paths import OUTPUT_DIR
from modules.module_05_mpu6050_processing.feature_extractor import process_mpu6050_dataframe


def run_module(scenarios):
    raw_dir = OUTPUT_DIR / "module_04"
    output_dir = OUTPUT_DIR / "module_05"
    output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries = []
    combined_path = output_dir / "all_scenarios_mpu6050_features.csv"
    if combined_path.exists():
        combined_path.unlink()

    for scenario in scenarios:
        scenario_id = scenario["scenario_id"]
        raw_path = raw_dir / f"{scenario_id}_mpu6050_raw.csv"
        if not raw_path.exists():
            raise FileNotFoundError(f"Không tìm thấy RAW của {scenario_id}: {raw_path}. Chạy Module 4 trước.")
        raw_df = pd.read_csv(raw_path)
        features_df = process_mpu6050_dataframe(raw_df, scenario_id=scenario_id)
        feature_path = output_dir / f"{scenario_id}_mpu6050_features.csv"
        features_df.to_csv(feature_path, index=False, encoding="utf-8-sig")
        features_df.to_csv(combined_path, mode="a", header=not combined_path.exists(), index=False, encoding="utf-8-sig")
        cfg = settings.MPU6050_PROCESSING
        all_summaries.append({
            "scenario_id": scenario_id,
            "raw_sample_count": int(len(raw_df)),
            "window_count": int(len(features_df)),
            "sample_rate_hz": float(cfg["sample_rate_hz"]),
            "calibration_samples": int(cfg["calibration_samples"]),
            "gravity_ema_alpha": float(cfg["gravity_ema_alpha"]),
            "window_size_s": float(cfg["window_size_s"]),
            "window_stride_s": float(cfg["window_stride_s"]),
            "feature_file": feature_path.name,
        })
        print(f"{scenario_id}: raw={len(raw_df):,} -> feature_windows={len(features_df):,}")

    summary_df = pd.DataFrame(all_summaries)
    summary_path = output_dir / "mpu6050_feature_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    metadata = {
        "input": "Module 4 RAW MPU6050 or ESP32 RAW CSV",
        "sample_rate_hz": settings.MPU6050_PROCESSING["sample_rate_hz"],
        "calibration_samples": settings.MPU6050_PROCESSING["calibration_samples"],
        "gravity_ema_alpha": settings.MPU6050_PROCESSING["gravity_ema_alpha"],
        "window_size_s": settings.MPU6050_PROCESSING["window_size_s"],
        "window_stride_s": settings.MPU6050_PROCESSING["window_stride_s"],
        "feature_columns": ["acc_magnitude_mean_g", "dynamic_rms_g", "dynamic_variance_m_s4", "gyro_rms_deg_s", "tilt_reference_mean_deg"],
        "processing_note": "Calibration + gyro bias + causal 3-axis gravity EMA + 3D relative tilt. Existing derived columns are reused to prevent double processing. No Butterworth zero-phase filter is applied.",
        "label_note": "synthetic_state is a simulated regime label, not an experimentally confirmed landslide label."
    }
    metadata_path = output_dir / "mpu6050_processing_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu feature dataset: {combined_path}")
    print(f"Đã lưu summary: {summary_path}")
    return summary_df
