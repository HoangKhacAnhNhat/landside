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
            raise FileNotFoundError(
                f"Không tìm thấy raw signal của {scenario_id}: {raw_path}. "
                "Hãy chạy pipeline đến Module 4 trước."
            )

        raw_df = pd.read_csv(raw_path)
        features_df = process_mpu6050_dataframe(raw_df, scenario_id=scenario_id)

        feature_path = output_dir / f"{scenario_id}_mpu6050_features.csv"
        features_df.to_csv(feature_path, index=False, encoding="utf-8-sig")
        features_df.to_csv(
            combined_path,
            mode="a",
            header=not combined_path.exists(),
            index=False,
            encoding="utf-8-sig"
        )

        all_summaries.append({
            "scenario_id": scenario_id,
            "raw_sample_count": int(len(raw_df)),
            "window_count": int(len(features_df)),
            "window_size_s": float(settings.MPU6050_PROCESSING["window_size_s"]),
            "window_stride_s": float(settings.MPU6050_PROCESSING["window_stride_s"]),
            "filter": settings.MPU6050_PROCESSING["filter_type"],
            "cutoff_hz": float(settings.MPU6050_PROCESSING["lowpass_cutoff_hz"]),
            "feature_file": feature_path.name,
        })

        print(
            f"{scenario_id}: raw={len(raw_df):,} samples -> "
            f"{len(features_df):,} feature windows"
        )
        del raw_df, features_df

    summary_df = pd.DataFrame(all_summaries)
    summary_path = output_dir / "mpu6050_feature_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    metadata = {
        "input": "Module 4 raw MPU6050 signals",
        "filter": {
            "type": settings.MPU6050_PROCESSING["filter_type"],
            "order": settings.MPU6050_PROCESSING["filter_order"],
            "cutoff_hz": settings.MPU6050_PROCESSING["lowpass_cutoff_hz"],
        },
        "window": {
            "size_s": settings.MPU6050_PROCESSING["window_size_s"],
            "stride_s": settings.MPU6050_PROCESSING["window_stride_s"],
            "partial_window": settings.MPU6050_PROCESSING["include_partial_window"],
        },
        "feature_note": (
            "Features are calculated from filtered signals. "
            "Acceleration magnitude RMS contains gravity; "
            "acc_dynamic_magnitude_rms is calculated after subtracting "
            "the per-window mean of each acceleration axis."
        ),
        "label_note": (
            "synthetic_state is inherited from Module 4 programmed signal regimes, "
            "not an experimentally confirmed landslide label."
        ),
    }
    metadata_path = output_dir / "mpu6050_processing_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\nĐã lưu feature dataset: {combined_path}")
    print(f"Đã lưu summary: {summary_path}")
    return summary_df
