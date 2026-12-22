import json
import os
import pandas as pd

from config import settings
from core.paths import OUTPUT_DIR
from modules.module_04_mpu6050_simulation.signal_model import (
    simulate_mpu6050_signal,
    extract_mpu6050_features,
)


def run_module(scenarios):
    output_dir = OUTPUT_DIR / "module_04"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    combined_raw_path = output_dir / "all_scenarios_mpu6050.csv"
    combined_features_path = output_dir / "all_scenarios_mpu6050_features.csv"

    for path in (combined_raw_path, combined_features_path):
        if path.exists():
            path.unlink()

    for scenario in scenarios:
        signal_df = simulate_mpu6050_signal(scenario)
        feature_df = extract_mpu6050_features(signal_df)

        scenario_id = scenario["scenario_id"]
        raw_path = output_dir / f"{scenario_id}_mpu6050_raw.csv"
        feature_path = output_dir / f"{scenario_id}_mpu6050_features.csv"

        print("\n========== DEBUG MODULE 4 ==========")
        print("ROOT:", repr(str(OUTPUT_DIR.parent)))
        print("OUTPUT_DIR:", repr(str(output_dir)))
        print("RAW_PATH:", repr(str(raw_path)))
        print("PATH TYPE:", type(raw_path))
        print("DIR EXISTS:", output_dir.exists())
        print("DIR IS DIRECTORY:", output_dir.is_dir())
        print("PATH LENGTH:", len(str(raw_path)))

        try:
            with open(raw_path, "w", encoding="utf-8-sig") as f:
                f.write("test\n")

            os.remove(raw_path)

            signal_df.to_csv(
                raw_path,
                index=False,
                encoding="utf-8-sig"
            )

            print("SAVE RAW SUCCESS")

        except Exception as e:
            print("SAVE RAW ERROR:", repr(e))
            raise
        feature_df.to_csv(feature_path, index=False, encoding="utf-8-sig")

        signal_df.to_csv(
            combined_raw_path,
            mode="a",
            header=not combined_raw_path.exists(),
            index=False,
            encoding="utf-8-sig",
        )
        feature_df.insert(0, "scenario_id", scenario_id)
        feature_df.to_csv(
            combined_features_path,
            mode="a",
            header=not combined_features_path.exists(),
            index=False,
            encoding="utf-8-sig",
        )

        acc_mag = (
            signal_df["acc_x_m_s2"]**2
            + signal_df["acc_y_m_s2"]**2
            + signal_df["acc_z_m_s2"]**2
        )**0.5
        gyro_mag = (
            signal_df["gyro_x_deg_s"]**2
            + signal_df["gyro_y_deg_s"]**2
            + signal_df["gyro_z_deg_s"]**2
        )**0.5

        all_summaries.append({
            "scenario_id": scenario_id,
            "sample_rate_hz": int(settings.MPU6050_SIMULATION["sample_rate_hz"]),
            "sample_count": int(len(signal_df)),
            "feature_window_count": int(len(feature_df)),
            "duration_min": float(signal_df["time_min"].iloc[-1]),
            "acc_magnitude_mean_m_s2": float(acc_mag.mean()),
            "acc_magnitude_max_m_s2": float(acc_mag.max()),
            "gyro_magnitude_rms_deg_s": float((gyro_mag.pow(2).mean())**0.5),
            "synthetic_states": ", ".join(
                signal_df["synthetic_state"].drop_duplicates().tolist()
            ),
            "raw_file": raw_path.name,
            "feature_file": feature_path.name,
        })

        print(
            f"{scenario_id}: raw_samples={len(signal_df):,}, "
            f"feature_windows={len(feature_df):,}, "
            f"duration={signal_df['time_min'].iloc[-1]:.1f} min"
        )
        del signal_df, feature_df

    summary_df = pd.DataFrame(all_summaries)
    summary_path = output_dir / "mpu6050_simulation_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    metadata = {
        "sample_rate_hz": int(settings.MPU6050_SIMULATION["sample_rate_hz"]),
        "calibration_samples": 50,
        "calibration_duration_sec": 5,
        "gravity_ema_alpha": 0.08,
        "window_samples": 100,
        "window_duration_sec": 10,
        "tilt_definition": (
            "3D angle between initial gravity vector (mean of first 50 samples) "
            "and current EMA gravity vector"
        ),
        "feature_columns": [
            "acc_magnitude_mean_g",
            "dynamic_rms_g",
            "dynamic_variance_m_s4",
            "gyro_rms_deg_s",
            "tilt_reference_mean_deg",
        ],
        "states_are_synthetic": True,
        "state_fraction_schedule": settings.MPU6050_SIMULATION["state_fractions"],
        "note": (
            "Synthetic MPU6050 signals processed with the ESP32-style pipeline. "
            "First 50 samples are calibration only and excluded from feature windows. "
            "The final incomplete 100-sample window is discarded, matching the sender. "
            "Synthetic states are programmed regimes, not experimentally confirmed "
            "landslide labels. Simulation and firmware tilt calculation must use "
            "the same 3D definition for strict feature comparability."
        ),
    }
    metadata_path = output_dir / "mpu6050_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nĐã lưu tín hiệu RAW tổng: {combined_raw_path}")
    print(f"Đã lưu feature tổng: {combined_features_path}")
    print(f"Đã lưu bảng tổng hợp: {summary_path}")
    print(f"Đã lưu metadata: {metadata_path}")
    return summary_df
