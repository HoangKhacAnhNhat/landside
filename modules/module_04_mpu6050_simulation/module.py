import json
import pandas as pd

from config import settings
from core.paths import OUTPUT_DIR
from modules.module_04_mpu6050_simulation.signal_model import simulate_mpu6050_signal


def run_module(scenarios):
    output_dir = OUTPUT_DIR / "module_04"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    combined_path = output_dir / "all_scenarios_mpu6050.csv"

    # Ghi từng scenario riêng để tránh giữ toàn bộ raw signal trong RAM.
    # Sau đó ghép thành file tổng bằng append.
    if combined_path.exists():
        combined_path.unlink()

    for scenario in scenarios:
        signal_df = simulate_mpu6050_signal(scenario)

        scenario_id = scenario["scenario_id"]
        scenario_path = output_dir / f"{scenario_id}_mpu6050_raw.csv"
        signal_df.to_csv(scenario_path, index=False, encoding="utf-8-sig")

        signal_df.to_csv(
            combined_path,
            mode="a",
            header=not combined_path.exists(),
            index=False,
            encoding="utf-8-sig"
        )

        acc_mag = (
            signal_df["acc_x_m_s2"]**2 +
            signal_df["acc_y_m_s2"]**2 +
            signal_df["acc_z_m_s2"]**2
        )**0.5
        gyro_mag = (
            signal_df["gyro_x_deg_s"]**2 +
            signal_df["gyro_y_deg_s"]**2 +
            signal_df["gyro_z_deg_s"]**2
        )**0.5

        all_summaries.append({
            "scenario_id": scenario_id,
            "sample_rate_hz": int(settings.MPU6050_SIMULATION["sample_rate_hz"]),
            "sample_count": int(len(signal_df)),
            "duration_min": float(signal_df["time_min"].iloc[-1]),
            "acc_magnitude_mean_m_s2": float(acc_mag.mean()),
            "acc_magnitude_max_m_s2": float(acc_mag.max()),
            "gyro_magnitude_rms_deg_s": float((gyro_mag.pow(2).mean())**0.5),
            "synthetic_states": ", ".join(signal_df["synthetic_state"].drop_duplicates().tolist()),
            "raw_file": scenario_path.name,
        })

        print(
            f"{scenario_id}: samples={len(signal_df):,}, "
            f"duration={signal_df['time_min'].iloc[-1]:.1f} min, "
            f"states={all_summaries[-1]['synthetic_states']}"
        )

        del signal_df

    summary_df = pd.DataFrame(all_summaries)
    summary_path = output_dir / "mpu6050_simulation_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    metadata = {
        "sample_rate_hz": int(settings.MPU6050_SIMULATION["sample_rate_hz"]),
        "units": {
            "accelerometer": "m/s^2",
            "gyroscope": "degree/s",
            "time": "second and minute",
        },
        "states_are_synthetic": True,
        "state_fraction_schedule": settings.MPU6050_SIMULATION["state_fractions"],
        "note": (
            "Synthetic MPU6050 signals for pipeline development only. "
            "State labels are programmed signal regimes, not experimentally "
            "confirmed landslide labels."
        ),
    }
    metadata_path = output_dir / "mpu6050_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(f"\nĐã lưu tín hiệu tổng: {combined_path}")
    print(f"Đã lưu bảng tổng hợp: {summary_path}")
    print(f"Đã lưu metadata: {metadata_path}")
    return summary_df
