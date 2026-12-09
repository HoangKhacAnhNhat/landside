import pandas as pd

from core.paths import OUTPUT_DIR
from modules.module_03_pore_pressure.pore_pressure_model import simulate_pore_pressure


def run_module(moisture_df):
    output_dir = OUTPUT_DIR / "module_03"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_frames = []
    summaries = []

    for scenario_id, group in moisture_df.groupby("scenario_id", sort=False):
        result = simulate_pore_pressure(group)
        all_frames.append(result)

        file_path = output_dir / f"{scenario_id}_pore_pressure.csv"
        result.to_csv(file_path, index=False, encoding="utf-8-sig")

        peak_idx = result["pore_pressure_kpa"].idxmax()
        summaries.append({
            "scenario_id": scenario_id,
            "peak_pore_pressure_kpa": float(result.loc[peak_idx, "pore_pressure_kpa"]),
            "peak_time_min": float(result.loc[peak_idx, "time_min"]),
            "final_pore_pressure_kpa": float(result.iloc[-1]["pore_pressure_kpa"]),
            "maximum_moisture_percent": float(result["soil_moisture_percent"].max()),
            "maximum_wetness_drive": float(result["wetness_drive"].max()),
        })

        print(
            f"{scenario_id}: "
            f"u_peak={summaries[-1]['peak_pore_pressure_kpa']:.3f} kPa "
            f"at t={summaries[-1]['peak_time_min']:.1f} min"
        )

    combined = pd.concat(all_frames, ignore_index=True)
    combined_path = output_dir / "all_scenarios_pore_pressure.csv"
    combined.to_csv(combined_path, index=False, encoding="utf-8-sig")

    summary_df = pd.DataFrame(summaries)
    summary_path = output_dir / "pore_pressure_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"Đã lưu dữ liệu tổng Module 3: {combined_path}")
    print(f"Đã lưu bảng tổng hợp Module 3: {summary_path}")
    return combined, summary_df
