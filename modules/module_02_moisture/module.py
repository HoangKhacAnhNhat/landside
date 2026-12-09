import pandas as pd

from core.paths import MODULE2_OUTPUT_DIR
from modules.module_02_moisture.moisture_model import simulate_moisture

def run_module(scenarios):
    all_frames = []
    summaries = []

    for scenario in scenarios:
        df = simulate_moisture(scenario)
        all_frames.append(df)

        scenario_file = MODULE2_OUTPUT_DIR / f"{scenario['scenario_id']}.csv"
        df.to_csv(scenario_file, index=False, encoding="utf-8-sig")

        peak_idx = df["soil_moisture_percent"].idxmax()
        summaries.append({
            "scenario_id": scenario["scenario_id"],
            "initial_moisture_percent": scenario["moisture_initial_percent"],
            "peak_moisture_percent": float(df.loc[peak_idx, "soil_moisture_percent"]),
            "peak_time_min": float(df.loc[peak_idx, "time_min"]),
            "final_moisture_percent": float(df.iloc[-1]["soil_moisture_percent"]),
            "rainfall_total_mm": scenario["rainfall_total_mm"],
        })

        print(
            f"{scenario['scenario_id']}: "
            f"theta_peak={summaries[-1]['peak_moisture_percent']:.2f}% "
            f"at t={summaries[-1]['peak_time_min']:.1f} min"
        )

    combined = pd.concat(all_frames, ignore_index=True)
    combined_path = MODULE2_OUTPUT_DIR / "all_scenarios_moisture.csv"
    combined.to_csv(combined_path, index=False, encoding="utf-8-sig")

    summary_df = pd.DataFrame(summaries)
    summary_path = MODULE2_OUTPUT_DIR / "moisture_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"\nĐã lưu dữ liệu tổng: {combined_path}")
    print(f"Đã lưu bảng tổng hợp: {summary_path}")
    return combined, summary_df
