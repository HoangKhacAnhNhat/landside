import numpy as np
import pandas as pd

from config import settings


def simulate_pore_pressure(moisture_df):
    """
    Mô phỏng áp lực nước lỗ rỗng dương theo mô hình hiện tượng.

    1) Lọc trễ độ ẩm để biểu diễn đáp ứng có độ trễ:
       d(theta_delayed)/dt = (theta - theta_delayed) / tau_theta

    2) Chuyển độ ẩm trễ thành mức kích hoạt sinh áp:
       S = clip((theta_delayed - theta_critical) /
                (theta_reference - theta_critical), 0, 1)

    3) Sinh và tiêu tán áp lực:
       du/dt = kg*S*(1 - u/u_max) - kr*u

    u được giữ không âm và không vượt quá u_max.
    Đây là nhãn áp lực tổng hợp để nghiên cứu pipeline, không phải kết quả
    đo hoặc dự báo áp lực thực đã được hiệu chuẩn.
    """
    if moisture_df.empty:
        raise ValueError("Dữ liệu độ ẩm đầu vào đang rỗng.")

    required = {
        "scenario_id", "time_min", "phase", "soil_moisture_percent",
        "rainfall_rate_mm_h", "rainfall_cumulative_mm"
    }
    missing = required - set(moisture_df.columns)
    if missing:
        raise ValueError(f"Thiếu cột đầu vào Module 2: {sorted(missing)}")

    cfg = settings.PORE_PRESSURE_MODEL
    theta_critical = float(cfg["critical_moisture_percent"])
    theta_reference = float(cfg["upper_moisture_reference_percent"])
    tau_theta = float(cfg["moisture_response_time_min"])
    kg = float(cfg["generation_rate_kpa_per_min"])
    kr = float(cfg["relaxation_rate_per_min"])
    u_max = float(cfg["maximum_pressure_kpa"])

    outputs = []

    for scenario_id, group in moisture_df.groupby("scenario_id", sort=False):
        group = group.sort_values("time_min").reset_index(drop=True)
        theta_delayed = float(group.loc[0, "soil_moisture_percent"])
        pressure = 0.0
        previous_time = float(group.loc[0, "time_min"])

        for i, row in group.iterrows():
            time_min = float(row["time_min"])
            theta = float(row["soil_moisture_percent"])
            dt = 0.0 if i == 0 else time_min - previous_time
            if dt < 0:
                raise ValueError(f"Thời gian không tăng trong scenario {scenario_id}.")

            if dt > 0:
                # Cập nhật độ ẩm có độ trễ bằng nghiệm rời rạc ổn định của bộ lọc bậc 1.
                alpha = 1.0 - np.exp(-dt / tau_theta)
                theta_delayed += alpha * (theta - theta_delayed)

                wetness_drive = np.clip(
                    (theta_delayed - theta_critical) /
                    (theta_reference - theta_critical),
                    0.0, 1.0
                )

                pressure_rate = (
                    kg * wetness_drive * (1.0 - pressure / u_max)
                    - kr * pressure
                )
                pressure = float(np.clip(
                    pressure + pressure_rate * dt,
                    0.0, u_max
                ))
            else:
                wetness_drive = np.clip(
                    (theta_delayed - theta_critical) /
                    (theta_reference - theta_critical),
                    0.0, 1.0
                )
                pressure_rate = 0.0

            outputs.append({
                "scenario_id": scenario_id,
                "time_min": time_min,
                "phase": row["phase"],
                "rainfall_rate_mm_h": float(row["rainfall_rate_mm_h"]),
                "rainfall_cumulative_mm": float(row["rainfall_cumulative_mm"]),
                "soil_moisture_percent": theta,
                "delayed_moisture_percent": float(theta_delayed),
                "wetness_drive": float(wetness_drive),
                "pore_pressure_kpa": pressure,
                "pore_pressure_rate_kpa_min": float(pressure_rate),
                "pressure_generation_active": bool(wetness_drive > 0 and pressure < u_max),
            })
            previous_time = time_min

    return pd.DataFrame(outputs)
