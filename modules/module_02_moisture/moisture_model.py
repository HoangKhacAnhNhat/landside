import numpy as np
import pandas as pd

from config import settings

def simulate_moisture(scenario):
    """
    Mô hình kinh nghiệm tối giản:
      - Trong mưa: theta tăng theo lượng mưa từng bước.
      - Sau mưa: theta hồi quy mũ về độ ẩm ban đầu.

    Đây là baseline tạo dữ liệu mô phỏng, chưa phải mô hình thấm Richards.
    """
    dt = int(settings.SIMULATION["time_step_min"])
    post_duration = int(settings.SIMULATION["post_rain_duration_min"])

    intensity = float(scenario["rainfall_intensity_mm_h"])
    rain_duration = int(scenario["rainfall_duration_min"])
    theta0 = float(scenario["moisture_initial_percent"])

    gain = float(settings.MOISTURE_MODEL["gain_percent_per_mm"])
    tau = float(settings.MOISTURE_MODEL["drainage_time_constant_min"])
    theta_min = float(settings.MOISTURE_MODEL["minimum_moisture_percent"])
    theta_max = float(settings.MOISTURE_MODEL["maximum_moisture_percent"])

    # Dùng bước thời gian nguyên phút; thêm mốc cuối nếu thời lượng không chia hết cho dt.
    rain_times = list(np.arange(0, rain_duration + 1e-9, dt, dtype=float))
    if not rain_times or rain_times[-1] < rain_duration:
        rain_times.append(float(rain_duration))
    post_times = list(np.arange(rain_duration + dt, rain_duration + post_duration + 1e-9, dt, dtype=float))
    times = sorted(set(rain_times + post_times))

    rows = []
    theta = theta0

    for t in times:
        if t <= rain_duration:
            # Tính lượng mưa tích lũy đến thời điểm t.
            rainfall_cumulative = intensity * t / 60.0
            theta = theta0 + gain * rainfall_cumulative
            phase = "rain" if t > 0 else "initial"
            rainfall_rate = intensity if t < rain_duration else 0.0
        else:
            elapsed_after_rain = t - rain_duration
            rainfall_cumulative = intensity * rain_duration / 60.0
            theta_peak = theta0 + gain * rainfall_cumulative
            theta = theta0 + (theta_peak - theta0) * np.exp(-elapsed_after_rain / tau)
            phase = "post_rain"
            rainfall_rate = 0.0

        theta = float(np.clip(theta, theta_min, theta_max))
        rows.append({
            "scenario_id": scenario["scenario_id"],
            "time_min": float(t),
            "phase": phase,
            "rainfall_rate_mm_h": float(rainfall_rate),
            "rainfall_cumulative_mm": float(rainfall_cumulative),
            "soil_moisture_percent": theta,
        })

    return pd.DataFrame(rows)
