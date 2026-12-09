import numpy as np
import pandas as pd

from config import settings


STATE_NAMES = ("normal", "disturbance", "pre_sliding", "sliding")


def _state_for_elapsed_time(time_s, total_duration_s, fractions):
    """Gán trạng thái tín hiệu tổng hợp theo các mốc tỷ lệ thời gian."""
    ratio = 0.0 if total_duration_s <= 0 else time_s / total_duration_s
    if ratio < fractions["normal_end"]:
        return "normal"
    if ratio < fractions["disturbance_end"]:
        return "disturbance"
    if ratio < fractions["pre_sliding_end"]:
        return "pre_sliding"
    return "sliding"


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def simulate_mpu6050_signal(scenario, moisture_df=None, pwp_df=None):
    """
    Tạo tín hiệu MPU6050 tổng hợp 6 trục ở tần số lấy mẫu cấu hình.

    Accelerometer:
      - Bao gồm thành phần trọng lực chiếu lên các trục do góc nghiêng.
      - Có dao động nền, rung động tăng theo trạng thái và nhiễu trắng.

    Gyroscope:
      - Là vận tốc góc do thay đổi góc nghiêng + dao động quay + nhiễu.

    Các trạng thái normal/disturbance/pre_sliding/sliding được gán theo
    tỷ lệ thời gian tổng hợp. Chúng không phải nhãn sạt lở thực nghiệm.
    """
    cfg = settings.MPU6050_SIMULATION
    fs = int(cfg["sample_rate_hz"])
    if fs <= 0:
        raise ValueError("sample_rate_hz phải lớn hơn 0.")

    rain_duration_s = float(scenario["rainfall_duration_min"]) * 60.0
    post_duration_s = float(settings.SIMULATION["post_rain_duration_min"]) * 60.0
    total_duration_s = rain_duration_s + post_duration_s

    n_samples = int(round(total_duration_s * fs)) + 1
    time_s = np.arange(n_samples, dtype=np.float64) / fs
    time_min = time_s / 60.0

    fractions = cfg["state_fractions"]
    if not (0 < fractions["normal_end"] < fractions["disturbance_end"]
            < fractions["pre_sliding_end"] < 1):
        raise ValueError("state_fractions phải tăng dần và nằm trong khoảng (0, 1).")

    ratio = time_s / total_duration_s if total_duration_s else np.zeros_like(time_s)
    state = np.full(n_samples, "sliding", dtype=object)
    state[ratio < fractions["pre_sliding_end"]] = "pre_sliding"
    state[ratio < fractions["disturbance_end"]] = "disturbance"
    state[ratio < fractions["normal_end"]] = "normal"

    # Biên độ theo trạng thái.
    acc_amp_map = cfg["acc_vibration_amplitude_m_s2"]
    gyro_amp_map = cfg["gyro_vibration_amplitude_deg_s"]
    tilt_map = cfg["max_tilt_deg"]

    acc_amp = np.select(
        [state == name for name in STATE_NAMES],
        [acc_amp_map[name] for name in STATE_NAMES],
        default=acc_amp_map["sliding"]
    ).astype(np.float64)
    gyro_amp = np.select(
        [state == name for name in STATE_NAMES],
        [gyro_amp_map[name] for name in STATE_NAMES],
        default=gyro_amp_map["sliding"]
    ).astype(np.float64)
    tilt_max = np.select(
        [state == name for name in STATE_NAMES],
        [tilt_map[name] for name in STATE_NAMES],
        default=tilt_map["sliding"]
    ).astype(np.float64)

    # Góc nghiêng tổng hợp tăng dần, sau đó tăng rõ hơn ở pha trượt.
    # Dùng các thành phần trơn để tránh bước nhảy không thực tế ở ranh giới pha.
    tilt_progress = np.clip(
        (ratio - fractions["normal_end"]) / (1.0 - fractions["normal_end"]),
        0.0, 1.0
    )
    tilt_progress = _smoothstep(tilt_progress)
    tilt_x_deg = tilt_max * tilt_progress * np.sin(2 * np.pi * 0.035 * time_s)
    tilt_y_deg = 0.65 * tilt_max * tilt_progress * np.sin(2 * np.pi * 0.027 * time_s + 0.7)

    # Trong pha trượt, bổ sung một thành phần nghiêng chậm một chiều.
    slide_progress = np.clip(
        (ratio - fractions["pre_sliding_end"]) /
        (1.0 - fractions["pre_sliding_end"]), 0.0, 1.0
    )
    tilt_x_deg += 0.45 * tilt_map["sliding"] * _smoothstep(slide_progress)
    tilt_y_deg += 0.20 * tilt_map["sliding"] * _smoothstep(slide_progress)

    # Đạo hàm góc nghiêng thành vận tốc góc (deg/s).
    dt = 1.0 / fs
    gyro_tilt_x = np.gradient(tilt_x_deg, dt)
    gyro_tilt_y = np.gradient(tilt_y_deg, dt)

    # Sinh dao động đa tần, có pha ngẫu nhiên tái lập được theo scenario.
    seed_offset = sum(ord(ch) for ch in str(scenario["scenario_id"]))
    rng = np.random.default_rng(int(cfg["random_seed"]) + seed_offset)

    base_freqs = cfg["base_vibration_hz"]
    disturbance_freqs = cfg["disturbance_vibration_hz"]
    sliding_freqs = cfg["sliding_vibration_hz"]

    def sinusoid(freq, phase):
        return np.sin(2.0 * np.pi * float(freq) * time_s + phase)

    phase_a = rng.uniform(0, 2*np.pi, size=6)
    base_signal = (
        0.60 * sinusoid(base_freqs[0], phase_a[0]) +
        0.40 * sinusoid(base_freqs[1], phase_a[1])
    )
    disturbance_signal = (
        0.55 * sinusoid(disturbance_freqs[0], phase_a[2]) +
        0.45 * sinusoid(disturbance_freqs[1], phase_a[3])
    )
    sliding_signal = (
        0.55 * sinusoid(sliding_freqs[0], phase_a[4]) +
        0.45 * sinusoid(sliding_freqs[1], phase_a[5])
    )

    # Cường độ thành phần rung phụ thuộc trạng thái; vẫn giữ dao động nền.
    state_extra = np.select(
        [state == "normal", state == "disturbance",
         state == "pre_sliding", state == "sliding"],
        [0.0, 0.35, 0.70, 1.0],
        default=0.0
    )
    vibration = base_signal + state_extra * (0.55 * disturbance_signal + 0.45 * sliding_signal)

    # Các trục có pha/hệ số khác nhau để tránh ba trục giống hệt nhau.
    acc_vib_x = acc_amp * vibration
    acc_vib_y = acc_amp * (0.80 * np.sin(2*np.pi*1.7*time_s + phase_a[1]) + 0.20*vibration)
    acc_vib_z = acc_amp * (0.65 * np.sin(2*np.pi*2.3*time_s + phase_a[3]) + 0.35*vibration)

    gyro_vib_x = gyro_amp * (0.70 * np.sin(2*np.pi*1.1*time_s + phase_a[2]) + 0.30*vibration)
    gyro_vib_y = gyro_amp * (0.75 * np.sin(2*np.pi*1.5*time_s + phase_a[4]) + 0.25*vibration)
    gyro_vib_z = gyro_amp * (0.60 * np.sin(2*np.pi*0.9*time_s + phase_a[5]) + 0.40*vibration)

    # Gia tốc kế đo specific force; khi đứng yên, độ lớn xấp xỉ g.
    # Chiếu vector trọng lực theo góc nghiêng hai trục (x, y).
    tx = np.deg2rad(tilt_x_deg)
    ty = np.deg2rad(tilt_y_deg)
    g = float(cfg["gravity_m_s2"])
    gravity_x = -g * np.sin(ty)
    gravity_y = g * np.sin(tx) * np.cos(ty)
    gravity_z = g * np.cos(tx) * np.cos(ty)

    acc_noise = float(cfg["acc_noise_std_m_s2"])
    gyro_noise = float(cfg["gyro_noise_std_deg_s"])

    acc_x = gravity_x + acc_vib_x + rng.normal(0, acc_noise, n_samples)
    acc_y = gravity_y + acc_vib_y + rng.normal(0, acc_noise, n_samples)
    acc_z = gravity_z + acc_vib_z + rng.normal(0, acc_noise, n_samples)

    gyro_x = gyro_tilt_x + gyro_vib_x + rng.normal(0, gyro_noise, n_samples)
    gyro_y = gyro_tilt_y + gyro_vib_y + rng.normal(0, gyro_noise, n_samples)
    gyro_z = gyro_vib_z + rng.normal(0, gyro_noise, n_samples)

    # Đồng bộ cờ giai đoạn mưa / sau mưa từ cấu hình Module 1–2.
    phase = np.where(time_s <= rain_duration_s, "rain", "post_rain")
    phase[0] = "initial"

    return pd.DataFrame({
        "scenario_id": str(scenario["scenario_id"]),
        "sample_index": np.arange(n_samples, dtype=np.int64),
        "time_s": time_s.astype(np.float32),
        "time_min": time_min.astype(np.float32),
        "phase": phase,
        "synthetic_state": state,
        "tilt_x_deg": tilt_x_deg.astype(np.float32),
        "tilt_y_deg": tilt_y_deg.astype(np.float32),
        "acc_x_m_s2": acc_x.astype(np.float32),
        "acc_y_m_s2": acc_y.astype(np.float32),
        "acc_z_m_s2": acc_z.astype(np.float32),
        "gyro_x_deg_s": gyro_x.astype(np.float32),
        "gyro_y_deg_s": gyro_y.astype(np.float32),
        "gyro_z_deg_s": gyro_z.astype(np.float32),
    })
