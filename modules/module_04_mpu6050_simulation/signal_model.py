import numpy as np
import pandas as pd

from config import settings


STATE_NAMES = ("normal", "disturbance", "pre_sliding", "sliding")

# Must match ESP32_SENDER_RAW_FEATURE_FIXED.ino
GRAVITY_EMA_ALPHA = 0.08
CALIBRATION_SAMPLES = 50
WINDOW_SAMPLES = 100
ACC_LSB_PER_G = 16384.0
GYRO_LSB_PER_DPS = 131.0


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _state_for_elapsed_time(time_s, total_duration_s, fractions):
    ratio = 0.0 if total_duration_s <= 0 else time_s / total_duration_s
    if ratio < fractions["normal_end"]:
        return "normal"
    if ratio < fractions["disturbance_end"]:
        return "disturbance"
    if ratio < fractions["pre_sliding_end"]:
        return "pre_sliding"
    return "sliding"


def _ema_gravity_and_features(acc, gyro, alpha, calibration_samples, g):
    """
    Mô phỏng đúng thứ tự xử lý của ESP32:
    - 50 mẫu đầu dùng hiệu chuẩn: gravity ban đầu và gyro bias.
    - Sau hiệu chuẩn, cập nhật gravity EMA trên từng mẫu.
    - dynamic = acc - gravity_EMA.
    - tilt là góc 3D giữa gravity ban đầu và gravity EMA hiện tại.
    """
    n = len(acc)
    if n <= calibration_samples:
        raise ValueError(
            f"Cần nhiều hơn {calibration_samples} mẫu để hiệu chuẩn MPU6050."
        )

    gyro_bias = gyro[:calibration_samples].mean(axis=0)
    gravity_initial = acc[:calibration_samples].mean(axis=0)

    gravity = np.full((n, 3), np.nan, dtype=np.float64)
    dynamic = np.full((n, 3), np.nan, dtype=np.float64)
    gyro_corrected = gyro - gyro_bias

    # Tương ứng gravityX/Y/Z được khởi tạo bằng trung bình 50 mẫu trong ESP32.
    gravity_state = gravity_initial.copy()
    gravity[:calibration_samples] = gravity_initial

    for i in range(calibration_samples, n):
        gravity_state += alpha * (acc[i] - gravity_state)
        gravity[i] = gravity_state
        dynamic[i] = acc[i] - gravity_state

    # Không dùng atan2(X,Z) vì sẽ bỏ qua một trục và nhạy với quy ước trục.
    g0_norm = np.linalg.norm(gravity_initial)
    g_norm = np.linalg.norm(gravity, axis=1)
    denom = np.maximum(g0_norm * g_norm, 1e-12)
    cosine = np.sum(gravity * gravity_initial[None, :], axis=1) / denom
    tilt_relative = np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))
    tilt_relative[:calibration_samples] = 0.0

    return gyro_corrected, gravity, dynamic, tilt_relative, gyro_bias, gravity_initial


def extract_mpu6050_features(signal_df, window_samples=WINDOW_SAMPLES):
    """
    Tính đúng 5 feature truyền qua LoRa:
    mỗi cửa sổ đủ 100 mẫu (10 giây ở 10 Hz), bỏ 50 mẫu hiệu chuẩn đầu.
    Cửa sổ cuối chưa đủ 100 mẫu được bỏ giống sender.
    """
    required = [
        "acc_magnitude_g", "dynamic_magnitude_m_s2",
        "gyro_magnitude_deg_s", "tilt_relative_deg",
        "time_min", "synthetic_state", "sample_index"
    ]
    missing = [c for c in required if c not in signal_df.columns]
    if missing:
        raise ValueError(f"Thiếu cột để trích xuất feature: {missing}")

    data = signal_df.loc[~signal_df["is_calibration"], required].reset_index(drop=True)
    rows = []
    n_windows = len(data) // int(window_samples)

    for w in range(n_windows):
        seg = data.iloc[w * window_samples:(w + 1) * window_samples]
        dyn = seg["dynamic_magnitude_m_s2"].to_numpy(dtype=float)
        gyro = seg["gyro_magnitude_deg_s"].to_numpy(dtype=float)
        dyn_mean = float(np.mean(dyn))
        dyn_mean_sq = float(np.mean(dyn ** 2))
        rows.append({
            "window_id": w,
            "window_start_sample": int(seg["sample_index"].iloc[0]),
            "window_end_sample": int(seg["sample_index"].iloc[-1]),
            "time_min": float(seg["time_min"].mean()),
            "synthetic_state": seg["synthetic_state"].mode().iloc[0],
            "sample_count": int(len(seg)),
            "acc_magnitude_mean_g": float(seg["acc_magnitude_g"].mean()),
            "dynamic_rms_g": float(np.sqrt(dyn_mean_sq) / 9.80665),
            "dynamic_variance_m_s4": float(max(0.0, dyn_mean_sq - dyn_mean ** 2)),
            "gyro_rms_deg_s": float(np.sqrt(np.mean(gyro ** 2))),
            "tilt_reference_mean_deg": float(seg["tilt_relative_deg"].mean()),
        })
    return pd.DataFrame(rows)


def simulate_mpu6050_signal(scenario, moisture_df=None, pwp_df=None):
    """
    Tạo tín hiệu MPU6050 tổng hợp và xử lý theo đúng pipeline ESP32.

    Đồng bộ phần xử lý:
      - 10 Hz (theo config)
      - hiệu chuẩn 50 mẫu đầu (5 giây)
      - trừ gyro bias theo trung bình 50 mẫu
      - gravity EMA alpha=0.08 trên X/Y/Z
      - dynamic acceleration = acceleration - gravity EMA
      - tilt tương đối 3D giữa gravity ban đầu và gravity EMA
      - feature được trích xuất riêng theo 100 mẫu/cửa sổ.

    Các trạng thái synthetic_state là nhãn giả lập, không phải nhãn
    sạt lở đã được xác nhận bằng thực nghiệm.
    """
    cfg = settings.MPU6050_SIMULATION
    fs = int(cfg["sample_rate_hz"])
    if fs <= 0:
        raise ValueError("sample_rate_hz phải lớn hơn 0.")

    rain_duration_s = float(scenario["rainfall_duration_min"]) * 60.0
    post_duration_s = float(settings.SIMULATION["post_rain_duration_min"]) * 60.0
    total_duration_s = rain_duration_s + post_duration_s
    if total_duration_s <= 0:
        raise ValueError("Tổng thời gian mô phỏng phải lớn hơn 0.")

    n_samples = int(round(total_duration_s * fs)) + 1
    time_s = np.arange(n_samples, dtype=np.float64) / fs
    time_min = time_s / 60.0

    fractions = cfg["state_fractions"]
    if not (0 < fractions["normal_end"] < fractions["disturbance_end"]
            < fractions["pre_sliding_end"] < 1):
        raise ValueError("state_fractions phải tăng dần và nằm trong khoảng (0, 1).")

    ratio = time_s / total_duration_s
    state = np.full(n_samples, "sliding", dtype=object)
    state[ratio < fractions["pre_sliding_end"]] = "pre_sliding"
    state[ratio < fractions["disturbance_end"]] = "disturbance"
    state[ratio < fractions["normal_end"]] = "normal"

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

    tilt_progress = np.clip(
        (ratio - fractions["normal_end"]) / (1.0 - fractions["normal_end"]),
        0.0, 1.0
    )
    tilt_progress = _smoothstep(tilt_progress)
    tilt_x_deg = tilt_max * tilt_progress * np.sin(2 * np.pi * 0.035 * time_s)
    tilt_y_deg = 0.65 * tilt_max * tilt_progress * np.sin(
        2 * np.pi * 0.027 * time_s + 0.7
    )

    slide_progress = np.clip(
        (ratio - fractions["pre_sliding_end"]) /
        (1.0 - fractions["pre_sliding_end"]), 0.0, 1.0
    )
    tilt_x_deg += 0.45 * tilt_map["sliding"] * _smoothstep(slide_progress)
    tilt_y_deg += 0.20 * tilt_map["sliding"] * _smoothstep(slide_progress)

    dt = 1.0 / fs
    gyro_tilt_x = np.gradient(tilt_x_deg, dt)
    gyro_tilt_y = np.gradient(tilt_y_deg, dt)

    seed_offset = sum(ord(ch) for ch in str(scenario["scenario_id"]))
    rng = np.random.default_rng(int(cfg["random_seed"]) + seed_offset)

    base_freqs = cfg["base_vibration_hz"]
    disturbance_freqs = cfg["disturbance_vibration_hz"]
    sliding_freqs = cfg["sliding_vibration_hz"]

    def sinusoid(freq, phase):
        return np.sin(2.0 * np.pi * float(freq) * time_s + phase)

    phase_a = rng.uniform(0, 2 * np.pi, size=6)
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

    state_extra = np.select(
        [state == "normal", state == "disturbance",
         state == "pre_sliding", state == "sliding"],
        [0.0, 0.35, 0.70, 1.0],
        default=0.0
    )
    vibration = base_signal + state_extra * (
        0.55 * disturbance_signal + 0.45 * sliding_signal
    )

    acc_vib_x = acc_amp * vibration
    acc_vib_y = acc_amp * (
        0.80 * np.sin(2 * np.pi * 1.7 * time_s + phase_a[1]) + 0.20 * vibration
    )
    acc_vib_z = acc_amp * (
        0.65 * np.sin(2 * np.pi * 2.3 * time_s + phase_a[3]) + 0.35 * vibration
    )

    gyro_vib_x = gyro_amp * (
        0.70 * np.sin(2 * np.pi * 1.1 * time_s + phase_a[2]) + 0.30 * vibration
    )
    gyro_vib_y = gyro_amp * (
        0.75 * np.sin(2 * np.pi * 1.5 * time_s + phase_a[4]) + 0.25 * vibration
    )
    gyro_vib_z = gyro_amp * (
        0.60 * np.sin(2 * np.pi * 0.9 * time_s + phase_a[5]) + 0.40 * vibration
    )

    tx = np.deg2rad(tilt_x_deg)
    ty = np.deg2rad(tilt_y_deg)
    g = float(cfg["gravity_m_s2"])
    gravity_x_true = -g * np.sin(ty)
    gravity_y_true = g * np.sin(tx) * np.cos(ty)
    gravity_z_true = g * np.cos(tx) * np.cos(ty)

    acc_noise = float(cfg["acc_noise_std_m_s2"])
    gyro_noise = float(cfg["gyro_noise_std_deg_s"])

    acc = np.column_stack([
        gravity_x_true + acc_vib_x + rng.normal(0, acc_noise, n_samples),
        gravity_y_true + acc_vib_y + rng.normal(0, acc_noise, n_samples),
        gravity_z_true + acc_vib_z + rng.normal(0, acc_noise, n_samples),
    ])
    gyro = np.column_stack([
        gyro_tilt_x + gyro_vib_x + rng.normal(0, gyro_noise, n_samples),
        gyro_tilt_y + gyro_vib_y + rng.normal(0, gyro_noise, n_samples),
        gyro_vib_z + rng.normal(0, gyro_noise, n_samples),
    ])

    alpha = float(cfg.get("gravity_ema_alpha", GRAVITY_EMA_ALPHA))
    calibration_samples = int(cfg.get("calibration_samples", CALIBRATION_SAMPLES))
    if not (0 < alpha <= 1):
        raise ValueError("gravity_ema_alpha phải nằm trong (0, 1].")
    if calibration_samples < 1 or n_samples <= calibration_samples:
        raise ValueError(
            "Mô phỏng phải có nhiều hơn số mẫu hiệu chuẩn ban đầu."
        )

    gyro_corrected, gravity_est, dynamic, tilt_relative, gyro_bias, gravity_initial = (
        _ema_gravity_and_features(
            acc, gyro, alpha, calibration_samples, g
        )
    )

    acc_magnitude = np.linalg.norm(acc, axis=1)
    acc_magnitude_g = acc_magnitude / g
    dynamic_magnitude = np.linalg.norm(dynamic, axis=1)
    gyro_magnitude = np.linalg.norm(gyro_corrected, axis=1)

    phase = np.where(time_s <= rain_duration_s, "rain", "post_rain")
    phase[0] = "initial"

    # RAW counts mô phỏng theo cấu hình +/-2g và +/-250 deg/s của ESP32.
    acc_raw = np.clip(np.rint(acc / g * ACC_LSB_PER_G), -32768, 32767).astype(np.int16)
    gyro_raw = np.clip(
        np.rint(gyro * GYRO_LSB_PER_DPS), -32768, 32767
    ).astype(np.int16)

    out = pd.DataFrame({
        "scenario_id": str(scenario["scenario_id"]),
        "sample_index": np.arange(n_samples, dtype=np.int64),
        "time_s": time_s.astype(np.float32),
        "time_min": time_min.astype(np.float32),
        "phase": phase,
        "synthetic_state": state,
        "is_calibration": np.arange(n_samples) < calibration_samples,
        "tilt_x_deg": tilt_x_deg.astype(np.float32),
        "tilt_y_deg": tilt_y_deg.astype(np.float32),
        "ax_raw": acc_raw[:, 0], "ay_raw": acc_raw[:, 1], "az_raw": acc_raw[:, 2],
        "gx_raw": gyro_raw[:, 0], "gy_raw": gyro_raw[:, 1], "gz_raw": gyro_raw[:, 2],
        "acc_x_m_s2": acc[:, 0].astype(np.float32),
        "acc_y_m_s2": acc[:, 1].astype(np.float32),
        "acc_z_m_s2": acc[:, 2].astype(np.float32),
        "gyro_x_deg_s": gyro[:, 0].astype(np.float32),
        "gyro_y_deg_s": gyro[:, 1].astype(np.float32),
        "gyro_z_deg_s": gyro[:, 2].astype(np.float32),
        "gyro_bias_x_deg_s": np.full(n_samples, gyro_bias[0], dtype=np.float32),
        "gyro_bias_y_deg_s": np.full(n_samples, gyro_bias[1], dtype=np.float32),
        "gyro_bias_z_deg_s": np.full(n_samples, gyro_bias[2], dtype=np.float32),
        "gravity_x_m_s2": gravity_est[:, 0].astype(np.float32),
        "gravity_y_m_s2": gravity_est[:, 1].astype(np.float32),
        "gravity_z_m_s2": gravity_est[:, 2].astype(np.float32),
        "dynamic_x_m_s2": dynamic[:, 0].astype(np.float32),
        "dynamic_y_m_s2": dynamic[:, 1].astype(np.float32),
        "dynamic_z_m_s2": dynamic[:, 2].astype(np.float32),
        "acc_magnitude_g": acc_magnitude_g.astype(np.float32),
        "dynamic_magnitude_m_s2": dynamic_magnitude.astype(np.float32),
        "gyro_magnitude_deg_s": gyro_magnitude.astype(np.float32),
        "tilt_relative_deg": tilt_relative.astype(np.float32),
    })
    return out
