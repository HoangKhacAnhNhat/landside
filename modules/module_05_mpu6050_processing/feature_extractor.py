"""Feature extraction MPU6050 đồng bộ ESP32: 10 Hz, EMA, cửa sổ 10 s."""
import numpy as np
import pandas as pd
from config import settings
from modules.module_05_mpu6050_processing.signal_filter import (
    estimate_gravity_ema, relative_tilt_3d,
)

ACC_COLUMNS = ["acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2"]
GYRO_COLUMNS = ["gyro_x_deg_s", "gyro_y_deg_s", "gyro_z_deg_s"]
FEATURE_COLUMNS = [
    "acc_magnitude_mean_g", "dynamic_rms_g", "dynamic_variance_m_s4",
    "gyro_rms_deg_s", "tilt_reference_mean_deg",
]


def _prepare_columns(raw_df):
    df = raw_df.copy()
    rename = {
        "ax_m_s2": "acc_x_m_s2", "ay_m_s2": "acc_y_m_s2", "az_m_s2": "acc_z_m_s2",
        "gx_deg_s": "gyro_x_deg_s", "gy_deg_s": "gyro_y_deg_s", "gz_deg_s": "gyro_z_deg_s",
        "gx_dps": "gyro_x_deg_s", "gy_dps": "gyro_y_deg_s", "gz_dps": "gyro_z_deg_s",
        "ax": "acc_x_m_s2", "ay": "acc_y_m_s2", "az": "acc_z_m_s2",
    }
    for old, new in rename.items():
        if old in df.columns and new not in df.columns:
            df.rename(columns={old: new}, inplace=True)
    if "time_s" not in df.columns:
        if "sample_ms" in df.columns:
            df["time_s"] = pd.to_numeric(df["sample_ms"], errors="coerce") / 1000.0
        elif "time_sec" in df.columns:
            df["time_s"] = df["time_sec"]
        else:
            raise ValueError("Thiếu time_s, sample_ms hoặc time_sec.")
    if "time_min" not in df.columns:
        df["time_min"] = pd.to_numeric(df["time_s"], errors="coerce") / 60.0
    if "phase" not in df.columns:
        df["phase"] = "experimental"
    if "synthetic_state" not in df.columns:
        df["synthetic_state"] = "unlabelled"
    return df


def _dominant_label(values):
    mode = pd.Series(values).mode()
    return str(mode.iloc[0]) if not mode.empty else str(values.iloc[0])


def process_mpu6050_dataframe(raw_df, scenario_id=None):
    """Tính đúng 5 feature LoRa trên các cửa sổ đủ 100 mẫu sau calibration.

    Nếu RAW đã có các cột gravity/dynamic/tilt do Module 4 hoặc ESP32 tạo,
    sử dụng trực tiếp để tránh lọc/tách trọng lực lần thứ hai. Nếu chưa có,
    tự chạy calibration + gyro bias + EMA + tilt 3D.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("Raw MPU6050 dataframe rỗng.")
    cfg = settings.MPU6050_PROCESSING
    df = _prepare_columns(raw_df)
    required = {"time_s", "time_min", *ACC_COLUMNS, *GYRO_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Thiếu cột trong raw MPU6050: {sorted(missing)}")
    df = df.sort_values("time_s").reset_index(drop=True)
    t = df["time_s"].to_numpy(float)
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("time_s phải có ít nhất 2 mẫu và tăng đơn điệu.")
    dt = np.diff(t)
    fs = 1.0 / float(np.median(dt))
    expected_fs = float(cfg["sample_rate_hz"])
    if abs(fs - expected_fs) > max(0.05, expected_fs * 0.02):
        raise ValueError(f"Sample rate đo được {fs:.3f} Hz, khác cấu hình {expected_fs:g} Hz.")

    acc = df[ACC_COLUMNS].to_numpy(float)
    gyro = df[GYRO_COLUMNS].to_numpy(float)
    g0 = float(cfg["gravity_m_s2"])
    calibration_n = int(cfg["calibration_samples"])
    alpha = float(cfg["gravity_ema_alpha"])

    has_processed = all(c in df.columns for c in [
        "dynamic_x_m_s2", "dynamic_y_m_s2", "dynamic_z_m_s2",
        "gravity_x_m_s2", "gravity_y_m_s2", "gravity_z_m_s2",
        "tilt_relative_deg",
    ])
    if has_processed:
        dynamic = df[["dynamic_x_m_s2", "dynamic_y_m_s2", "dynamic_z_m_s2"]].to_numpy(float)
        gravity = df[["gravity_x_m_s2", "gravity_y_m_s2", "gravity_z_m_s2"]].to_numpy(float)
        tilt = df["tilt_relative_deg"].to_numpy(float)
        if "is_calibration" in df.columns:
            calibration_mask = df["is_calibration"].astype(bool).to_numpy()
        else:
            calibration_mask = np.arange(len(df)) < calibration_n
        gyro_bias = gyro[:calibration_n].mean(axis=0)
        gyro_corrected = gyro - gyro_bias
    else:
        gravity, dynamic, calibration_mask = estimate_gravity_ema(
            acc, alpha=alpha, calibration_samples=calibration_n
        )
        gyro_bias = gyro[:calibration_n].mean(axis=0)
        gyro_corrected = gyro - gyro_bias
        tilt = relative_tilt_3d(gravity, gravity[calibration_n - 1], calibration_mask)

    acc_mag_g = np.linalg.norm(acc, axis=1) / g0
    dynamic_mag = np.linalg.norm(dynamic, axis=1)
    gyro_mag = np.linalg.norm(gyro_corrected, axis=1)

    valid = ~calibration_mask
    indices = np.flatnonzero(valid)
    window_samples = int(round(float(cfg["window_size_s"]) * fs))
    stride_samples = int(round(float(cfg["window_stride_s"]) * fs))
    if window_samples != 100 or stride_samples != 100:
        # Cho phép cấu hình thay đổi, nhưng mặc định phải khớp firmware.
        if window_samples < 2 or stride_samples < 1:
            raise ValueError("Window size/stride không hợp lệ.")
    rows = []
    window_id = 0
    for start in range(0, len(indices), stride_samples):
        selected = indices[start:start + window_samples]
        if len(selected) < window_samples:
            if not bool(cfg["include_partial_window"]):
                break
        if len(selected) < 2:
            break
        # Không gộp các mẫu cách nhau do khoảng calibration hoặc mất gói.
        if len(selected) > 1 and not np.all(np.diff(selected) == 1):
            continue
        dyn = dynamic_mag[selected]
        dyn_mean = float(np.mean(dyn))
        dyn_mean_sq = float(np.mean(dyn ** 2))
        gyro_window = gyro_mag[selected]
        rows.append({
            "scenario_id": str(scenario_id if scenario_id is not None else df.get("scenario_id", pd.Series(["unknown"])).iloc[0]),
            "window_index": int(window_id),
            "window_start_s": float(t[selected[0]]),
            "window_end_s": float(t[selected[-1]]),
            "time_s": float(np.mean(t[selected])),
            "time_min": float(np.mean(df["time_min"].to_numpy(float)[selected])),
            "sample_count": int(len(selected)),
            "phase": _dominant_label(df["phase"].iloc[selected]),
            "synthetic_state": _dominant_label(df["synthetic_state"].iloc[selected]),
            "acc_magnitude_mean_g": float(np.mean(acc_mag_g[selected])),
            "dynamic_rms_g": float(np.sqrt(dyn_mean_sq) / g0),
            "dynamic_variance_m_s4": float(max(0.0, dyn_mean_sq - dyn_mean ** 2)),
            "gyro_rms_deg_s": float(np.sqrt(np.mean(gyro_window ** 2))),
            "tilt_reference_mean_deg": float(np.mean(tilt[selected])),
        })
        window_id += 1
    result = pd.DataFrame(rows)
    if not result.empty and not np.isfinite(result[FEATURE_COLUMNS].to_numpy(float)).all():
        raise ValueError("Feature dataset có NaN/Inf.")
    return result
