import numpy as np
import pandas as pd

from config import settings
from modules.module_05_mpu6050_processing.signal_filter import lowpass_filter


ACC_COLUMNS = ["acc_x_m_s2", "acc_y_m_s2", "acc_z_m_s2"]
GYRO_COLUMNS = ["gyro_x_deg_s", "gyro_y_deg_s", "gyro_z_deg_s"]


def _axis_features(values, prefix):
    x = np.asarray(values, dtype=np.float64)
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_std": float(np.std(x, ddof=0)),
        f"{prefix}_variance": float(np.var(x, ddof=0)),
        f"{prefix}_rms": float(np.sqrt(np.mean(np.square(x)))),
        f"{prefix}_peak_abs": float(np.max(np.abs(x))),
        f"{prefix}_peak_to_peak": float(np.ptp(x)),
    }


def _dominant_label(series):
    modes = series.mode()
    return str(modes.iloc[0]) if not modes.empty else str(series.iloc[0])


def process_mpu6050_dataframe(raw_df, scenario_id=None):
    """
    Lọc 6 trục, chia cửa sổ và trích xuất đặc trưng.

    Các đặc trưng được tính trên tín hiệu đã lọc. `time_min` là thời điểm
    giữa cửa sổ để Module 6 có thể ghép gần đúng với chuỗi moisture/PWP.
    """
    cfg = settings.MPU6050_PROCESSING
    required = {
        "time_s", "time_min", "phase", "synthetic_state",
        *ACC_COLUMNS, *GYRO_COLUMNS
    }
    missing = required - set(raw_df.columns)
    if missing:
        raise ValueError(f"Thiếu cột trong raw MPU6050: {sorted(missing)}")
    if raw_df.empty:
        raise ValueError("Raw MPU6050 dataframe rỗng.")

    raw_df = raw_df.sort_values("time_s").reset_index(drop=True)
    time_values = raw_df["time_s"].to_numpy(dtype=float)
    if len(time_values) < 2:
        raise ValueError("Cần ít nhất 2 mẫu để xác định sample rate.")

    dt_values = np.diff(time_values)
    median_dt = float(np.median(dt_values))
    if median_dt <= 0:
        raise ValueError("time_s phải tăng đơn điệu.")
    sample_rate_hz = 1.0 / median_dt

    filtered = {}
    for col in ACC_COLUMNS + GYRO_COLUMNS:
        filtered[col] = lowpass_filter(
            raw_df[col].to_numpy(),
            sample_rate_hz=sample_rate_hz,
            cutoff_hz=float(cfg["lowpass_cutoff_hz"]),
            order=int(cfg["filter_order"]),
        )

    filtered_df = pd.DataFrame(filtered)
    window_size_s = float(cfg["window_size_s"])
    stride_s = float(cfg["window_stride_s"])
    window_samples = int(round(window_size_s * sample_rate_hz))
    stride_samples = int(round(stride_s * sample_rate_hz))

    if window_samples < 2 or stride_samples < 1:
        raise ValueError("Window size/stride không hợp lệ.")

    include_partial = bool(cfg["include_partial_window"])
    rows = []
    start = 0
    window_index = 0
    n = len(raw_df)

    while start < n:
        end = start + window_samples
        if end > n and not include_partial:
            break
        end = min(end, n)
        if end - start < 2:
            break

        seg = filtered_df.iloc[start:end]
        raw_seg = raw_df.iloc[start:end]
        row = {
            "scenario_id": str(
                scenario_id if scenario_id is not None
                else raw_df.loc[0, "scenario_id"]
            ),
            "window_index": int(window_index),
            "window_start_s": float(raw_seg["time_s"].iloc[0]),
            "window_end_s": float(raw_seg["time_s"].iloc[-1]),
            "time_s": float((raw_seg["time_s"].iloc[0] + raw_seg["time_s"].iloc[-1]) / 2),
            "time_min": float((raw_seg["time_min"].iloc[0] + raw_seg["time_min"].iloc[-1]) / 2),
            "sample_count": int(end - start),
            "phase": _dominant_label(raw_seg["phase"]),
            "synthetic_state": _dominant_label(raw_seg["synthetic_state"]),
        }

        for col in ACC_COLUMNS + GYRO_COLUMNS:
            row.update(_axis_features(seg[col].to_numpy(), col.replace("_m_s2", "").replace("_deg_s", "")))

        acc = seg[ACC_COLUMNS].to_numpy(dtype=float)
        gyro = seg[GYRO_COLUMNS].to_numpy(dtype=float)
        acc_mag = np.linalg.norm(acc, axis=1)
        gyro_mag = np.linalg.norm(gyro, axis=1)

        # Tách thành phần biến thiên động bằng cách trừ trung bình từng trục
        # trong cửa sổ; tránh nhầm RMS tổng có chứa trọng lực với rung động.
        acc_dynamic = acc - np.mean(acc, axis=0, keepdims=True)
        acc_dynamic_mag = np.linalg.norm(acc_dynamic, axis=1)

        row.update({
            "acc_magnitude_mean": float(np.mean(acc_mag)),
            "acc_magnitude_std": float(np.std(acc_mag)),
            "acc_magnitude_rms": float(np.sqrt(np.mean(acc_mag**2))),
            "acc_magnitude_peak": float(np.max(acc_mag)),
            "acc_dynamic_magnitude_rms": float(np.sqrt(np.mean(acc_dynamic_mag**2))),
            "acc_dynamic_magnitude_peak": float(np.max(acc_dynamic_mag)),
            "gyro_magnitude_mean": float(np.mean(gyro_mag)),
            "gyro_magnitude_std": float(np.std(gyro_mag)),
            "gyro_magnitude_rms": float(np.sqrt(np.mean(gyro_mag**2))),
            "gyro_magnitude_peak": float(np.max(gyro_mag)),
        })
        rows.append(row)

        window_index += 1
        start += stride_samples

    return pd.DataFrame(rows)
