"""Đặc trưng nhân quả theo phút (v2/PLAN.md mục 3).

Đặc trưng cửa sổ 1 s giống M5 của Anh Nhật (mean, std, variance, rms,
peak_abs, peak_to_peak mỗi trục + độ lớn), nhưng lọc bằng sosfilt (nhân quả).
Hàng phút t chỉ dùng mẫu trong [0, t+1) phút.
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

from v2 import config_v2 as C

AXES = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
STATS = ["mean", "std", "variance", "rms", "peak_abs", "peak_to_peak"]
MAG_MAX = ["acc_dynamic_magnitude_rms", "acc_dynamic_magnitude_peak",
           "gyro_magnitude_rms", "gyro_magnitude_peak"]


def causal_filter(raw):
    sos = butter(C.FILTER_ORDER, C.FILTER_CUTOFF_HZ, btype="lowpass", fs=C.MPU_FS_HZ, output="sos")
    return sosfilt(sos, raw, axis=1)


def second_features(x):
    """x: (6, n) đã lọc -> dict mảng (n_seconds,) theo từng đặc trưng 1 s."""
    fs = C.MPU_FS_HZ
    n_sec = x.shape[1] // fs
    w = x[:, : n_sec * fs].reshape(6, n_sec, fs)
    out = {}
    for k, ax in enumerate(AXES):
        a = w[k]
        out[f"{ax}_mean"] = a.mean(1)
        out[f"{ax}_std"] = a.std(1)
        out[f"{ax}_variance"] = a.var(1)
        out[f"{ax}_rms"] = np.sqrt((a ** 2).mean(1))
        out[f"{ax}_peak_abs"] = np.abs(a).max(1)
        out[f"{ax}_peak_to_peak"] = np.ptp(a, axis=1)
    acc = np.sqrt((w[0:3] ** 2).sum(0))
    gyr = np.sqrt((w[3:6] ** 2).sum(0))
    dyn = np.sqrt(((w[0:3] - w[0:3].mean(2, keepdims=True)) ** 2).sum(0))
    out["acc_magnitude_mean"] = acc.mean(1)
    out["acc_magnitude_std"] = acc.std(1)
    out["acc_magnitude_rms"] = np.sqrt((acc ** 2).mean(1))
    out["acc_magnitude_peak"] = acc.max(1)
    out["acc_dynamic_magnitude_rms"] = np.sqrt((dyn ** 2).mean(1))
    out["acc_dynamic_magnitude_peak"] = dyn.max(1)
    out["gyro_magnitude_mean"] = gyr.mean(1)
    out["gyro_magnitude_std"] = gyr.std(1)
    out["gyro_magnitude_rms"] = np.sqrt((gyr ** 2).mean(1))
    out["gyro_magnitude_peak"] = gyr.max(1)
    return out


def minute_features(raw, rain_obs, theta_obs):
    """Bảng đặc trưng quan sát được, một hàng mỗi phút."""
    n_min = len(rain_obs)
    sec = second_features(causal_filter(raw))
    df = {}
    for name, arr in sec.items():
        m = arr[: n_min * 60].reshape(n_min, 60)
        df[f"mpu_{name}"] = m.mean(1)
        if name in MAG_MAX:
            df[f"mpu_{name}_max"] = m.max(1)
    df = pd.DataFrame(df)
    g = 9.80665
    ax, ay, az = df["mpu_acc_x_mean"], df["mpu_acc_y_mean"], df["mpu_acc_z_mean"]
    tilt_x = np.degrees(np.arctan2(ay, az))
    tilt_y = np.degrees(-np.arcsin(np.clip(ax / g, -1, 1)))
    df["tilt_x_est"] = tilt_x
    df["tilt_y_est"] = tilt_y
    base_x = tilt_x.expanding().mean().where(np.arange(n_min) < 5).ffill()
    base_y = tilt_y.expanding().mean().where(np.arange(n_min) < 5).ffill()
    df["tilt_change_from_start"] = np.hypot(tilt_x - base_x, tilt_y - base_y)
    df["tilt_rate_5min"] = np.hypot(tilt_x - tilt_x.shift(5), tilt_y - tilt_y.shift(5)).fillna(0.0)
    r = pd.Series(rain_obs)
    df["rain_1min"] = r
    df["rain_10min"] = r.rolling(10, min_periods=1).sum()
    df["rain_30min"] = r.rolling(30, min_periods=1).sum()
    df["rain_60min"] = r.rolling(60, min_periods=1).sum()
    df["rain_cum"] = r.cumsum()
    th = pd.Series(theta_obs)
    df["theta_obs"] = th
    df["theta_change_10min"] = (th - th.shift(10)).fillna(0.0)
    started = (r > 0).cummax()
    first = np.argmax(started.to_numpy()) if started.any() else n_min
    t = np.arange(n_min)
    df["time_since_rain_start"] = np.where(started, t - first, 0).astype(float)
    df["rain_started"] = started.astype(float)
    return df


TIME_COLS = ["time_since_rain_start", "rain_started"]


def feature_columns(df):
    return [c for c in df.columns if c.startswith(("mpu_", "tilt_", "rain_", "theta_obs", "theta_change", "time_since"))]
