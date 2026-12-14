"""Bộ sinh v2: mưa -> θ -> PWP -> FS -> chuyển vị -> MPU6050 (v2/PLAN.md mục 2).

θ (M2) và PWP (M3) giữ cấu trúc mô hình của Anh Nhật (repo landside, 9be6b87);
v2 thêm trần bão hòa, tham số ngẫu nhiên theo kịch bản, FS mái dốc vô hạn,
chuyển vị ẩn và tín hiệu MPU6050 sinh từ chuyển vị (không từ nhãn).
"""
import numpy as np
import pandas as pd

from v2 import config_v2 as C

SHAPES = ("uniform", "front", "back", "two_burst")


def _u(rng, key, ranges=None):
    lo, hi = (ranges or C.RANGES)[key]
    return float(rng.uniform(lo, hi))


def _fs(u, p):
    b, phi = np.deg2rad(p["beta_deg"]), np.deg2rad(p["phi_deg"])
    gz = p["gamma"] * C.Z_M
    normal_eff = np.maximum(gz * np.cos(b) ** 2 - u, 0.0)
    return (p["c_kpa"] + normal_eff * np.tan(phi)) / (gz * np.sin(b) * np.cos(b))


def draw_params(rng, scenario_id, ood=False):
    """Rút tham số một kịch bản. D1: rút lại nếu FS(u=0) < FS_STABLE_MIN."""
    while True:
        p = {"scenario_id": scenario_id, "ood": bool(ood)}
        for key in C.RANGES:
            p[key] = _u(rng, key)
        for key in ("rain_duration_min", "pre_rain_min", "fail_minutes", "lag_min"):
            lo, hi = C.RANGES[key]
            p[key] = int(rng.integers(lo, hi + 1))
        p["shape"] = SHAPES[int(rng.integers(0, len(SHAPES)))]
        p["creep_a"] = float(C.CREEP_A_MEDIAN * np.exp(rng.normal(0.0, C.CREEP_A_SIGMA)))
        p["mpu_seed"] = int(rng.integers(0, 2**31 - 1))
        p["obs_seed"] = int(rng.integers(0, 2**31 - 1))
        if ood:
            key = "beta_deg" if rng.random() < 0.5 else "rain_total_mm"
            p[key] = _u(rng, key, C.OOD_RANGES)
            p["ood_axis"] = key
        else:
            p["ood_axis"] = ""
        p["fs_dry"] = float(_fs(0.0, p))
        if p["fs_dry"] >= C.FS_STABLE_MIN:
            return p


def rain_series(p):
    d = p["rain_duration_min"]
    i = np.arange(d, dtype=float)
    if p["shape"] == "uniform":
        w = np.ones(d)
    elif p["shape"] == "front":
        w = d - i
    elif p["shape"] == "back":
        w = i + 1.0
    else:
        w = np.zeros(d)
        w[: max(1, int(round(0.4 * d)))] = 1.0
        w[d - max(1, int(round(0.3 * d))):] = 1.0
    rain = np.zeros(p["pre_rain_min"] + d + C.POST_RAIN_MIN)
    rain[p["pre_rain_min"]: p["pre_rain_min"] + d] = p["rain_total_mm"] * w / w.sum()
    return rain  # mm trong từng phút


def hydro(p):
    """Chuỗi ẩn theo phút: mưa, θ, PWP, FS, vận tốc, chuyển vị, nhãn."""
    rain = rain_series(p)
    n = len(rain)
    t0, t1 = p["pre_rain_min"], p["pre_rain_min"] + p["rain_duration_min"]
    cum = np.cumsum(rain)
    theta = np.empty(n)
    for t in range(n):
        if t < t1:
            theta[t] = min(p["theta_s"], p["theta0"] + p["k_theta"] * cum[t])
        else:
            peak = min(p["theta_s"], p["theta0"] + p["k_theta"] * cum[t1 - 1])
            theta[t] = p["theta0"] + (peak - p["theta0"]) * np.exp(-(t - t1 + 1) / p["tau_drain"])
    # M3 (Anh Nhật): θ trễ -> mức kích hoạt -> du/dt = kg*S*(1-u/umax) - kr*u
    th_d, u = theta[0], 0.0
    pwp = np.empty(n)
    alpha = 1.0 - np.exp(-1.0 / p["tau_theta"])
    for t in range(n):
        if t > 0:
            th_d += alpha * (theta[t] - th_d)
            s = np.clip((th_d - p["theta_crit"]) / (C.THETA_REF - p["theta_crit"]), 0.0, 1.0)
            u = float(np.clip(u + p["kg"] * s * (1.0 - u / C.U_MAX) - p["kr"] * u, 0.0, C.U_MAX))
        pwp[t] = u
    fs = _fs(pwp, p)
    below = np.flatnonzero(fs < 1.0)
    t_fail = int(below[0]) if below.size else -1
    v = np.zeros(n)
    fsc = p["fs_creep"]
    end_creep = t_fail if t_fail >= 0 else n
    creep = (fs[:end_creep] < fsc)
    v[:end_creep][creep] = p["creep_a"] * ((fsc - fs[:end_creep][creep]) / (fsc - 1.0)) ** 2
    if t_fail >= 0:
        k = p["fail_minutes"]
        v[t_fail: t_fail + k] = p["v_fail"]
        tail = np.arange(n - (t_fail + k))
        v[t_fail + k:] = p["v_fail"] * np.exp(-(tail + 1) / 3.0)
    disp = np.cumsum(v)
    state = np.zeros(n, dtype=int)
    hi, mid, lo = C.STATE_BOUNDS
    state[fs < hi] = 1
    state[fs < mid] = 2
    if t_fail >= 0:
        state[t_fail:] = 3
    ratio = np.arange(n) / n
    a, b, c = C.CLOCK_FRACTIONS
    clock = np.select([ratio < a, ratio < b, ratio < c], [0, 1, 2], 3)
    return pd.DataFrame({
        "scenario_id": p["scenario_id"], "minute": np.arange(n),
        "rain_mm": rain, "theta_true": theta, "pwp_true": pwp, "fs_true": fs,
        "v_true": v, "disp_true": disp, "state_phys": state, "state_clock": clock,
        "t_fail": t_fail,
    })


def mpu_raw(p, h):
    """MPU6050 50 Hz từ chuyển vị ẩn (có độ trễ, hệ số ghép, xung nhiễu ngoài)."""
    rng = np.random.default_rng(p["mpu_seed"])
    fs_hz = C.MPU_FS_HZ
    n_min = len(h)
    spm = 60 * fs_hz
    n = n_min * spm
    t = np.arange(n) / fs_hz
    lag = p["lag_min"]
    v_lag = np.concatenate([np.zeros(lag), h["v_true"].to_numpy()])[:n_min]
    d_lag = np.concatenate([np.zeros(lag), h["disp_true"].to_numpy()])[:n_min]
    c = p["coupling"]
    drift = np.cumsum(rng.normal(0.0, C.TILT_DRIFT, n_min))
    tilt_min = np.minimum(p["tilt_gain_deg_per_mm"] * c * d_lag, 20.0) + drift
    tilt_x = np.interp(t / 60.0, np.arange(n_min) + 0.5, tilt_min)
    tilt_y = 0.4 * tilt_x
    amp_min = C.ACC_BG + p["vib_gain"] * c * np.sqrt(v_lag)
    amp = np.repeat(amp_min, spm)
    # xung nhiễu không liên quan sạt lở (người, bơm)
    n_burst = rng.poisson(p["burst_rate_per_min"] * n_min)
    for _ in range(n_burst):
        start = int(rng.integers(0, n))
        length = int(rng.uniform(*C.RANGES["burst_len_s"]) * fs_hz)
        amp[start: start + length] += rng.uniform(*C.RANGES["burst_amp"])
    freqs = rng.uniform(2.0, 8.0, size=6)
    phases = rng.uniform(0, 2 * np.pi, size=6)
    vib = [np.sin(2 * np.pi * freqs[k] * t + phases[k]) for k in range(6)]
    g = 9.80665
    tx, ty = np.deg2rad(tilt_x), np.deg2rad(tilt_y)
    acc_x = -g * np.sin(ty) + amp * vib[0] + rng.normal(0, C.ACC_NOISE, n)
    acc_y = g * np.sin(tx) * np.cos(ty) + amp * vib[1] + rng.normal(0, C.ACC_NOISE, n)
    acc_z = g * np.cos(tx) * np.cos(ty) + amp * vib[2] + rng.normal(0, C.ACC_NOISE, n)
    gamp = C.GYRO_PER_ACC * amp
    dtx = np.gradient(tilt_x, 1.0 / fs_hz)
    dty = np.gradient(tilt_y, 1.0 / fs_hz)
    gyro_x = dtx + gamp * vib[3] + rng.normal(0, C.GYRO_NOISE, n)
    gyro_y = dty + gamp * vib[4] + rng.normal(0, C.GYRO_NOISE, n)
    gyro_z = gamp * vib[5] + rng.normal(0, C.GYRO_NOISE, n)
    return np.vstack([acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z])


def observe(p, h):
    """Cảm biến quan sát mưa và θ (có nhiễu, lệch hiệu chuẩn)."""
    rng = np.random.default_rng(p["obs_seed"])
    rain = h["rain_mm"].to_numpy()
    rain_obs = np.maximum(rain * (1.0 + rng.normal(0, C.RAIN_NOISE, len(rain))), 0.0)
    theta_obs = h["theta_true"].to_numpy() + p["theta_offset"] + rng.normal(0, C.THETA_NOISE, len(rain))
    return rain_obs, theta_obs
