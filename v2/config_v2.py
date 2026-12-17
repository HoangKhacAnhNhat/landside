"""Cấu hình bộ sinh v2 (nhãn theo vật lý). Giá trị lấy đúng theo v2/PLAN.md mục 2–4."""

SCENARIO_SEED = 20261214
MODEL_SEEDS = [17, 29, 41, 53, 67]
N_TRAIN, N_VAL, N_TEST, N_OOD = 200, 80, 120, 60

MPU_FS_HZ = 50
POST_RAIN_MIN = 60
HORIZON_MIN = 10       # T2: dự báo FS < 1 trong (t, t+10]
MIN_LEAD_MIN = 3       # D3
FA_MAX = 0.20          # ràng buộc FA khi chọn ngưỡng trên val
FA_FLAG = 0.30         # FA_EXCEEDED
N_BOOT = 2000

RANGES = {
    "rain_total_mm": (10.0, 120.0),
    "rain_duration_min": (10, 60),
    "pre_rain_min": (5, 20),
    "theta0": (10.0, 22.0),
    "theta_s": (35.0, 45.0),
    "k_theta": (0.15, 0.35),
    "tau_drain": (120.0, 240.0),
    "tau_theta": (5.0, 12.0),
    "kg": (0.12, 0.25),
    "kr": (0.004, 0.012),
    "theta_crit": (16.0, 22.0),
    "beta_deg": (20.0, 30.0),
    "phi_deg": (30.0, 36.0),
    "c_kpa": (0.0, 0.8),
    "gamma": (17.0, 19.0),
    "fs_creep": (1.05, 1.20),
    "v_fail": (20.0, 100.0),
    "fail_minutes": (3, 8),
    "coupling": (0.2, 1.0),
    "lag_min": (0, 3),
    "tilt_gain_deg_per_mm": (0.02, 0.08),
    "vib_gain": (0.03, 0.08),
    "burst_rate_per_min": (0.0, 0.3),
    "burst_amp": (0.05, 0.5),
    "burst_len_s": (2.0, 20.0),
    "theta_offset": (-2.0, 2.0),
}
OOD_RANGES = {"beta_deg": (30.0, 34.0), "rain_total_mm": (120.0, 160.0)}

U_MAX = 8.0
THETA_REF = 45.0
Z_M = 0.45
CREEP_A_MEDIAN = 0.3
CREEP_A_SIGMA = 0.8
RAIN_NOISE = 0.05
THETA_NOISE = 0.5
ACC_NOISE = 0.025
GYRO_NOISE = 0.12
ACC_BG = 0.02
GYRO_PER_ACC = 4.0      # deg/s per m/s^2 cho thành phần rung quay
TILT_DRIFT = 0.002      # deg / sqrt(phút)
FS_STABLE_MIN = 1.25    # D1: loại bộ tham số có FS(u=0) < 1.25

STATE_BOUNDS = (1.30, 1.15, 1.00)
STATES = ["Normal", "Disturbance", "Pre-sliding", "Sliding"]
CLOCK_FRACTIONS = (0.20, 0.50, 0.85)

FILTER_ORDER = 4
FILTER_CUTOFF_HZ = 10.0
