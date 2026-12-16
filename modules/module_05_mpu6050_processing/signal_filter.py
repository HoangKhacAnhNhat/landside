"""Bộ xử lý tín hiệu nhân quả tương thích pipeline ESP32 MPU6050."""
import numpy as np


def estimate_gravity_ema(acceleration, alpha=0.08, calibration_samples=50):
    """Ước lượng gravity bằng calibration trung bình đầu chuỗi + EMA causal.

    Trả về (gravity, dynamic, calibration_mask). Các mẫu calibration không
    được dùng để tạo feature, tương tự ESP32 sender.
    """
    acc = np.asarray(acceleration, dtype=np.float64)
    if acc.ndim != 2 or acc.shape[1] != 3:
        raise ValueError("acceleration phải có shape (n_samples, 3).")
    if not 0 < float(alpha) <= 1:
        raise ValueError("alpha phải nằm trong (0, 1].")
    n = len(acc)
    c = int(calibration_samples)
    if c < 1 or n <= c:
        raise ValueError(f"Cần nhiều hơn {c} mẫu để hiệu chuẩn.")
    if not np.isfinite(acc).all():
        raise ValueError("Gia tốc chứa NaN/Inf.")

    g0 = acc[:c].mean(axis=0)
    gravity = np.empty_like(acc)
    dynamic = np.zeros_like(acc)
    gravity[:c] = g0
    state = g0.copy()
    for i in range(c, n):
        state += float(alpha) * (acc[i] - state)
        gravity[i] = state
        dynamic[i] = acc[i] - state
    mask = np.zeros(n, dtype=bool)
    mask[:c] = True
    return gravity, dynamic, mask


def relative_tilt_3d(gravity, initial_gravity, calibration_mask=None):
    """Góc 3D giữa vector gravity ban đầu và vector gravity hiện tại (độ)."""
    g = np.asarray(gravity, dtype=np.float64)
    g0 = np.asarray(initial_gravity, dtype=np.float64)
    denom = np.maximum(np.linalg.norm(g, axis=1) * np.linalg.norm(g0), 1e-12)
    cosine = np.sum(g * g0[None, :], axis=1) / denom
    angle = np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))
    if calibration_mask is not None:
        angle[np.asarray(calibration_mask, dtype=bool)] = 0.0
    return angle
