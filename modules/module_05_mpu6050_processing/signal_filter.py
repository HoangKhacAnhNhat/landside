import numpy as np
from scipy.signal import butter, sosfiltfilt


def lowpass_filter(values, sample_rate_hz, cutoff_hz=10.0, order=4):
    """
    Lọc thông thấp Butterworth zero-phase bằng sosfiltfilt.
    Áp dụng trên toàn chuỗi từng scenario trước khi chia cửa sổ.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("lowpass_filter chỉ nhận mảng 1 chiều.")
    if len(x) < max(16, 3 * (2 * order + 1)):
        raise ValueError("Chuỗi quá ngắn để lọc; cần tối thiểu 16 mẫu.")
    nyquist = sample_rate_hz / 2.0
    if not 0 < cutoff_hz < nyquist:
        raise ValueError(
            f"cutoff_hz phải nằm trong khoảng (0, Nyquist={nyquist:g} Hz)."
        )
    sos = butter(
        order, cutoff_hz, btype="lowpass",
        fs=sample_rate_hz, output="sos"
    )
    return sosfiltfilt(sos, x)
