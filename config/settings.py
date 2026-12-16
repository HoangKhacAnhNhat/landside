"""Cấu hình dùng chung cho toàn bộ pipeline Module 1 + Module 2."""

PROJECT_NAME = "landslide_simulation"

GEOMETRY = {
    "flume_length_m": 0.7,
    "flume_width_m": 0.5,
    "flume_height_m": 0.4,
    "soil_depth_m": 0.20,
    "slope_angle_deg": 30.0,
}

SOIL = {
    "soil_type": "coarse_sand",
}

INITIAL = {
    # Giá trị giả định ban đầu; sẽ hiệu chỉnh bằng số đo thực nghiệm.
    "moisture_initial_percent": 20.0,
}

RAINFALL = {
    # Một cường độ mưa cố định; chỉ thay đổi thời gian mưa.
    "intensity_mm_h": 40.0,
    "durations_min": [10, 20, 30],
}

SIMULATION = {
    "time_step_min": 1,
    "post_rain_duration_min": 60,
}

# Mô hình độ ẩm kinh nghiệm ban đầu (không phải bộ giải Richards).
MOISTURE_MODEL = {
    # Mức tăng độ ẩm theo mỗi mm mưa hữu hiệu, đơn vị điểm % / mm.
    "gain_percent_per_mm": 0.25,
    # Hằng số thời gian hồi quy sau mưa, phút.
    "drainage_time_constant_min": 180.0,
    "minimum_moisture_percent": 0.0,
    "maximum_moisture_percent": 100.0,
}


# Module 3: mô hình áp lực nước lỗ rỗng dương dạng hiện tượng.
# Các giá trị này là giả định mô phỏng, không phải thông số đo của cát.
PORE_PRESSURE_MODEL = {
    "critical_moisture_percent": 18.0,
    "upper_moisture_reference_percent": 45.0,
    "moisture_response_time_min": 8.0,
    "generation_rate_kpa_per_min": 0.18,
    "relaxation_rate_per_min": 0.008,
    "maximum_pressure_kpa": 8.0,
}


# Module 4: mô phỏng tín hiệu MPU6050 tổng hợp.
# Tín hiệu dùng để kiểm thử pipeline; cần thay bằng dữ liệu cảm biến thật
# khi lắp đặt mô hình thực nghiệm.
MPU6050_SIMULATION = {
    "sample_rate_hz": 10,
    "random_seed": 20261209,
    "gravity_m_s2": 9.80665,
    "gravity_ema_alpha": 0.08,
    "calibration_samples": 50,
    "window_samples": 100,
    # Độ nhiễu trắng giả định của cảm biến.
    "acc_noise_std_m_s2": 0.025,
    "gyro_noise_std_deg_s": 0.12,
    # Tần số dao động cơ sở (Hz) và tần số rung bổ sung.
    "base_vibration_hz": [0.8, 2.0],
    "disturbance_vibration_hz": [1.5, 3.5],
    "sliding_vibration_hz": [1.0, 3.0],
    # Ranh giới các chế độ tín hiệu theo tỷ lệ tổng thời gian kịch bản.
    # Đây là lịch trạng thái tổng hợp, không phải ngưỡng sạt lở thực nghiệm.
    "state_fractions": {
        "normal_end": 0.20,
        "disturbance_end": 0.50,
        "pre_sliding_end": 0.85,
    },
    # Biên độ rung gia tốc (m/s²) theo trạng thái.
    "acc_vibration_amplitude_m_s2": {
        "normal": 0.025,
        "disturbance": 0.10,
        "pre_sliding": 0.22,
        "sliding": 0.55,
    },
    # Biên độ rung vận tốc góc (deg/s) theo trạng thái.
    "gyro_vibration_amplitude_deg_s": {
        "normal": 0.08,
        "disturbance": 0.35,
        "pre_sliding": 0.80,
        "sliding": 2.00,
    },
    # Góc nghiêng tổng hợp tối đa (độ) theo hai trục.
    "max_tilt_deg": {
        "normal": 0.05,
        "disturbance": 0.25,
        "pre_sliding": 1.2,
        "sliding": 3.0,
    },
}


# Module 5: xử lý tín hiệu và trích xuất đặc trưng MPU6050.
MPU6050_PROCESSING = {
    # Đồng bộ với ESP32 sender: 10 Hz, calibration 5 s, EMA alpha 0.08.
    "sample_rate_hz": 10,
    "calibration_samples": 50,
    "gravity_ema_alpha": 0.08,
    "gravity_m_s2": 9.80665,
    "gravity_ema_alpha": 0.08,
    "calibration_samples": 50,
    "window_samples": 100,
    "window_size_s": 10.0,
    "window_stride_s": 10.0,
    "include_partial_window": False,
    "feature_mode": "esp32_compatible_5_features",
}


# Module 6: chia tập theo scenario để tránh rò rỉ các cửa sổ thời gian gần nhau.
# Với 3 kịch bản hiện tại: train / validation / test mỗi tập một scenario.
DATASET_SPLIT = {
    "scenario_to_split": {
        "R40_T10": "train",
        "R40_T20": "validation",
        "R40_T30": "test",
    },
    "merge_tolerance_min": 0.5,
}
