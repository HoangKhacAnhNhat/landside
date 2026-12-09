# Landslide Simulation – Module 1 + Module 2

## 1. Mục tiêu
- Module 1: quản lý thông số đầu vào và tạo các kịch bản mưa.
- Module 2: mô phỏng chuỗi độ ẩm đất theo thời gian cho từng kịch bản.
- Dùng chung một cấu hình; không tạo lại các file cấu hình/trợ giúp ở từng module.

## 2. Cấu trúc
```text
landslide_module1_2/
├── config/settings.py
├── core/
│   ├── paths.py
│   └── validation.py
├── modules/
│   ├── module_01_input/
│   │   ├── module.py
│   │   └── scenario_generator.py
│   └── module_02_moisture/
│       ├── module.py
│       └── moisture_model.py
├── outputs/
├── main.py
└── requirements.txt
```

## 3. Cài đặt và chạy
```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
pip install -r requirements.txt

python main.py
```

Chạy riêng Module 1:
```bash
python main.py --module 1
```

Chạy Module 2 (chương trình tự tạo lại kịch bản Module 1 trước để đồng bộ):
```bash
python main.py --module 2
```

## 4. Cấu hình
Chỉnh duy nhất tại `config/settings.py`:
- Kích thước máng và góc mái dốc.
- Loại đất.
- Độ ẩm ban đầu.
- Cường độ mưa cố định và danh sách thời gian mưa.
- Bước thời gian và thời gian theo dõi sau mưa.
- Hai hệ số kinh nghiệm của mô hình độ ẩm.

Hiện tại dùng các giá trị giả định ban đầu:
- Máng: dài 2.0 m, rộng 0.6 m, cao 0.7 m.
- Chiều sâu đất: 0.45 m; góc mái dốc: 20°.
- Cát thô; độ ẩm ban đầu: 15%.
- Mưa: 90 mm/h; thời gian: 10, 20, 30 phút.
- Bước thời gian: 1 phút; theo dõi sau mưa: 60 phút.

## 5. Mô hình Module 2 và giới hạn
Trong thời gian mưa:
`theta(t) = theta0 + k_theta * P(t)`

Trong thời gian sau mưa:
`theta(t) = theta0 + (theta_peak - theta0) * exp(-(t - t_rain)/tau)`

Trong đó:
- `theta`: độ ẩm theo thang phần trăm của mô hình.
- `P(t)`: lượng mưa tích lũy (mm).
- `k_theta`: mức tăng độ ẩm giả định (điểm phần trăm/mm).
- `tau`: hằng số thời gian hồi quy giả định (phút).

**Lưu ý khoa học:** đây là mô hình kinh nghiệm đơn giản để tạo baseline dữ liệu và kiểm tra pipeline. Nó chưa giải phương trình Richards, chưa mô tả phân bố độ ẩm theo chiều sâu/không gian và chưa được hiệu chuẩn bằng cảm biến. Không nên gọi giá trị đầu ra là VWC thực nếu cảm biến chưa được hiệu chuẩn theo VWC. Hai hệ số `k_theta` và `tau` cần được hiệu chỉnh từ dữ liệu thực nghiệm.

## 6. Kết quả đầu ra
- `outputs/module_01/scenarios.csv`
- `outputs/module_01/configuration.json`
- `outputs/module_02/<scenario_id>.csv`
- `outputs/module_02/all_scenarios_moisture.csv`
- `outputs/module_02/moisture_summary.csv`

Các file CSV đều dùng UTF-8-SIG để thuận tiện mở bằng Excel.


## 7. Module 3 – Mô phỏng áp lực nước lỗ rỗng dương

Module 3 nhận trực tiếp chuỗi độ ẩm từ Module 2, không tự tạo lại kịch bản hoặc dữ liệu độ ẩm.

Mô hình hiện tượng gồm ba bước:

1. Độ ẩm trễ:
   `d(theta_delayed)/dt = (theta - theta_delayed) / tau_theta`
2. Mức kích hoạt sinh áp:
   `S = clip((theta_delayed - theta_critical) / (theta_reference - theta_critical), 0, 1)`
3. Sinh và tiêu tán áp lực:
   `du/dt = kg*S*(1 - u/u_max) - kr*u`

Thông số giả định ban đầu (chỉnh trong `config/settings.py`):
- Độ ẩm ngưỡng `theta_critical = 18%`.
- Độ ẩm tham chiếu `theta_reference = 45%`.
- Thời gian đáp ứng độ ẩm `tau_theta = 8 phút`.
- Tốc độ sinh áp `kg = 0.18 kPa/phút`.
- Hệ số tiêu tán `kr = 0.008 phút^-1`.
- Giới hạn số học `u_max = 8 kPa`.

**Cảnh báo:** các thông số trên là tham số hiện tượng để tạo đường cong áp lực tổng hợp, không phải tham số đo của cát và không chứng minh áp lực thực trong máng. Vì hiện chưa có cảm biến áp lực nước lỗ rỗng, `pore_pressure_kpa` phải được ghi nhận là *synthetic simulated target/nhãn mô phỏng*, không phải số đo thực. Mô hình có thể dùng để kiểm tra pipeline và tạo dữ liệu thử nghiệm, nhưng không đủ cơ sở để tuyên bố AI đã dự báo chính xác PWP thực tế.

Module 3 xuất:
- `outputs/module_03/<scenario_id>_pore_pressure.csv`
- `outputs/module_03/all_scenarios_pore_pressure.csv`
- `outputs/module_03/pore_pressure_summary.csv`

Các cột quan trọng: `soil_moisture_percent`, `delayed_moisture_percent`, `wetness_drive`, `pore_pressure_kpa`, `pore_pressure_rate_kpa_min`.

Chạy toàn bộ pipeline:
```bash
python main.py
```

Chạy đến Module 3 (các module 1 và 2 tự chạy trước):
```bash
python main.py --module 3
```


## 8. Module 4 – Mô phỏng tín hiệu MPU6050

Module 4 tạo tín hiệu tổng hợp 6 trục:
- Accelerometer: `acc_x_m_s2`, `acc_y_m_s2`, `acc_z_m_s2` (m/s²).
- Gyroscope: `gyro_x_deg_s`, `gyro_y_deg_s`, `gyro_z_deg_s` (degree/s).

Cấu hình mặc định:
- Tần số lấy mẫu: 50 Hz.
- Bao gồm trọng lực chiếu theo góc nghiêng, dao động đa tần và nhiễu trắng.
- Bốn chế độ tín hiệu: `normal`, `disturbance`, `pre_sliding`, `sliding`.
- Các chế độ được gán theo tỷ lệ thời gian cấu hình trong `MPU6050_SIMULATION["state_fractions"]`.

**Quan trọng:** bốn chế độ trên là các trạng thái tín hiệu tổng hợp được lập trình để kiểm thử xử lý tín hiệu và ML. Chúng không được suy ra từ mô hình ổn định mái dốc, không phải nhãn quan sát thực tế và không chứng minh đất đã sạt lở. Biên độ rung, góc nghiêng, tần số và nhiễu đều là giả định cần hiệu chỉnh bằng dữ liệu MPU6050 thực.

Đầu ra:
- `outputs/module_04/<scenario_id>_mpu6050_raw.csv`
- `outputs/module_04/all_scenarios_mpu6050.csv`
- `outputs/module_04/mpu6050_simulation_summary.csv`
- `outputs/module_04/mpu6050_metadata.json`

Chạy toàn bộ đến Module 4:
```bash
python main.py
# hoặc
python main.py --module 4
```

Chạy riêng Module 1–3 vẫn dùng:
```bash
python main.py --module 3
```


## 9. Module 5 – Xử lý tín hiệu và trích xuất đặc trưng MPU6050

Module 5 đọc raw CSV của Module 4, lọc 6 trục bằng Butterworth low-pass zero-phase, chia cửa sổ và trích xuất đặc trưng.

Cấu hình mặc định trong `config/settings.py`:
- Sampling rate từ Module 4: 50 Hz.
- Bộ lọc: Butterworth low-pass bậc 4.
- Cutoff: 10 Hz (Nyquist = 25 Hz).
- Window: 1 giây = 50 mẫu.
- Stride: 1 giây, không chồng lấp.
- Không lấy cửa sổ cuối nếu thiếu mẫu (`include_partial_window=False`).

Đặc trưng cho mỗi trục:
- Mean, Standard Deviation, Variance, RMS.
- Absolute Peak, Peak-to-Peak.

Đặc trưng vector:
- Acceleration magnitude: Mean, Std, RMS, Peak.
- Dynamic acceleration magnitude: RMS, Peak (sau khi trừ trung bình từng trục trong cửa sổ để giảm ảnh hưởng thành phần trọng lực).
- Gyroscope magnitude: Mean, Std, RMS, Peak.

Các cột `time_min`, `window_start_s`, `window_end_s` cho phép Module 6 ghép đặc trưng theo thời gian với dữ liệu độ ẩm và PWP. `synthetic_state` được giữ lại để phân tích dữ liệu mô phỏng; đây là nhãn trạng thái tín hiệu do Module 4 gán, không phải nhãn sạt lở đã xác nhận.

**Lưu ý:** `sosfiltfilt` là bộ lọc zero-phase phù hợp xử lý dữ liệu offline. Nó dùng dữ liệu cả trước và sau thời điểm đang lọc nên không thể dùng nguyên trạng cho hệ thống cảnh báo realtime. Khi triển khai realtime cần dùng bộ lọc causal như `sosfilt` hoặc bộ lọc IIR trạng thái liên tục và kiểm tra độ trễ.

Đầu ra:
- `outputs/module_05/<scenario_id>_mpu6050_features.csv`
- `outputs/module_05/all_scenarios_mpu6050_features.csv`
- `outputs/module_05/mpu6050_feature_summary.csv`
- `outputs/module_05/mpu6050_processing_metadata.json`

Chạy toàn bộ đến Module 5:
```bash
python main.py --module 5
```


## 10. Module 6 – Dataset Construction (2 datasets độc lập)

Module 6 đọc kết quả Module 3 và Module 5, sau đó tạo hai dataset riêng.

### Dataset A – Virtual PWP Sensor (AI 1)
- Input: `feature_soil_moisture_percent`
- Target: `target_pore_pressure_kpa`
- Nguồn target: PWP tổng hợp từ Module 3.
- Bài toán: regression.

### Dataset B – Landslide Prediction (AI 2)
- Input: độ ẩm, PWP mô phỏng và các đặc trưng MPU6050 theo cửa sổ.
- Target: `landslide_state` (Normal, Disturbance, Pre-sliding, Sliding).
- Nguồn nhãn: `synthetic_state` do Module 4 lập trình.
- Bài toán: classification.

### Đồng bộ và chia tập
- Ghép theo `scenario_id` và thời gian gần nhất (`merge_asof`).
- Dung sai ghép mặc định: 0.5 phút.
- Chia train/validation/test theo scenario_id, không chia ngẫu nhiên theo từng dòng để tránh rò rỉ các cửa sổ gần nhau.
- Hiện tại 3 scenario được gán lần lượt R90_T10=train, R90_T20=validation, R90_T30=test. Đây chỉ là phép chia sơ bộ vì số scenario còn ít.

### Cảnh báo khoa học
- Dataset A dùng PWP do Module 3 mô phỏng, không phải số đo thực.
- Dataset B dùng nhãn trạng thái tổng hợp từ Module 4, không phải nhãn sạt lở thực nghiệm.
- Dataset B hiện dùng PWP mô phỏng làm feature. Khi triển khai AI 2, cần thay bằng PWP dự đoán từ AI 1. Nên tạo thêm out-of-fold predictions của AI 1 để huấn luyện AI 2 sát với tình huống vận hành, tránh lệch giữa train và inference.

### Đầu ra
```text
outputs/module_06/
├── dataset_A_virtual_pwp/
│   ├── dataset_A_virtual_pwp.csv
│   ├── dataset_A_virtual_pwp_train.csv
│   ├── dataset_A_virtual_pwp_validation.csv
│   └── dataset_A_virtual_pwp_test.csv
├── dataset_B_landslide/
│   ├── dataset_B_landslide.csv
│   ├── dataset_B_landslide_train.csv
│   ├── dataset_B_landslide_validation.csv
│   └── dataset_B_landslide_test.csv
└── dataset_manifest.json
```

Chạy toàn bộ đến Module 6:
```bash
python main.py --module 6
```

## Module 7 - AI Virtual Pore Water Pressure Sensor

Module 7 trains a regression model using Dataset A from Module 6:

- Input: `feature_soil_moisture_percent`
- Target: `target_pore_pressure_kpa`
- Candidate models: Dummy Mean, Linear Regression, Ridge, SVR (RBF), Random Forest, Extra Trees, and HistGradientBoosting.
- Model selection: lowest validation MAE. The test split is not used to select the model.
- Metrics: MAE (kPa), RMSE (kPa), and R-squared.

Run after Module 6 has generated Dataset A:

```bash
python main.py --module 7
```

Outputs are saved under `outputs/module_07/virtual_pwp/`:

- `best_virtual_pwp_model.joblib`: selected trained model.
- `model_comparison_validation.csv`: candidate comparison on validation.
- `best_model_metrics.csv`: train/validation/test metrics for the selected model.
- `predictions_all_splits.csv`: actual and predicted PWP values for each row.
- `module_07_report.json`: model details, data ranges, and limitations.

Load and use the model in Python:

```python
from modules.module_07_virtual_pwp.module import load_best_model, predict_pore_pressure

model = load_best_model()
u_kpa = predict_pore_pressure(model, soil_moisture_percent=22.0)
print(u_kpa)
```

Scientific caveats: the target is generated by Module 3, not measured by a pore-pressure transducer. The current training split contains only one rainfall-duration scenario (71 rows), while validation and test contain different scenarios. Most validation/test moisture values lie outside the training moisture range. Therefore the current scores are a diagnostic of poor scenario transfer, not evidence of a field-ready virtual sensor. Moisture-only input also cannot fully represent wetting/drainage hysteresis. More independent experimental scenarios and measured PWP reference data are required before claiming real-world accuracy.

## Module 8 – AI Landslide Prediction

Module 8 trains a four-class classifier (`Normal`, `Disturbance`, `Pre-sliding`, `Sliding`) from Dataset B. It uses soil moisture, the **AI-predicted PWP from the saved Module 7 model**, and engineered MPU6050 features. The original Module 3 PWP column, timestamps, scenario identifiers, phase metadata and target-derived state fields are excluded from model inputs to reduce leakage.

Run after Modules 6 and 7 have generated their datasets/model:

```bash
python main.py --module 8
```

Outputs are written to `outputs/module_08/landslide_prediction/`. Candidate models are selected using validation macro-F1 and balanced accuracy; the test split is held out for final evaluation. Current labels and sensor signals are synthetic, so reported metrics are prototype results only, not validated real-world landslide detection performance.
