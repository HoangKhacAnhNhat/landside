# Các điểm lệch và chi tiết bổ sung so với PLAN.md

Ghi theo thứ tự thời gian. Plan gốc: commit `d9753d6`, sha256 `9088c034…48f`.

- **D1 (trước khi sinh dữ liệu).** Plan không nói gì nếu mái dốc đã mất ổn định trước khi mưa. Khi β = 30° và φ′ = 30° thì FS(u = 0) ≈ 1 ngay từ đầu. Xử lý: rút lại bộ tham số nếu FS(u = 0) < 1,25 (`FS_STABLE_MIN`). Áp dụng cho cả tập OOD.
- **D2 (trước khi chạy mô hình).** Plan ghi 5 seed nhưng không nói cách gộp. Xử lý: lấy trung bình xác suất dự đoán của 5 seed thành một điểm số duy nhất cho HGB và RF.
- **D3.** Siêu tham số cố định, không tinh chỉnh: HGB `max_iter=300, learning_rate=0.05`; RF `n_estimators=300, min_samples_leaf=5, class_weight=balanced_subsample`; B-combo là StandardScaler + LogisticRegression `class_weight=balanced`.
- **D4.** "Luật 1 đặc trưng" (G0b, T1) được hiện thực bằng cây quyết định 4 lá trên đúng một cột. Cách này bao trùm mọi luật 3 ngưỡng, kể cả luật không đơn điệu, nên chặt hơn so với plan. G0b được tính trên mọi đặc trưng, kể cả thời gian, mưa và θ.
- **D5.** B-vib: trên train, với mỗi cột `mpu_*`, chọn ngưỡng sao cho D3 lớn nhất với FA ≤ 0,20; lấy cột có D3 cao nhất. Ngưỡng cuối cùng chọn lại trên val như các phương pháp khác. Điểm số càng cao càng báo động.
- **D6.** Bootstrap ΔD3: D3 chỉ phụ thuộc các kịch bản phá hoại, nên chỉ lấy mẫu lại tầng phá hoại của test (2000 lần, seed 20261214). Ngưỡng giữ cố định như đã chọn trên val.
- **D7.** Lệnh `gen` in tỷ lệ phá hoại của mọi tập, kể cả test (test 0,49, OOD 0,83) trước khi chạy G0. Đây là thuộc tính của bộ sinh, không phải kết quả mô hình. Không có tham số nào bị sửa sau khi thấy các số này.
- **D8.** G2(i): coi là tái lập được nếu sai khác tuyệt đối lớn nhất trên các file metrics của M7/M8 nhỏ hơn 1e-9. Kết quả chạy lại: 4,4e-16 và 0.
- **D9.** Mô hình HGB chính dùng cả `time_since_rain_start` (có trong danh sách đặc trưng của plan). Ablation HGB-noTime được báo cáo riêng.
- **D10 (sau khi chạy mô hình).** Thêm G3 (`g3_consistency.py`) theo đề nghị kiểm tra lỗi "Sliding khi PWP 0,04 kPa": mọi đoạn Sliding phải bắt đầu đúng phút FS < 1 lần đầu, PWP tại đó cao hơn lúc bắt đầu mưa, và không có chuyển vị khi FS ≥ 1,20. Đây là kiểm tra bổ sung, không ảnh hưởng tới kết luận T2. Kết quả: PASS, 252/252 kịch bản; PWP lúc phá hoại 1,31–4,34 kPa.
- **D11.** B-time không tìm được ngưỡng nào có FA ≤ 0,20 trên val, vì mọi kịch bản không phá hoại rồi cũng đạt cùng mức thời gian. Ngưỡng bằng +∞ nên D3 = 0, tức là luật thời gian không dùng được để dự báo.
