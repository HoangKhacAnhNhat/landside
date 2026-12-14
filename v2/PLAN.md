# v2 – Nhãn theo vật lý cho bộ mô phỏng máng (plan đăng ký trước)

Ngày: 14/12/2026. Người làm: Quynh (TQanh23), có Claude hỗ trợ. Gốc: repo `HoangKhacAnhNhat/landside` commit `9be6b87` của Anh Nhật; Anh Nhật cho phép dùng tự do (Quynh xác nhận 14/12/2026), ghi công trong README.
Plan này được commit **trước** mọi dòng code v2. Mọi thay đổi sau đó ghi thành mục lệch D1, D2, … trong `v2/DEVIATIONS.md`, không sửa file này.

Phạm vi: chỉ thư mục `v2/` trong fork `TQanh23/landside`. Không sửa `modules/` gốc (pipeline gốc vẫn chạy lại được). Không mở PR vào repo của Anh Nhật. Không đụng `landslide_ai` (đã đóng băng code ở `6dce3d7`). Đây là hướng phát triển sau ĐATN; không đưa số nào vào ĐATN nếu thầy hướng dẫn chưa đồng ý. Mọi dữ liệu là `SIMULATED_SENSOR`; không có kết luận nào về mái dốc thật.

## 1. Vấn đề cần sửa (đã kiểm tra trên `9be6b87`)
- Nhãn 4 trạng thái được gán theo tỷ lệ thời gian 0,20/0,50/0,85, không theo mưa hay PWP.
- Biên độ rung và độ nghiêng của MPU6050 được đặt trực tiếp theo nhãn.
- Hệ quả trên tập test: RF đạt accuracy 1,0; luật thời gian đạt 1,0; ngưỡng một đặc trưng (`acc_x_std`) đạt 1,0. R90_T10 có "Sliding" khi PWP chỉ 0,04 kPa.
- Bộ lọc `sosfiltfilt` dùng cả dữ liệu tương lai. Chỉ có 3 kịch bản.

## 2. Bộ sinh dữ liệu v2: chuỗi nhân quả
Mưa → θ → PWP → FS → chuyển vị → tín hiệu MPU6050. Nhãn chỉ lấy từ FS ẩn; mô hình không bao giờ thấy FS, PWP thật, chuyển vị hay tham số kịch bản.

1. **Mưa** (bước 1 phút). Tổng lượng P ~ U[10, 120] mm, thời lượng D ~ U[10, 60] phút, dạng ∈ {đều, dồn đầu, dồn cuối, hai đợt}. Mưa bắt đầu sau một đoạn nền ngẫu nhiên U[5, 20] phút. Theo dõi tiếp 60 phút sau mưa.
2. **θ**: giữ mô hình M2 của Anh Nhật (tăng theo mưa tích lũy, hồi quy mũ sau mưa), thêm trần bão hòa θs ~ U[35, 45] %. Tham số mỗi kịch bản: θ0 ~ U[10, 22] %, k ~ U[0,15; 0,35] %/mm, τ ~ U[120, 240] phút.
3. **PWP**: giữ phương trình M3 (θ trễ → mức kích hoạt → sinh/tiêu tán áp). Mỗi kịch bản rút τθ ~ U[5, 12] phút, kg ~ U[0,12; 0,25] kPa/phút, kr ~ U[0,004; 0,012] /phút, θcrit ~ U[16, 22] %, u_max = 8 kPa.
4. **FS** theo mái dốc vô hạn, z = 0,45 m: FS = [c′ + (γz cos²β − u) tanφ′] / (γz sinβ cosβ), với β ~ U[20, 30]°, φ′ ~ U[30, 36]°, c′ ~ U[0; 0,8] kPa, γ ~ U[17, 19] kN/m³.
5. **Chuyển vị ẩn**: v = 0 khi FS ≥ FS_c, với FS_c ~ U[1,05; 1,20]. Từ ngưỡng đó xuống 1, khối đất trượt chậm với v = A·((FS_c − FS)/(FS_c − 1))², A ~ lognormal(trung vị 0,3 mm/phút, σ 0,8). Khi FS < 1 lần đầu, khối đất phá hoại: v = V_f ~ U[20, 100] mm/phút trong 3–8 phút, sau đó giảm dần về 0.
6. **MPU6050 50 Hz**. Thanh cảm biến có hệ số ghép c ~ U[0,2; 1,0] và độ trễ ~ U[0, 3] phút. Độ nghiêng = k_tilt·c·d/L cộng trôi ngẫu nhiên. Biên độ rung = nền + g·c·√v. Thêm nhiễu trắng như M4 và **xung nhiễu không liên quan sạt lở** (người, bơm): tần suất Poisson λ ~ U[0; 0,3]/phút, kéo dài 2–20 s, biên độ 0,05–0,5 m/s².
7. **Cảm biến quan sát**: mưa (nhiễu 5 %), θ (lệch hiệu chuẩn ±2 điểm %, nhiễu σ 0,5). PWP không đo được, vì máng thật chưa có cảm biến PWP.

**Nhãn chính (vật lý)**: Normal khi FS ≥ 1,30; Disturbance khi 1,15 ≤ FS < 1,30; Pre-sliding khi 1,00 ≤ FS < 1,15; Sliding khi FS < 1, giữ nguyên Sliding từ lần đầu FS < 1 trở đi.
**Nhãn đối chứng (đồng hồ)**: công thức 0,20/0,50/0,85 của M4. Chỉ dùng để đo lối tắt, không bao giờ huấn luyện mô hình chính bằng nhãn này và không gộp hai nhãn.

## 3. Đặc trưng (nhân quả, mỗi phút)
- MPU: lọc **`sosfilt`** (nhân quả, Butterworth bậc 4, 10 Hz), đặc trưng cửa sổ 1 s như M5, rồi lấy trung bình và cực đại trong mỗi phút. Thêm độ nghiêng ước lượng từ gia tốc trọng trường và tốc độ đổi nghiêng trong 5 phút.
- Mưa: tổng 10/30/60 phút, mưa tích lũy. θ: giá trị hiện tại và thay đổi trong 10 phút. Thời gian từ lúc mưa bắt đầu.
- Kiểm tra G1: đổi dữ liệu sau thời điểm t thì đặc trưng tại t không đổi; danh sách cột X không chứa cột ẩn nào.

## 4. Dữ liệu và chia tập
- 400 kịch bản trong miền nêu trên (seed 20261214), chia theo kịch bản: train 200 / val 80 / test 120.
- Thêm 60 kịch bản **OOD**: β ∈ (30, 34]° hoặc P ∈ (120, 160] mm. Chỉ báo cáo mô tả.
- Seed mô hình: 17, 29, 41, 53, 67. Ngưỡng và lựa chọn mô hình chỉ dùng train/val. Tập test chỉ chạy một lần.

## 5. Nhiệm vụ
- **T2 (chính, dự báo)**: tại phút t, khi chưa phá hoại, dự báo FS < 1 trong (t, t+10] phút. Đánh giá theo đợt: báo động là phút đầu tiên điểm số ≥ ngưỡng. **D3** = tỷ lệ kịch bản phá hoại được báo trước ≥ 3 phút. **FA** = tỷ lệ kịch bản không phá hoại có báo động. Mỗi phương pháp chọn ngưỡng trên val để D3 lớn nhất với FA ≤ 0,20.
- **T1 (phụ, nhận biết hiện tại)**: phân loại 4 trạng thái. Báo cáo macro-F1, chỉ mô tả.

## 6. Phương pháp so sánh
- Luật đơn: B-rain (mưa 30 phút ≥ R*), B-θ (θ ≥ θ*), B-tilt (tốc độ nghiêng 5 phút ≥ s*), B-vib (một đặc trưng MPU tốt nhất, chọn trên train), B-time (thời gian từ khi mưa bắt đầu ≥ T*).
- Thống kê đơn giản: **B-combo** = hồi quy logistic trên (mưa tích lũy, mưa 30 phút, θ, tốc độ nghiêng).
- AI: **HGB là mô hình chính** (định trước, tránh chọn nhiều lần); RF là phụ. Ablation: AI không dùng MPU, AI không dùng thời gian.
- Baseline so sánh chính = baseline có D3 cao nhất trên val.

## 7. Cổng và tiêu chí (định trước)
- **G0, bộ sinh không tầm thường** (chỉ train+val, chạy trước mọi mô hình AI):
  - (a) tỷ lệ kịch bản phá hoại nằm trong [0,30; 0,70];
  - (b) ngưỡng một đặc trưng tốt nhất cho T1 đạt macro-F1 ≤ 0,90;
  - (c) luật theo tỷ lệ thời gian cho nhãn vật lý đạt macro-F1 ≤ 0,70.
  - Nếu trượt: được sửa **một vòng**, chỉ các tham số nhiễu, ghép và miền mưa, ghi D-mục. Trượt lần hai thì kết luận `GENERATOR_TRIVIAL` và dừng.
- **G1, chống rò rỉ**: như mục 3, cộng kiểm tra tập train/val/test không chung kịch bản.
- **G2, đối chứng**: chạy lại pipeline gốc ở `9be6b87`, kết quả phải bằng repo (RF 1,0; luật thời gian 1,0). Huấn luyện HGB trên nhãn đồng hồ của dữ liệu v2 và ghi lại kết quả để minh họa lối tắt.
- **Kết luận T2** (test, bootstrap 2000 lần theo kịch bản, phân tầng phá hoại / không phá hoại), ΔD3 = HGB − baseline chính:
  - `AI_BETTER`: ΔD3 ≥ 0,10 và cận dưới CI95 > 0;
  - `AI_WORSE`: ΔD3 ≤ −0,10 và cận trên CI95 < 0;
  - `AI_EQUAL` cho mọi trường hợp còn lại.
  - FA trên test được báo cáo cạnh D3. Nếu FA của HGB > 0,30 thì thêm nhãn `FA_EXCEEDED`.

## 8. Dự đoán trước khi chạy
- G0 qua ngay lần đầu: khoảng 60 %.
- T2: `AI_EQUAL` so với B-combo khoảng 60 %, `AI_BETTER` khoảng 30 %, `AI_WORSE` khoảng 10 %.
- HGB thắng rõ từng luật đơn (B-rain, B-vib) với xác suất khoảng 70 %.
- Kết quả của HGB trên nhãn đồng hồ v2 sẽ cao chủ yếu nhờ đặc trưng thời gian.
- Dù kết quả ra sao, nó chỉ nói AI kết hợp các kênh tốt đến đâu **dưới giả định của chính bộ sinh này**, không nói gì về máng thật.

## 9. Đầu ra
`v2/outputs/`: `v2_scenarios.csv`, `v2_g0_gate.json`, `v2_g1_gate.json`, `v2_g2_controls.json`, `v2_t2_results.csv`, `v2_t2_bootstrap.csv`, `v2_t1_results.csv`, `v2_ood.csv`, `v2_verdict.json`, `v2_report.md`, `v2_environment.json`. Văn bản ghi LF.
