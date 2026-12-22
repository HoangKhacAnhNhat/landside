# v2 – Kết quả (nhãn theo vật lý)

Plan đăng ký trước: `v2/PLAN.md` (commit `d9753d6`). Các điểm lệch: `v2/DEVIATIONS.md` (D1–D11). Mọi số liệu là `SIMULATED_SENSOR`, chỉ đúng dưới giả định của bộ sinh này; không nói gì về máng hay mái dốc thật.

## Cổng kiểm tra
| Cổng | Kết quả | Số liệu |
|---|---|---|
| G0 bộ sinh không tầm thường (train+val) | PASS | tỷ lệ phá hoại 0,51; luật 1 đặc trưng tốt nhất (`mpu_acc_x_rms`) macro-F1 0,57; luật đồng hồ 0,35 |
| G1 chống rò rỉ | PASS | 63 đặc trưng, không có cột ẩn; đổi dữ liệu tương lai không làm đổi đặc trưng quá khứ; các tập không chung kịch bản |
| G2(i) tái lập bản gốc `9be6b87` | PASS | sai khác ≤ 4,4e-16; trên dữ liệu gốc, luật thời gian và luật 1 đặc trưng (`acc_z_std`) đều đạt 1,0 |
| G3 nhãn khớp vật lý (bổ sung, D10) | PASS | 252/252 kịch bản Sliding bắt đầu đúng lúc FS < 1; PWP lúc phá hoại 1,31–4,34 kPa |

So với bản gốc, hai lối tắt đã mất: luật 1 đặc trưng giảm từ 1,0 xuống 0,57, luật đồng hồ từ 1,0 xuống 0,35.

## T2 – dự báo FS < 1 trong 10 phút tới (test: 59 kịch bản phá hoại, 61 không phá hoại)
| Phương pháp | D3 test | FA test | Lead trung vị (phút) |
|---|---|---|---|
| B-rain (mưa 30 phút) | 0,68 | 0,16 | 27,5 |
| B-θ | 0,81 | 0,08 | 26,0 |
| B-tilt | 0,25 | 0,20 | 2,0 |
| B-time | 0,00 | 0,00 | – |
| B-vib (`acc_dynamic_magnitude_peak_max`) | 0,10 | 0,21 | 79,5 |
| **B-combo** (logistic: mưa, θ, tốc độ nghiêng), baseline chính | 0,80 | 0,12 | 15,0 |
| **HGB** (mô hình chính) | 0,90 | 0,15 | 9,0 |
| RF | 0,93 | 0,12 | 9,0 |
| HGB không MPU | 0,53 | 0,18 | 15,0 |
| HGB không thời gian | 0,97 | 0,20 | 11,0 |

**Kết luận theo plan: `AI_EQUAL`.** ΔD3 (HGB − B-combo) = +0,10, CI95 [0,00; 0,22]. Cận dưới không lớn hơn 0 nên không đạt `AI_BETTER`; kết quả nằm sát ngưỡng. Không có cờ `FA_EXCEEDED`.

Mô tả thêm, không dùng để kết luận:
- HGB phát hiện nhiều đợt hơn nhưng báo muộn hơn: lead trung vị 9 phút, so với 15 phút của B-combo và 26 phút của B-θ.
- Bỏ MPU khỏi HGB thì D3 giảm còn 0,53, nên phần lợi đến từ việc kết hợp chuyển động với mưa và θ.
- RF và HGB không dùng thời gian có D3 cao hơn HGB chính. Đây là so sánh sau khi có kết quả, không thay mô hình chính.

## T1 – nhận biết trạng thái hiện tại (mô tả)
HGB macro-F1 0,68; luật 1 đặc trưng 0,56; luật đồng hồ 0,34.

## G2(ii) – nhãn đồng hồ trên dữ liệu v2 (đối chứng)
HGB học nhãn đồng hồ đạt macro-F1 0,87, bỏ đặc trưng thời gian vẫn đạt 0,85, vì mưa tích lũy và θ cũng tăng dần theo thời gian. Một mô hình đạt điểm cao trên nhãn đồng hồ không chứng minh gì về sạt lở.

## OOD (β 30–34° hoặc P 120–160 mm; 50 phá hoại, 10 không phá hoại; mô tả)
D3 của các phương pháp từ 0,82 đến 0,92, nhưng FA 0,5–0,6 ở mọi phương pháp: ngưỡng chọn trong miền không chuyển sang được miền ngoài. Chỉ có 10 kịch bản không phá hoại nên con số FA rất thô.

## Đối chiếu dự đoán trước khi chạy (PLAN mục 8)
- G0 qua ngay lần đầu: đúng.
- `AI_EQUAL` so với B-combo: đúng, nhưng sát ngưỡng `AI_BETTER`.
- HGB thắng rõ B-rain và B-vib: đúng (0,90 so với 0,68 và 0,10).
- Nhãn đồng hồ học được nhờ thời gian: đúng một phần. Các đặc trưng tăng dần theo thời gian cũng đủ để học.
