# Landslide Simulation – HTML Dashboard

Mở `index.html` trực tiếp bằng Chrome/Edge (không cần cài server, không cần Internet).

## Nội dung
- Module 1: hình học máng, cường độ mưa 90 mm/h, ba kịch bản 10/20/30 phút.
- Module 2: công thức baseline tăng ẩm theo mưa tích lũy và hồi quy mũ sau mưa.
- Module 3: bộ lọc độ ẩm trễ, wetness drive, phương trình sinh/tiêu tán PWP.
- Module 4–5: hiển thị đặc trưng MPU6050 tổng hợp đã sinh và xử lý trong project.
- Module 7–8: hiển thị dự đoán AI đã lưu cho các kịch bản gốc.

## Điều khiển
Chọn kịch bản, chỉnh thông số, bấm Chạy mô phỏng / +10 phút / Chạy hết. Có thể xuất CSV/JSON cho chuỗi Module 2–3 hiện tại.

## Lưu ý khoa học
- Module 2 vẫn là mô hình kinh nghiệm baseline, không phải bộ giải Richards.
- Module 3 là mô hình PWP hiện tượng, không phải số đo.
- MPU6050 và nhãn trạng thái hiện là dữ liệu tổng hợp.
- AI1/AI2 trong dashboard là dự đoán đã sinh từ cấu hình gốc; nếu sửa tham số Module 2–3, các đường AI không được huấn luyện/chạy suy luận lại.
- Sơ đồ vị trí cảm biến chỉ minh họa; không thay thế bản vẽ lắp đặt thực tế.
