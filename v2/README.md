# v2 – Bộ sinh dữ liệu máng có nhãn theo vật lý

Dựa trên repo `HoangKhacAnhNhat/landside` (commit `9be6b87`) của **Hoàng Khắc Anh Nhật**. Mô hình θ (M2), PWP (M3) và đặc trưng MPU6050 (M5) giữ theo thiết kế của Anh Nhật; Anh Nhật cho phép dùng tự do. Thư mục `modules/` gốc không bị sửa.

v2 sửa hai lỗi của bản gốc:
1. Rung và độ nghiêng MPU6050 bây giờ sinh từ chuyển vị ẩn, tức là từ FS, chứ không từ nhãn. Có thêm nhiễu, độ trễ, hệ số ghép và xung nhiễu ngoài.
2. Nhãn tính từ FS (mái dốc vô hạn, theo PWP), nên không còn "Sliding" khi PWP gần bằng 0.

Đọc `PLAN.md` (đăng ký trước), `DEVIATIONS.md` và `outputs/v2_report.md`.

```bash
pip install numpy pandas scipy scikit-learn pyarrow
python -m v2.run_v2 gen && python -m v2.run_v2 g0 && python -m v2.run_v2 g1
python -m v2.g2_original      # chạy lại bản gốc (mất khoảng 1 phút)
python -m v2.run_v2 models && python -m v2.g3_consistency
```
Chạy từ thư mục gốc repo. Môi trường đã dùng: `outputs/v2_environment.json`.
