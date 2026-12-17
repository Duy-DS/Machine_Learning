# Báo cáo Tổng kết Tái cấu trúc Dự án (3 Giai đoạn)

**Dự án:** Hotel Booking Cancellation Prediction (`hotel-booking-cancellation-ml`)  
**Nguồn gốc:** Đồ án Học phần Học Máy (SGU, 2025) — nâng cấp thành dự án End-to-End chuẩn Portfolio Data Scientist / ML Engineer.

---

## 1. Tóm tắt chuyển đổi từ hiện trạng gốc sang Worktree chuẩn

| Tiêu chí | Hiện trạng ban đầu (`PJ Final` / `Machine_Learning`) | Sau tái cấu trúc (`hotel-booking-cancellation-ml/`) |
| :--- | :--- | :--- |
| **Cấu trúc thư mục** | Phẳng (flat), toàn bộ code dồn vào 1 notebook `Hotel_booking.ipynb` (78 cells) | Phân tầng rõ `configs/`, `src/`, `notebooks/`, `app/`, `assets/`, `docs/`, `models/`, `tests/`, `scripts/` |
| **Vệ sinh dữ liệu/file** | Lẫn `Project_Healthcare.ipynb` và `healthcare_dataset.csv`, `README.md` trống (30 bytes), hardcode path máy cá nhân | Tách sạch 100% file lạc đề; dùng `configs/config.yaml` & `pathlib`; `hotel_bookings.csv` đặt trong `data/raw/` và ignore qua `.gitignore` |
| **Chống Data Leakage** | Tách `reservation_status_date` thành `res_year/month/day` (target leakage); fit `LabelEncoder` & `StandardScaler` trước `train_test_split`; lỗi scale trong RFE | Loại bỏ `reservation_status`, `reservation_status_date`, `assigned_room_type`, `arrival_date_year`; `RareCategoryGrouper` + `ColumnTransformer` đặt trọn trong `Pipeline` fit trên `X_train` |
| **Mô hình & Đánh giá** | 4 mô hình cơ bản (`LogReg`, `DT`, `NB`, `RF`); thiếu ROC-AUC, PR-AUC, Confusion Matrix; `XGBoost`/`LightGBM`/`SMOTE` mới chỉ là chữ hoặc comment | Chạy thực tế 7 cấu hình (`LogReg`, `NB`, `DT`, `RF`, `XGBoost`, `LightGBM`, `LightGBM+SMOTE`) + 5-fold Stratified CV + OOF Threshold Tuning + `SHAP` |
| **Triển khai & Kiểm thử** | FastAPI/Docker mới dừng ở đề xuất Chương 4 tiểu luận; 0 unit test | Có `FastAPI` (`app/api.py`), `Streamlit` (`app/streamlit_app.py`), `Dockerfile`, GitHub CI, và `5/5` pytest passed |

---

## 2. Kết quả nổi bật sau nâng cấp
- **Baseline công bằng (Phase 1):** `Random Forest` đạt `0.8988` ROC-AUC (`0.7917` Accuracy, `0.7676` F1 macro); `Logistic Regression` tăng từ `0.7077` lên `0.7632` Accuracy (`0.8540` ROC-AUC) nhờ chuyển từ `LabelEncoder` sang `OneHotEncoder` + `RareCategoryGrouper`.
- **Mô hình tốt nhất (Phase 2):** **`LightGBM`** đạt **`0.9100` Test ROC-AUC** (`0.9077` 5-fold CV AUC). Sau hiệu chỉnh ngưỡng OOF (`0.58`), Accuracy đạt **`0.8341`**, F1(macro) đạt **`0.8024`**, F1 lớp hủy (`1`) đạt **`0.7233`** (cân bằng giữa `Precision=0.6677` và `Recall=0.7891`).
- **Explainability:** `SHAP` xác định các yếu tố chi phối mạnh nhất gồm `required_car_parking_spaces`, `country_PRT`, `market_segment_Online TA`, `lead_time`, `total_of_special_requests`.

---

## 3. Hướng dẫn đưa lên GitHub (Dành cho chủ dự án)
Thư mục gốc `PJ Final/` được giữ nguyên toàn bộ file nộp đại học cũ để tránh mất dữ liệu học tập. Thư mục sạch `hotel-booking-cancellation-ml/` là repository độc lập sẵn sàng đẩy lên GitHub:
1. Vào GitHub đổi tên repo `Machine_Learning` → `hotel-booking-cancellation-ml` (hoặc tạo repo mới).
2. Tại `hotel-booking-cancellation-ml/`, chạy:
   - `git init`
   - `git add .` (kiểm tra `git status` để chắc chắn `data/raw/hotel_bookings.csv` đang được `.gitignore` bỏ qua)
   - `git commit -m "Refactor hotel booking cancellation ML project into leakage-free end-to-end pipeline"`
   - `git branch -M main`
   - `git remote add origin https://github.com/Duy-DS/hotel-booking-cancellation-ml.git`
   - `git push -u origin main`

---

## 4. Danh mục báo cáo & chỉ số đã lưu
- [phase1_report.md](phase1_report.md) & [phase1_metrics.json](phase1_metrics.json)
- [phase2_report.md](phase2_report.md) & [phase2_metrics.json](phase2_metrics.json)
- [phase3_report.md](phase3_report.md)
- [final_refactoring_report.md](final_refactoring_report.md)

