# Báo cáo Giai đoạn 1: Tái cấu trúc Worktree & Sửa lỗi Data Leakage

**Ngày thực hiện:** 2026-12-17  
**Phạm vi:** Tái cấu trúc mã nguồn từ notebook đơn lẻ `Hotel_booking.ipynb` sang kiến trúc module hóa `src/`, loại bỏ hoàn toàn các file lạc đề và khắc phục các lỗi học thuật/data leakage.

---

## 1. Các hạng mục đã hoàn thành
1. **Khởi tạo worktree chuẩn hóa:** `hotel-booking-cancellation-ml/` với phân tách rõ `configs/`, `data/`, `docs/`, `models/`, `notebooks/`, `scripts/`, `src/`, `tests/`, `app/`, `assets/`.
2. **Loại bỏ hoàn toàn dữ liệu lạc đề:** Tách riêng, không đưa `Project_Healthcare.ipynb`, `healthcare_dataset.csv`, và các bài tập khác vào repository mới.
3. **Module hóa pipeline (Anti-Leakage):**
   - `src/data/ingest.py`: Đọc CSV bằng `pathlib` (loại bỏ hardcode đường dẫn máy cá nhân) và kiểm tra schema cột bắt buộc.
   - `src/data/preprocess.py`: Làm sạch missing values (`children -> 0`, `country/agent/company -> 'Unknown'`), xóa `31,994` dòng trùng lặp (còn `87,396` dòng), tạo 5 đặc trưng cấp dòng (`total_stay`, `total_guests`, `cancellation_rate`, `adr_per_guest`, `has_company`) và **loại bỏ nghiêm ngặt các cột leakage**: `reservation_status`, `reservation_status_date`, `assigned_room_type`, `arrival_date_year`.
   - `src/features/build_features.py`: Xây dựng `RareCategoryGrouper` + `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) nằm trọn trong `sklearn.pipeline.Pipeline` — chỉ `fit` trên tập huấn luyện (`X_train`, `61,177` dòng, tỷ lệ hủy `27.49%`) và biến đổi tập kiểm tra (`X_test`, `26,219` dòng, tỷ lệ hủy `27.49%`) thông qua `train_test_split(..., stratify=y)`.
4. **Bổ sung độ đo & trực quan hóa bị thiếu:**
   - Bổ sung `ROC-AUC`, `PR-AUC`, `Confusion Matrix` và tách riêng metric cho lớp thiểu số (`is_canceled = 1`) bên cạnh `macro avg`.
   - Xuất 5 biểu đồ 300 DPI vào `assets/`: `eda_cancellation_rate.png`, `correlation_heatmap.png`, `phase1_roc_pr_curves.png`, `phase1_confusion_matrix_best.png`, `phase1_model_comparison.png`.

---

## 2. Kết quả thực nghiệm Giai đoạn 1 (Leakage-Free Baselines)

| Mô hình | CV ROC-AUC (5-fold) | Test ROC-AUC | Test PR-AUC | Accuracy | F1 (Macro) | Precision (Canceled=1) | Recall (Canceled=1) | F1 (Canceled=1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | `0.8968 ± 0.0019` | **`0.8988`** | **`0.7685`** | **`0.7917`** | **`0.7676`** | **`0.5827`** | **`0.8538`** | **`0.6927`** |
| **Decision Tree** | `0.8728 ± 0.0033` | `0.8759` | `0.7037` | `0.7644` | `0.7417` | `0.5458` | `0.8518` | `0.6653` |
| **Logistic Regression** | `0.8529 ± 0.0031` | `0.8540` | `0.6792` | `0.7632` | `0.7355` | `0.5474` | `0.7995` | `0.6499` |
| **Gaussian Naive Bayes** | `0.7643 ± 0.0034` | `0.7648` | `0.5534` | `0.7464` | `0.6801` | `0.5394` | `0.5297` | `0.5345` |

### Ma trận nhầm lẫn của mô hình tốt nhất Giai đoạn 1 (`Random Forest`)
- `TN = 14,604` | `FP = 4,407` | `FN = 1,054` | `TP = 6,154` (trên `26,219` mẫu test).

---

## 3. So sánh & Nhận xét kỹ thuật (Trước vs. Sau khi sửa Leakage)
1. **Ảnh hưởng của `OneHotEncoder` & sửa lỗi `LabelEncoder`:** Khi bỏ `LabelEncoder` (vốn áp đặt thứ tự giả lên biến phân loại như `country`, `agent`, `market_segment`) sang `OneHotEncoder` kèm `RareCategoryGrouper`, **`Logistic Regression` tăng mạnh** từ Accuracy `0.7077` / F1(macro) `0.6784` (notebook cũ) lên **`0.7632` Accuracy / `0.7355` F1(macro) / `0.8540` ROC-AUC**. Tương tự, `Gaussian Naive Bayes` tăng từ `0.6919` lên `0.7464` Accuracy.
2. **Ảnh hưởng khi loại bỏ Target Leakage (`reservation_status_date`):** Ở notebook cũ, việc giữ `res_year`, `res_month`, `res_day` đã khiến `Random Forest` đạt `0.8830` Accuracy và `0.8443` F1(macro) một cách giả tạo vì ngày cập nhật trạng thái mang thông tin tương lai. Sau khi loại bỏ leakage, các mô hình phản ánh đúng năng lực dự đoán thực tế tại thời điểm đặt phòng (`Random Forest` đạt `0.8988` ROC-AUC và bắt được `85.38%` ca hủy phòng).
3. **Vấn đề cần giải quyết ở Giai đoạn 2:** Do dùng `class_weight='balanced_subsample'` với ngưỡng mặc định `0.50`, Recall lớp `1` của Random Forest cao (`0.8538`) nhưng Precision lớp `1` còn thấp (`0.5827`, `FP = 4,407`). Giai đoạn 2 sẽ đưa vào **XGBoost**, **LightGBM**, **SMOTE (trong pipeline)**, **Threshold Tuning (OOF)** và **SHAP**.

