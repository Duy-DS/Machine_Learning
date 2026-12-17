# Báo cáo Giai đoạn 2: Gradient Boosting, Xử lý mất cân bằng, Threshold Tuning & SHAP

**Ngày thực hiện:** 2026-12-17  
**Phạm vi:** Hiện thực hóa các thuật toán boosting (`LightGBM`, `XGBoost`) và `SMOTE` (vốn chỉ nằm ở mức đề xuất/commented out trong đồ án gốc), tối ưu ngưỡng xác suất trên Out-of-Fold (OOF) và giải thích mô hình bằng `SHAP`.

---

## 1. Các hạng mục đã triển khai
1. **Mô hình Gradient Boosting thực tế (`src/models/train.py`):**
   - `LightGBM` (`n_estimators=300`, `num_leaves=63`, `learning_rate=0.06`, `scale_pos_weight=2.6378`).
   - `XGBoost` (`n_estimators=300`, `max_depth=6`, `learning_rate=0.08`, `scale_pos_weight=2.6378`).
   - **Lưu ý kỹ thuật Windows OpenMP:** Khi import `lightgbm` sau `RandomForestClassifier` trên Windows, thư viện C của LightGBM xảy ra xung đột thread-pool (`OSError: access violation` tại `LGBM_DatasetSetField`). Đã khắc phục triệt để bằng cách thiết lập `KMP_DUPLICATE_LIB_OK=TRUE` và import `lightgbm`/`xgboost` trước `sklearn`.
2. **Thử nghiệm `SMOTE` trong `imblearn.pipeline.Pipeline`:**
   - Giải nén trực tiếp các bước tiền xử lý (`rare_grouper`, `col_transform`) vào `ImbPipeline` trước `SMOTE` và `LGBMClassifier`, đảm bảo dữ liệu tổng hợp chỉ sinh ra trong từng fold huấn luyện của 5-fold Stratified CV (không rò rỉ sang validation fold).
3. **OOF Threshold Tuning (`find_optimal_f1_threshold`):**
   - Dùng `cross_val_predict` (5-fold trên `X_train`) để tìm ngưỡng xác suất tối ưu F1 của lớp thiểu số (`is_canceled = 1`), sau đó mới đánh giá cố định trên tập test.
   - Ngưỡng tối ưu tìm được: **`0.58`** (OOF `F1_canceled = 0.7194`).
4. **Model Explainability (`SHAP TreeExplainer`) & Artifact Persistence:**
   - Tính SHAP trên `1,500` mẫu tập test cho mô hình tốt nhất (`LightGBM`), xuất `assets/feature_importance_shap.png`.
   - Lưu pipeline hoàn chỉnh tại `models/best_model.joblib` và metadata tại `models/model_metadata.json`.

---

## 2. Bảng kết quả thực nghiệm đầy đủ (Leakage-Free, `n_test = 26,219`)

| Mô hình | CV ROC-AUC (5-fold) | Test ROC-AUC | Test PR-AUC | Accuracy | F1 (Macro) | Precision (`1`) | Recall (`1`) | F1 (`1`) | Thời gian (CV+Fit) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LightGBM`** *(default `0.50`)* | **`0.9077 ± 0.0017`** | **`0.9100`** | `0.7965` | `0.8172` | `0.7908` | `0.6245` | `0.8402` | `0.7165` | 20.11s |
| **`LightGBM` *(tuned `thr=0.58`)*** | **`0.9077 ± 0.0017`** | **`0.9100`** | `0.7965` | `0.8341` | **`0.8024`** | `0.6677` | `0.7891` | **`0.7233`** | — |
| `LightGBM + SMOTE` | `0.9070 ± 0.0017` | `0.9100` | **`0.7966`** | **`0.8419`** | `0.7987` | **`0.7235`** | `0.6881` | `0.7053` | 57.51s |
| `XGBoost` | `0.9053 ± 0.0016` | `0.9081` | `0.7929` | `0.8128` | `0.7871` | `0.6162` | `0.8463` | `0.7131` | 24.16s |
| `Random Forest` | `0.8968 ± 0.0019` | `0.8988` | `0.7685` | `0.7917` | `0.7676` | `0.5827` | **`0.8538`** | `0.6927` | 46.86s |
| `Decision Tree` | `0.8728 ± 0.0033` | `0.8759` | `0.7037` | `0.7644` | `0.7417` | `0.5458` | `0.8518` | `0.6653` | 8.59s |
| `Logistic Regression` | `0.8529 ± 0.0031` | `0.8540` | `0.6792` | `0.7632` | `0.7355` | `0.5474` | `0.7995` | `0.6499` | 10.66s |
| `Gaussian Naive Bayes` | `0.7643 ± 0.0034` | `0.7648` | `0.5534` | `0.7464` | `0.6801` | `0.5394` | `0.5297` | `0.5345` | 4.37s |

### So sánh Ma trận nhầm lẫn của `LightGBM` (trước vs. sau Threshold Tuning)
- Ngưỡng mặc định `0.50`: `TN = 15,370`, `FP = 3,641`, `FN = 1,152`, `TP = 6,056`.
- Ngưỡng tối ưu OOF `0.58`: `TN = 16,180`, `FP = 2,831`, `FN = 1,520`, `TP = 5,688` → giảm `810` cảnh báo giả (`FP`), tăng Accuracy lên `83.41%`, F1(macro) lên `0.8024` và F1(canceled) lên `0.7233`.

---

## 3. Top 10 đặc trưng ảnh hưởng mạnh nhất theo SHAP (`LightGBM`)
1. `required_car_parking_spaces` (`mean |SHAP| = 0.9547`)
2. `country_PRT` (`0.7900`)
3. `market_segment_Online TA` (`0.5555`)
4. `lead_time` (`0.4333`)
5. `total_of_special_requests` (`0.3998`)
6. `agent_9` (`0.2624`)
7. `booking_changes` (`0.1842`)
8. `customer_type_Transient` (`0.1774`)
9. `agent_240` (`0.1426`)
10. `adr` (`0.1319`)

Các biểu đồ đã được lưu tại `assets/roc_auc_comparison.png`, `assets/confusion_matrix_best_model.png`, `assets/model_comparison_metrics.png`, và `assets/feature_importance_shap.png`.

