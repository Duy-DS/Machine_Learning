# Experiment Log — Original Academic Baseline vs. Refactored Pipeline

## 1. Original Academic Notebook (`Hotel_booking.ipynb`, 2025)
- **Dataset:** `hotel_bookings.csv` (`119,390` raw -> `87,396` deduplicated; `72.51%` Not Canceled / `27.49%` Canceled).
- **Known Limitations Identified During Audit:**
  1. Target leakage via `res_year`, `res_month`, `res_day` extracted from `reservation_status_date`.
  2. `LabelEncoder` and `StandardScaler` fit on full dataset prior to `train_test_split`.
  3. RFE loop dropped constructor hyperparameters and switched from scaled to unscaled data.
  4. `ROC-AUC`, `PR-AUC`, `Confusion Matrix`, `XGBoost`, `LightGBM`, and `SMOTE` were not executed.

| Original Experiment | Features | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression` (RFA) | 16 | 0.7077 | 0.6764 | 0.7159 | 0.6778 |
| `DecisionTreeClassifier` (RFA) | 12 | 0.8320 | 0.7895 | 0.7866 | 0.7881 |
| `GaussianNB` (RFA) | 10 | 0.6919 | 0.6394 | 0.6611 | 0.6441 |
| `RandomForestClassifier` (All) | 22 | 0.8830 | 0.8701 | 0.8263 | 0.8443 |
| `LogisticRegression` (GridSearchCV on L1) | 22 | 0.7077 | 0.6775 | 0.7177 | 0.6784 |

---

## 2. Refactored Leakage-Free Pipeline (Phase 1 & Phase 2, 2026)
- **Key Fixes:** Dropped `reservation_status`, `reservation_status_date`, `assigned_room_type`, `arrival_date_year`; moved `RareCategoryGrouper`, `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside `sklearn.pipeline.Pipeline` fit strictly on `X_train` (`61,177` rows; stratified 70/30 split, `random_state=42`).

| Model | CV ROC-AUC (5-fold) | Test ROC-AUC | Test PR-AUC | Accuracy | F1 (Macro) | F1 (Canceled=1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LightGBM` (`thr=0.58` OOF)** | **`0.9077 ± 0.0017`** | **`0.9100`** | `0.7965` | `0.8341` | **`0.8024`** | **`0.7233`** |
| `LightGBM` (`thr=0.50`) | `0.9077 ± 0.0017` | `0.9100` | `0.7965` | `0.8172` | `0.7908` | `0.7165` |
| `LightGBM + SMOTE` (in-fold) | `0.9070 ± 0.0017` | `0.9100` | **`0.7966`** | **`0.8419`** | `0.7987` | `0.7053` |
| `XGBoost` | `0.9053 ± 0.0016` | `0.9081` | `0.7929` | `0.8128` | `0.7871` | `0.7131` |
| `Random Forest` | `0.8968 ± 0.0019` | `0.8988` | `0.7685` | `0.7917` | `0.7676` | `0.6927` |
| `Decision Tree` | `0.8728 ± 0.0033` | `0.8759` | `0.7037` | `0.7644` | `0.7417` | `0.6653` |
| `Logistic Regression` | `0.8529 ± 0.0031` | `0.8540` | `0.6792` | `0.7632` | `0.7355` | `0.6499` |
| `Gaussian Naive Bayes` | `0.7643 ± 0.0034` | `0.7648` | `0.5534` | `0.7464` | `0.6801` | `0.5345` |

