# Hotel Booking Cancellation Prediction (End-to-End ML Pipeline)

Predicting hotel booking cancellations (`is_canceled`) at reservation time using a **strictly leakage-free** scikit-learn / LightGBM / XGBoost pipeline, calibrated probability thresholds, SHAP explainability, FastAPI inference service, and Streamlit risk dashboard.

> **Engineering Note (Academic-to-Production Refactor):** This project originated as an undergraduate Machine Learning thesis (`docs/report/hotel_booking_cancellation_thesis.pdf`). During portfolio refactoring, a full code audit uncovered post-outcome target leakage (`reservation_status_date` split into `res_year/month/day`) and fit-before-split preprocessing leakage in the original notebook. Both were systematically eliminated, boosting honest linear baseline performance while replacing inflated tree metrics with leakage-free benchmarks (`0.9100` ROC-AUC).

---

## 1. Business Problem & Dataset
Last-minute hotel cancellations cause direct revenue loss (unsold rooms) and suboptimal staffing/overbooking decisions.
- **Dataset:** Hotel Booking Demand (`119,390` raw bookings → **`87,396` deduplicated bookings**).
- **Class Imbalance:** `63,371` Not Canceled (`72.51%`) vs. `24,025` Canceled (`27.49%`).
- **Split:** Stratified 70/30 split (`61,177` train / `26,219` test, `random_state=42`).

![Exploratory Cancellation Overview](assets/eda_cancellation_rate.png)

---

## 2. Leakage-Free Pipeline & Methodology
1. **Strict Anti-Leakage Exclusions:** Removed `reservation_status`, `reservation_status_date`, `assigned_room_type`, and `arrival_date_year` prior to splitting.
2. **Train-Only Preprocessing (`sklearn.pipeline.Pipeline`):**
   - `RareCategoryGrouper`: caps high-cardinality `country` (top 15) and `agent` (top 20) using training frequencies only.
   - `ColumnTransformer`: median imputation + `StandardScaler` for numeric features; mode imputation + `OneHotEncoder(handle_unknown="ignore")` for categoricals.
3. **Imbalance Handling & Calibration:** Compared `scale_pos_weight` (`2.6378`), in-fold `SMOTE` (`imblearn.pipeline.Pipeline`), and out-of-fold (`cross_val_predict`) probability threshold tuning (`optimal_threshold = 0.58`).

---

## 3. Experimental Results (Test Set, n = 26,219)

| Model | CV ROC-AUC (5-fold) | Test ROC-AUC | Test PR-AUC | Accuracy | F1 (Macro) | Precision (`Canceled=1`) | Recall (`Canceled=1`) | F1 (`Canceled=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`LightGBM` (`thr=0.58`)** | **`0.9077 ± 0.0017`** | **`0.9100`** | `0.7965` | `0.8341` | **`0.8024`** | `0.6677` | `0.7891` | **`0.7233`** |
| `LightGBM` (`thr=0.50`) | `0.9077 ± 0.0017` | `0.9100` | `0.7965` | `0.8172` | `0.7908` | `0.6245` | `0.8402` | `0.7165` |
| `LightGBM + SMOTE` | `0.9070 ± 0.0017` | `0.9100` | **`0.7966`** | **`0.8419`** | `0.7987` | **`0.7235`** | `0.6881` | `0.7053` |
| `XGBoost` | `0.9053 ± 0.0016` | `0.9081` | `0.7929` | `0.8128` | `0.7871` | `0.6162` | `0.8463` | `0.7131` |
| `Random Forest` | `0.8968 ± 0.0019` | `0.8988` | `0.7685` | `0.7917` | `0.7676` | `0.5827` | **`0.8538`** | `0.6927` |
| `Decision Tree` | `0.8728 ± 0.0033` | `0.8759` | `0.7037` | `0.7644` | `0.7417` | `0.5458` | `0.8518` | `0.6653` |
| `Logistic Regression` | `0.8529 ± 0.0031` | `0.8540` | `0.6792` | `0.7632` | `0.7355` | `0.5474` | `0.7995` | `0.6499` |
| `Gaussian Naive Bayes` | `0.7643 ± 0.0034` | `0.7648` | `0.5534` | `0.7464` | `0.6801` | `0.5394` | `0.5297` | `0.5345` |

| ROC & Precision-Recall Curves | Best Model Confusion Matrix |
| :---: | :---: |
| ![ROC and PR Curves](assets/roc_auc_comparison.png) | ![Confusion Matrix](assets/confusion_matrix_best_model.png) |

---

## 4. Model Explainability (SHAP)
Top drivers of cancellation risk identified via `shap.TreeExplainer` on `LightGBM`:
1. `required_car_parking_spaces` (`mean |SHAP| = 0.9547`) — guests requesting parking almost never cancel.
2. `country_PRT` (`0.7900`) — domestic Portugal bookings exhibit higher cancellation rates.
3. `market_segment_Online TA` (`0.5555`) — OTA bookings show higher cancellation propensity than direct/corporate bookings.
4. `lead_time` (`0.4333`) & `total_of_special_requests` (`0.3998`) — longer lead times increase cancellation risk; special requests signal higher commitment.

![SHAP Summary Plot](assets/feature_importance_shap.png)

---

## 5. Project Structure
```text
hotel-booking-cancellation-ml/
├── app/                  # FastAPI service (api.py) & Streamlit UI (streamlit_app.py)
├── assets/               # Exported 300 DPI evaluation & SHAP visualizations
├── configs/              # YAML configuration (config.yaml)
├── data/                 # Raw & processed datasets (gitignored)
├── docs/                 # Architecture, data dictionary, experiment log, phase reports & thesis PDF
├── models/               # Saved LightGBM Pipeline (.joblib) & metadata JSON
├── notebooks/            # Clean modular notebooks (EDA, Leakage Audit, SHAP/Error Analysis)
├── scripts/              # Kaggle dataset download helper
├── src/                  # Production Python package (ingest, preprocess, features, train, evaluate, predict)
├── tests/                # Pytest unit & API contract tests
├── Dockerfile            # Containerized FastAPI serving image
└── requirements.txt
```

---

## 6. Quickstart
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Ensure dataset exists at data/raw/hotel_bookings.csv
python scripts/download_data.py

# 3. Train & evaluate full pipeline (Phase 2) + export assets & model artifact
python -m src.models.train --phase 2

# 4. Run tests
pytest -v

# 5. Launch FastAPI server or Streamlit dashboard
uvicorn app.api:app --host 0.0.0.0 --port 8000
streamlit run app/streamlit_app.py
```

