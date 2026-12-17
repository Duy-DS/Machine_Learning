# System Architecture

## 1. End-to-End ML Pipeline Architecture

```mermaid
flowchart LR
    A["Raw CSV (hotel_bookings.csv)"] --> B["Ingest & Schema Check (src/data/ingest.py)"]
    B --> C["Deterministic Clean + Row Features (src/data/preprocess.py)"]
    C --> D["Stratified Train/Test Split (70/30, seed=42)"]
    D --> E["Train-Only RareCategoryGrouper + ColumnTransformer (src/features/build_features.py)"]
    E --> F["Model Training & 5-Fold Stratified CV (src/models/train.py)"]
    F --> G["OOF Threshold Tuning + SHAP Explainability"]
    G --> H["Saved Artifact (models/best_model.joblib + model_metadata.json)"]
    H --> I["FastAPI Service (app/api.py) & Streamlit UI (app/streamlit_app.py)"]
```

## 2. Anti-Leakage Design Principles
1. **No post-outcome leakage:** `reservation_status` and `reservation_status_date` are dropped prior to splitting.
2. **No preprocessing leakage:** `RareCategoryGrouper`, `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` reside inside `sklearn.pipeline.Pipeline` and are fit exclusively on `X_train` (and inside each CV fold).
3. **No SMOTE leakage:** When resampling is tested, `SMOTE` is wrapped inside `imblearn.pipeline.Pipeline` so synthetic samples are generated only on training folds.
4. **Honest threshold calibration:** The probability decision threshold is tuned on training out-of-fold (`cross_val_predict`) probabilities, then evaluated once on the untouched test set.

