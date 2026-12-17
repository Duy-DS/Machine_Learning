# Báo cáo Giai đoạn 3: End-to-End Inference API, Dashboard, Docker & Testing

**Ngày thực hiện:** 2026-12-17  
**Phạm vi:** Hiện thực hóa phần kiến trúc phục vụ mô hình (từ mức đề xuất lý thuyết ở Chương 4 tiểu luận thành sản phẩm chạy được), kiểm thử tự động với `pytest`, đóng gói Docker và CI workflow.

---

## 1. Các thành phần đã xây dựng
1. **Inference Module (`src/models/predict.py`):**
   - Nạp `models/best_model.joblib` và `models/model_metadata.json`, áp dụng cùng hàm `clean_and_engineer(..., drop_duplicates=False)` để đảm bảo nhất quán tuyệt đối giữa training và serving.
   - Phân tầng rủi ro (`Low < 0.40`, `0.40 <= Medium < 0.70`, `High >= 0.70`) và áp dụng ngưỡng quyết định `0.58` đã hiệu chỉnh từ Phase 2.
   - Chuyển `n_jobs=1` khi suy luận từng request trong API để đảm bảo thread-safety trên Windows ASGI worker thread.
2. **FastAPI Service (`app/api.py`):**
   - `GET /health`: kiểm tra trạng thái service và model đã load (`LightGBM`).
   - `POST /predict`: validate dữ liệu đầu vào bằng Pydantic `BookingRequest`, trả về `cancellation_probability`, `will_cancel`, `decision_threshold`, `risk_tier`, `model_name`.
3. **Interactive Streamlit Demo (`app/streamlit_app.py`):**
   - Giao diện nhập thông tin đặt phòng và đề xuất hành động nghiệp vụ (yêu cầu đặt cọc, nhắc nhở trước check-in, điều chỉnh buffer overbooking).
4. **Containerization & CI (`Dockerfile`, `.github/workflows/ci.yml`):**
   - `Dockerfile` dựa trên `python:3.11-slim` cài `libgomp1` phục vụ LightGBM/XGBoost và chạy `uvicorn app.api:app`.
   - GitHub Actions workflow tự động cài dependency và chạy `pytest -v` khi push/PR.

---

## 2. Kết quả kiểm thử (`pytest -v`)
- **Lệnh chạy:** `pytest -v` trong `hotel-booking-cancellation-ml/`
- **Kết quả thực tế sau chỉnh sửa cuối:** **`5 passed, 2 warnings in 4.58s`**
  - `tests/test_api.py::test_health_endpoint` — PASSED
  - `tests/test_api.py::test_predict_endpoint_when_model_present` — PASSED (kiểm chứng trực tiếp với `models/best_model.joblib`)
  - `tests/test_pipeline.py::test_rare_category_grouper_only_learns_from_fit` — PASSED
  - `tests/test_pipeline.py::test_full_pipeline_fit_and_predict` — PASSED
  - `tests/test_preprocess.py::test_clean_and_engineer_removes_duplicates_and_leakage_columns` — PASSED
- **Kiểm tra cú pháp (`py_compile`):** Toàn bộ `app/streamlit_app.py`, `app/api.py`, `src/models/predict.py`, `src/models/train.py` biên dịch sạch với exit code `0`.
- **Ghi chú:** Chưa build Docker image local trong sandbox (không có Docker daemon chạy trong phiên kiểm thử); `Dockerfile` được cấu hình chuẩn sẵn sàng build khi chạy trên máy có Docker hoặc CI.

