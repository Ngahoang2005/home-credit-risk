# home-credit-risk

Dự đoán rủi ro vỡ nợ trên bộ dữ liệu [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) của Kaggle. Metric là ROC AUC, đo bằng 5 fold cố định.

## Chạy lại các baseline

Trên máy, với các file CSV đặt trong `data/`:

```
pip install -r requirements.txt
python -m src.run_baselines
```

Trên Kaggle: mở `notebooks/kaggle_run.ipynb`, thêm data của cuộc thi, bật Internet, rồi chọn Save & Run All.

Kết quả ghi vào `outputs/results.csv` (từng lần chạy) và `outputs/summary.csv` (gộp các seed).

## Kết quả baseline

Đo trên Kaggle ngày 24/12/2026, 5 fold, 3 seed cho LightGBM. Số đầy đủ ở `results/`, chép từ log Kaggle nên AUC từng fold làm tròn 5 chữ số.

| Thí nghiệm | AUC trung bình | Độ lệch giữa các fold | Độ lệch giữa các seed |
|---|---|---|---|
| `logistic_app` | 0.7486 | 0.0040 | chạy 1 seed |
| `lgbm_app` | 0.7590 | 0.0043 | 0.0005 |
| `lgbm_1_inst` | 0.7725 | 0.0027 | 0.0001 |
| `lgbm_2_prev` | 0.7782 | 0.0030 | 0.0001 |
| `lgbm_3_pos` | 0.7796 | 0.0028 | 0.0001 |
| `lgbm_4_bureau` | 0.7867 | 0.0028 | 0.0002 |
| `lgbm_5_card` | 0.7882 | 0.0028 | 0.0004 |
| `lgbm_only_prev` | 0.7689 | 0.0042 | 0.0001 |
| `lgbm_only_pos` | 0.7690 | 0.0038 | 0.0002 |
| `lgbm_only_bureau` | 0.7699 | 0.0042 | 0.0003 |
| `lgbm_only_card` | 0.7644 | 0.0041 | 0.0002 |

### Điểm trên tập test

Kaggle chấm ngày 24/12/2026 (nộp sau hạn). Mỗi điểm test là trung bình của các mô hình ở 5 fold, LightGBM thêm 3 seed. Số ở `results/test_scores.csv`.

| Thí nghiệm | AUC valid | AUC test (private) | AUC test (public) |
|---|---|---|---|
| `logistic_app` | 0.7486 | 0.7367 | 0.7407 |
| `lgbm_app` | 0.7590 | 0.7473 | 0.7490 |
| `lgbm_5_card` | 0.7882 | 0.7850 | 0.7885 |

## Các file

| File | Việc |
|---|---|
| `src/config.py` | đường dẫn, seed, số fold |
| `src/data.py` | đọc và làm sạch bảng |
| `src/features.py` | gộp từng bảng phụ về một dòng mỗi khách |
| `src/models.py` | logistic regression và LightGBM |
| `src/train.py` | chia fold, train và tính AUC |
| `src/run_baselines.py` | danh sách thí nghiệm, chạy và ghi kết quả |
| `src/predict_test.py` | dự đoán tập test và tạo file nộp cho Kaggle |
