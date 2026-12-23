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

## Các file

| File | Việc |
|---|---|
| `src/config.py` | đường dẫn, seed, số fold |
| `src/data.py` | đọc và làm sạch bảng |
| `src/features.py` | gộp từng bảng phụ về một dòng mỗi khách |
| `src/models.py` | logistic regression và LightGBM |
| `src/train.py` | chia fold, train và tính AUC |
| `src/run_baselines.py` | danh sách thí nghiệm, chạy và ghi kết quả |
