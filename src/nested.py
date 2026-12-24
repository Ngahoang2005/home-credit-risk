"""Đưa điểm của mô hình tầng 1 vào LightGBM mà không làm lộ nhãn.

Mô hình tầng 1 học từ TARGET. Nếu đơn train ở tầng 2 được chấm bởi mô hình tầng 1 đã thấy
nhãn của fold valid, AUC valid sẽ cao giả. Cách tránh: với mỗi CẶP fold {a, b}, dạy một mô
hình tầng 1 trên 3 fold còn lại, rồi chấm điểm cho a và b. Có 10 cặp nên có 10 mô hình.

Khi tầng 2 lấy fold k làm valid:
  - đơn train ở fold j dùng điểm của mô hình {j, k}: không thấy nhãn của j, cũng không thấy k
  - đơn valid ở fold k dùng điểm của các mô hình {j, k}, mỗi j cho một dự đoán rồi lấy trung bình
Mọi điểm tầng 1 vì vậy đều đến từ mô hình học trên đúng 3 fold, nên train và valid cùng kiểu.
"""
from itertools import combinations

import pandas as pd

from src.config import N_FOLDS

TEST = -1   # số fold gán cho đơn của tập test
PAIRS = list(combinations(range(N_FOLDS), 2))


def pair(a, b):
    return (a, b) if a < b else (b, a)


def held_out(fold, p):
    """Đơn mà mô hình của cặp p được phép chấm điểm: hai fold trong cặp và tập test."""
    return fold.isin([*p, TEST])


def train_columns(scores, fold, k):
    """Cột tầng 1 cho mọi đơn train khi fold k là valid. scores: {cặp: bảng theo khách}."""
    parts = []
    for j in range(N_FOLDS):
        if j != k:
            parts.append(scores[pair(j, k)].reindex(fold.index[fold == j]))
    return pd.concat(parts)


def valid_versions(scores, ids, k):
    """Bốn phiên bản cột tầng 1 cho các đơn valid (hoặc test) khi fold k là valid."""
    return [scores[pair(j, k)].reindex(ids) for j in range(N_FOLDS) if j != k]
