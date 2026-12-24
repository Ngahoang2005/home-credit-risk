"""Tầng 1 trên từng dòng lịch sử: chấm điểm từng khoản vay cũ, rồi gộp điểm theo khách.

Mỗi khoản vay cũ mang nhãn TARGET của khách. Một mô hình LightGBM học xem khoản vay nào
hay đi cùng khách khó trả nợ, thay vì người làm phải tự chọn ngưỡng.
Ý tưởng từ lời giải hạng 17 (NoxMoon), nhưng ở đây fold luôn chia theo khách.
"""
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from src.config import ID_COL, SEED
from src.features_v2 import EXT
from src.nested import PAIRS, held_out

ROW_PARAMS = dict(objective="binary", n_estimators=400, learning_rate=0.04, num_leaves=31,
                  min_child_samples=300, subsample=0.8, subsample_freq=1, colsample_bytree=0.4,
                  reg_lambda=10.0, n_jobs=-1, verbose=-1, random_state=SEED)


def row_scores(rows, order_col, prefix, fold, target):
    """Trả về {cặp fold: bảng điểm đã gộp theo khách}.

    rows: mỗi dòng một khoản vay. order_col: cột thời gian, càng lớn càng mới.
    fold, target: Series có index là SK_ID_CURR.
    """
    rows = rows[rows[ID_COL].isin(fold.index)].sort_values([ID_COL, order_col]).reset_index(drop=True)
    X = rows.drop(columns=[c for c in (ID_COL, "SK_ID_PREV", "SK_ID_BUREAU") if c in rows])
    for col in X:
        if not is_numeric_dtype(X[col]):
            X[col] = X[col].astype("category")
    row_fold, y = rows[ID_COL].map(fold), rows[ID_COL].map(target)

    out, aucs = {}, []
    for p in PAIRS:
        start = time.time()
        hold = held_out(row_fold, p)
        fit = ~hold
        model = lgb.LGBMClassifier(**ROW_PARAMS).fit(X[fit], y[fit].astype(int))
        # Điểm log-odds, để trung bình không bị vài khoản điểm rất cao kéo lệch
        s = pd.DataFrame({ID_COL: rows.loc[hold, ID_COL], "S": model.predict(X[hold], raw_score=True),
                          "T": rows.loc[hold, order_col]})
        g = s.groupby(ID_COL)["S"]
        table = g.agg(["mean", "max", "min", "std", "last"])
        table["last3"] = g.tail(3).groupby(s[ID_COL]).mean()
        # Tổng odds: khách có nhiều khoản xấu bị cộng dồn
        table["sum_p"] = np.exp(s["S"]).groupby(s[ID_COL]).sum()
        out[p] = table.add_prefix(f"{prefix}_").astype("float32")

        known = table.index[fold.reindex(table.index) >= 0]
        aucs.append(roc_auc_score(target.reindex(known), table.loc[known, "mean"]))
        print(f"  {prefix} bỏ fold {p}: AUC của điểm trung bình {aucs[-1]:.4f} "
              f"({time.time() - start:.0f} giây)", flush=True)
    print(f"{prefix}: AUC đứng riêng {np.mean(aucs):.4f}", flush=True)
    return out


def neighbour_scores(app_all, fold, target, k=500):
    """Tỉ lệ vỡ nợ của 500 khách giống nhất, theo ba EXT_SOURCE và số kỳ trả (hạng 1 dùng).

    app_all: bảng chính của train và test, index là SK_ID_CURR.
    """
    Z = app_all[EXT].copy()
    Z["TERM"] = app_all["AMT_CREDIT"] / app_all["AMT_ANNUITY"]
    Z = (Z - Z.mean()) / Z.std()
    Z = Z.fillna(0).to_numpy()
    f, y = fold.reindex(app_all.index), target.reindex(app_all.index)
    out, aucs = {}, []
    for p in PAIRS:
        hold = held_out(f, p).to_numpy()
        pool_y = y[~hold].to_numpy()
        _, near = cKDTree(Z[~hold]).query(Z[hold], k=min(k, len(pool_y)), workers=-1)
        ids = app_all.index[hold]
        out[p] = pd.DataFrame({"KNN_500": pool_y[near].mean(axis=1),
                               "KNN_100": pool_y[near[:, :100]].mean(axis=1)}, index=ids).astype("float32")
        known = ids[f[hold] >= 0]
        aucs.append(roc_auc_score(target.reindex(known), out[p].loc[known, "KNN_500"]))
    print(f"KNN: AUC đứng riêng {np.mean(aucs):.4f}", flush=True)
    return out
