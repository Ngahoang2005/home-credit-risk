"""Ghép điểm của nhiều mô hình, ví dụ LightGBM và mạng nơ-ron.

    python -m src.blend pred_row pred_net_fusion

Đổi điểm mỗi mô hình thành thứ hạng trong từng fold rồi lấy trung bình có trọng số. Trọng số
cho fold k chỉ được chọn trên 4 fold còn lại, nên AUC đo được không bị chọn lọc theo valid.
"""
import os
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import ID_COL, N_FOLDS, OUTPUT_DIR, TARGET_COL
from src.data import load_table


def load_scores(names):
    """Đọc pred_*.csv trong outputs/ hoặc SEQ_DIR, đổi thành thứ hạng trong từng fold."""
    out = None
    for name in names:
        found = [p for d in (OUTPUT_DIR, Path(os.environ.get("SEQ_DIR", OUTPUT_DIR))) for p in d.rglob(f"{name}.csv")]
        if not found:
            raise FileNotFoundError(f"Không thấy {name}.csv")
        df = pd.read_csv(found[0]).set_index(ID_COL)
        rank = df.groupby("FOLD")["SCORE"].rank(pct=True).rename(name)
        out = pd.concat([df["FOLD"], rank], axis=1) if out is None else out.join(rank)
    return out


def best_weights(y, S, grid):
    """Bộ trọng số có AUC trung bình theo fold cao nhất."""
    return max(grid, key=lambda w: np.mean([roc_auc_score(y[k], S[k] @ w) for k in y]))


def main(names):
    df = load_scores(names)
    target = load_table("application_train", usecols=[ID_COL, TARGET_COL]).set_index(ID_COL)[TARGET_COL]
    train, test = df[df["FOLD"] >= 0], df[df["FOLD"] < 0]
    y = {k: target.reindex(train.index[train["FOLD"] == k]).to_numpy() for k in range(N_FOLDS)}
    S = {k: train.loc[train["FOLD"] == k, names].to_numpy() for k in range(N_FOLDS)}
    steps = np.arange(0, 1.01, 0.1)
    grid = [np.array(w) for w in product(steps, repeat=len(names)) if abs(sum(w) - 1) < 1e-9]

    rows = {n: [roc_auc_score(y[k], S[k][:, i]) for k in S] for i, n in enumerate(names)}
    rows["trung bình đều"] = [roc_auc_score(y[k], S[k].mean(1)) for k in S]
    chosen = {k: best_weights({j: y[j] for j in y if j != k}, S, grid) for k in S}
    rows["trọng số chọn ở 4 fold kia"] = [roc_auc_score(y[k], S[k] @ chosen[k]) for k in S]
    table = pd.DataFrame(rows).T.rename(columns=lambda k: f"fold{k}")
    table["mean"] = table.mean(axis=1)
    print(table.round(5).to_string())
    print("Trọng số từng fold:", {k: w.round(1).tolist() for k, w in chosen.items()})
    table.to_csv(OUTPUT_DIR / "blend.csv", index_label="model")
    weight = np.mean(list(chosen.values()), axis=0)
    pd.DataFrame({ID_COL: test.index, TARGET_COL: test[names].to_numpy() @ weight}
                 ).to_csv(OUTPUT_DIR / "submission_blend.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
