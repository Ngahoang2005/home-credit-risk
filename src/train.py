import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import ID_COL, N_FOLDS, SEED, TARGET_COL
from src.data import clean_application, load_table
from src.models import MODELS


def add_folds(df):
    """Thêm cột FOLD (0 đến 4), giữ tỉ lệ nhãn đều giữa các fold."""
    # Sắp theo mã đơn để thứ tự dòng luôn giống nhau
    df = df.sort_values(ID_COL).reset_index(drop=True)
    df["FOLD"] = -1

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, valid_idx) in enumerate(skf.split(df, df[TARGET_COL])):
        df.loc[valid_idx, "FOLD"] = fold
    return df


def load_train():
    """Đọc application_train, làm sạch, chia fold, đổi cột chữ thành kiểu category."""
    df = add_folds(clean_application(load_table("application_train")))
    for col in df.columns:
        if not is_numeric_dtype(df[col]):
            df[col] = df[col].astype("category")
    return df


def load_test(train):
    """Đọc application_test và xử lý giống hệt tập train. Bảng này không có cột TARGET."""
    df = clean_application(load_table("application_test"))
    for col in df.columns:
        if not is_numeric_dtype(df[col]):
            # Dùng danh sách giá trị của train, giá trị lạ chỉ có ở test thì để trống
            df[col] = pd.Categorical(df[col], categories=train[col].cat.categories)
    return df


def cross_validate(df, model_name, seed):
    """Train 5 lần, mỗi lần chấm trên fold chưa được học.

    Trả về: AUC từng fold, điểm dự đoán của mọi đơn, độ quan trọng của feature.
    """
    # SK_ID_CURR chỉ là mã, FOLD và TARGET thì không được cho mô hình thấy
    features = [c for c in df.columns if c not in (ID_COL, TARGET_COL, "FOLD")]
    scores = np.zeros(len(df))
    fold_aucs, importances = [], []

    for fold in range(N_FOLDS):
        train = df[df["FOLD"] != fold]
        valid = df[df["FOLD"] == fold]
        pred, model = MODELS[model_name](
            train[features], train[TARGET_COL], valid[features], seed)

        scores[valid.index] = pred
        fold_aucs.append(roc_auc_score(valid[TARGET_COL], pred))
        if model is not None:
            gain = model.booster_.feature_importance("gain")
            importances.append(pd.Series(gain, index=features))
        print(f"  fold {fold}: AUC {fold_aucs[-1]:.5f}", flush=True)

    importance = pd.concat(importances, axis=1).mean(axis=1) if importances else None
    return fold_aucs, scores, importance


if __name__ == "__main__":
    df = load_train()
    print(df.groupby("FOLD")[TARGET_COL].agg(["count", "mean"]))
