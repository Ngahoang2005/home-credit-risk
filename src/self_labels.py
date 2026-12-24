"""Học từ các khoản vay CŨ rồi áp dụng cho khoản đang xin. Không dùng TARGET.

rate_features: khoản đang xin không ghi số kỳ trả và lãi suất. Học số kỳ từ các khoản vay
    tiền mặt cũ, đoán cho khoản mới, rồi giải ra lãi suất mỗi tháng.
late_features: tự gắn nhãn "có trả trễ không" cho từng khoản cũ, học từ hồ sơ khách và điều
    khoản vay, rồi hỏi mô hình: với khoản đang xin, khách này có trả trễ không?
    Ý tưởng từ lời giải hạng 27 (nyanp), sửa hai điểm: chia fold theo khách, và lùi tuổi,
    thâm niên về đúng thời điểm vay khoản cũ.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import roc_auc_score

from src.config import ID_COL, SEED
from src.features_v2 import EXT

PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.5, n_jobs=-1, verbose=-1, random_state=SEED)
TERMS = ["AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "NAME_CONTRACT_TYPE"]


def monthly_rate(credit, annuity, n):
    """Lãi suất mỗi tháng r sao cho credit = annuity * (1 - (1 + r)^-n) / r, tìm bằng chia đôi."""
    credit, annuity, n = (np.asarray(v, float) for v in (credit, annuity, n))
    low, high = np.full(len(n), 1e-6), np.full(len(n), 0.5)
    for _ in range(40):
        mid = (low + high) / 2
        too_low = annuity * (1 - (1 + mid) ** -n) / mid > credit   # giá trị còn quá lớn, cần r cao hơn
        low, high = np.where(too_low, mid, low), np.where(too_low, high, mid)
    ok = (annuity * n > credit) & (credit > 0) & (n > 0)   # trả tổng cộng ít hơn số vay thì không có lãi
    return np.where(ok, low, np.nan)


def term_inputs(df):
    out = pd.DataFrame({"CREDIT": df["AMT_CREDIT"], "ANNUITY": df["AMT_ANNUITY"],
                        "TERM": df["AMT_CREDIT"] / df["AMT_ANNUITY"].replace(0, np.nan),
                        "GOODS": df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"].replace(0, np.nan)})
    return out.astype("float64")


def rate_features(app, loans):
    """app: bảng chính của train và test. Trả về bảng cùng index với app."""
    old = loans[(loans["NAME_CONTRACT_STATUS"] == "Approved") & (loans["CNT_PAYMENT"] > 0)
                & loans["AMT_ANNUITY"].gt(0) & loans["AMT_CREDIT"].gt(0)]
    cash = old[old["NAME_CONTRACT_TYPE"] == "Cash loans"]
    model = lgb.LGBMRegressor(**PARAMS).fit(term_inputs(cash), cash["CNT_PAYMENT"])
    is_cash = (app["NAME_CONTRACT_TYPE"].astype(str) == "Cash loans").to_numpy()
    n = np.where(is_cash, model.predict(term_inputs(app)), np.nan)

    out = pd.DataFrame(index=app.index)
    out["R_N_PAYMENTS"] = n
    out["R_RATE"] = monthly_rate(app["AMT_CREDIT"], app["AMT_ANNUITY"], n)
    # Lãi thật tính trên giá hàng: phần vay thêm so với giá hàng thường là phí, bảo hiểm
    out["R_RATE_GOODS"] = monthly_rate(app["AMT_GOODS_PRICE"], app["AMT_ANNUITY"], n)
    out["R_TOTAL_COST"] = n * app["AMT_ANNUITY"] / app["AMT_CREDIT"]

    rate = pd.Series(monthly_rate(old["AMT_CREDIT"], old["AMT_ANNUITY"], old["CNT_PAYMENT"]))
    g = pd.DataFrame({ID_COL: old[ID_COL].to_numpy(), "DAY": old["DAYS_DECISION"].to_numpy(), "R": rate}
                     ).sort_values([ID_COL, "DAY"]).groupby(ID_COL)["R"]
    past = g.agg(["mean", "max", "last"]).add_prefix("R_OLD_")
    out = app[[ID_COL]].join(out).join(past, on=ID_COL).drop(columns=ID_COL)
    out["R_VS_OLD"] = out["R_RATE"] - out["R_OLD_mean"]
    return out.replace([np.inf, -np.inf], np.nan).astype("float32")


def late_features(app, loans, inst, target=None):
    """Điểm "sẽ trả trễ" của khoản đang xin, với hai cách gắn nhãn."""
    first = inst[inst["NUM_INSTALMENT_NUMBER"] <= 6]
    labels = pd.DataFrame({
        "LATE_ANY": inst.groupby("SK_ID_PREV")["DAYS_LATE"].max() >= 3,
        "LATE_FIRST": first.groupby("SK_ID_PREV")["DAYS_LATE"].max() >= 10})
    old = loans.loc[loans["NAME_CONTRACT_STATUS"] == "Approved",
                    [ID_COL, "SK_ID_PREV", "DAYS_DECISION", *TERMS]]
    old = old.merge(labels, left_on="SK_ID_PREV", right_index=True).reset_index(drop=True)

    person = [c for c in app if c not in (ID_COL, "TARGET", "FOLD", *TERMS) and not c.startswith("FLAG_DOCUMENT_")]
    rows = old.merge(app[[ID_COL, *person]], on=ID_COL, how="inner")
    days = [c for c in ("DAYS_BIRTH", "DAYS_EMPLOYED", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH",
                        "DAYS_LAST_PHONE_CHANGE") if c in rows]
    for col in days:   # tuổi, thâm niên tại lúc vay khoản cũ. Số dương nghĩa là lúc đó chưa có
        moved = rows[col] - rows["DAYS_DECISION"]
        rows[col] = moved.where(moved <= 0)

    def inputs(df):
        X = df[person + TERMS].copy()
        X["TERM"] = X["AMT_CREDIT"] / X["AMT_ANNUITY"].replace(0, np.nan)
        X["EXT_MEAN"] = X[EXT].mean(axis=1)
        X["ANNUITY_INCOME"] = X["AMT_ANNUITY"] / X["AMT_INCOME_TOTAL"]
        X["NAME_CONTRACT_TYPE"] = pd.Categorical(
            X["NAME_CONTRACT_TYPE"].astype(object), categories=["Cash loans", "Consumer loans", "Revolving loans"])
        return X

    X_old, X_new = inputs(rows), inputs(app)
    assert all(is_numeric_dtype(X_old[c]) or X_old[c].dtype == X_new[c].dtype for c in X_old)
    out = pd.DataFrame(index=app.index)
    # Khách nào được chấm bởi mô hình chưa thấy các khoản cũ của chính khách đó
    part = app[ID_COL].to_numpy() * 2654435761 % 2**32 % 5
    row_part = rows[ID_COL].to_numpy() * 2654435761 % 2**32 % 5
    for name in labels:
        score, y = np.zeros(len(app)), rows[name].astype(int).to_numpy()
        inner = np.zeros(len(rows))
        for k in range(5):
            model = lgb.LGBMClassifier(objective="binary", **PARAMS).fit(X_old[row_part != k], y[row_part != k])
            score[part == k] = model.predict(X_new[part == k], raw_score=True)
            inner[row_part == k] = model.predict(X_old[row_part == k], raw_score=True)
        out[f"P_{name}"] = score
        note = ""
        if target is not None:
            known = app[ID_COL].isin(target.index).to_numpy()
            note = f", AUC với TARGET {roc_auc_score(target.reindex(app.loc[known, ID_COL]), score[known]):.4f}"
        print(f"{name}: {y.mean():.1%} khoản cũ có nhãn 1, AUC trên khoản cũ {roc_auc_score(y, inner):.4f}{note}",
              flush=True)
    return out.astype("float32")
