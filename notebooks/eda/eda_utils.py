import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TRONG = float("nan")


def lam_sach(df):
    """Sửa các giá trị sai theo sổ lỗi ở bước 2 và 4, dùng chung cho train và test."""
    df = df.copy()
    df["KHONG_DI_LAM"] = df["DAYS_EMPLOYED"] == 365243
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, TRONG)
    df["TUOI_XE_LA"] = df["OWN_CAR_AGE"].isin([64, 65])
    df["OWN_CAR_AGE"] = df["OWN_CAR_AGE"].mask(df["TUOI_XE_LA"])
    df["AMT_INCOME_TOTAL"] = df["AMT_INCOME_TOTAL"].replace(117000000, TRONG)
    df["AMT_REQ_CREDIT_BUREAU_QRT"] = df["AMT_REQ_CREDIT_BUREAU_QRT"].replace(261, TRONG)
    for cot in ["OBS_30_CNT_SOCIAL_CIRCLE", "OBS_60_CNT_SOCIAL_CIRCLE"]:
        df[cot] = df[cot].mask(df[cot] > 100)
    df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", None)
    df["NAME_FAMILY_STATUS"] = df["NAME_FAMILY_STATUS"].replace("Unknown", None)
    df["REGION_RATING_CLIENT_W_CITY"] = df["REGION_RATING_CLIENT_W_CITY"].replace(-1, TRONG)
    return df


def viet_so(v):
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.2f}".replace("-0.00", "0.00")


def ti_le_theo_nhom(df, cot, so_nhom=10):
    """Chia khách hàng thành các nhóm, tính % khó trả nợ của từng nhóm. Ô trống là một nhóm riêng."""
    x = df[cot]
    if pd.api.types.is_numeric_dtype(x) and x.nunique() > so_nhom:
        x = pd.qcut(x, so_nhom, duplicates="drop")
    bang = df.groupby(x, dropna=False, observed=True)["TARGET"].agg(["size", "mean"])
    ten = []
    for i in bang.index:
        if pd.isna(i):
            ten.append("(để trống)")
        elif isinstance(i, pd.Interval):
            ten.append(f"{viet_so(i.left)} đến {viet_so(i.right)}")
        else:
            ten.append(str(i))
    sai_so = 1.96 * np.sqrt(bang["mean"] * (1 - bang["mean"]) / bang["size"])
    return pd.DataFrame({
        "số khách hàng": bang["size"].values,
        "% khó trả nợ": bang["mean"].values * 100,
        "sai số": sai_so.values * 100,
    }, index=ten)


def auc_tung_fold(df, cot):
    """Điểm AUC của riêng một cột số, tính trong từng phần (FOLD)."""
    co = df[[cot, "TARGET", "FOLD"]].dropna()
    return pd.Series({f: roc_auc_score(g["TARGET"], g[cot]) for f, g in co.groupby("FOLD")})
def psi(train, test, so_nhom=10):
    """Đo train và test lệch nhau bao nhiêu ở một cột. Ô trống là một nhóm riêng."""
    if pd.api.types.is_numeric_dtype(train):
        train, test = train.astype("float32"), test.astype("float32")
        if train.nunique() > so_nhom:
            moc = np.unique(train.quantile(np.linspace(0, 1, so_nhom + 1)))
            moc = np.concatenate([[-np.inf], moc[:-1], [np.inf]])
            train, test = pd.cut(train, moc), pd.cut(test, moc)
    p = train.astype("string").fillna("(để trống)").value_counts(normalize=True)
    q = test.astype("string").fillna("(để trống)").value_counts(normalize=True)
    p, q = p.align(q, fill_value=0)
    p, q = p.clip(lower=1e-4), q.clip(lower=1e-4)
    return float(((q - p) * np.log(q / p)).sum())