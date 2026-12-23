"""Gộp từng bảng phụ về đúng một dòng mỗi khách (SK_ID_CURR).

Mỗi bảng có một hàm riêng. Hàm nào cũng làm ba việc:
  1. đọc các cột cần dùng,
  2. tính vài cột mới ở mức từng dòng (ví dụ: trả trễ bao nhiêu ngày),
  3. gộp theo khách bằng mean / max / sum...

Không hàm nào dùng TARGET, nên gộp trước khi chia fold không làm rò rỉ nhãn.
"""
import numpy as np

from src.config import ID_COL
from src.data import load_table


def aggregate(df, aggs, prefix, key=ID_COL):
    """Gộp df theo key. Tên cột mới có dạng PREFIX_CỘT_PHÉPTÍNH, ví dụ INST_DAYS_LATE_MAX."""
    out = df.groupby(key).agg(aggs)
    out.columns = [f"{prefix}_{col}_{func}".upper() for col, func in out.columns]
    return out.astype("float32")


def safe_ratio(a, b):
    """a / b, nhưng để trống khi b = 0 thay vì ra vô cực."""
    return a / b.replace(0, np.nan)


def installments_features():
    """installments_payments: mỗi dòng là một lần trả tiền cho một kỳ trả góp."""
    df = load_table("installments_payments", usecols=[
        ID_COL, "SK_ID_PREV", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
        "AMT_INSTALMENT", "AMT_PAYMENT"])

    # Dương = trả trễ, âm = trả sớm
    delay = df["DAYS_ENTRY_PAYMENT"] - df["DAYS_INSTALMENT"]
    df["DAYS_LATE"] = delay.clip(lower=0)
    df["DAYS_EARLY"] = (-delay).clip(lower=0)
    df["IS_LATE"] = (delay > 0).astype("int8")
    # Một kỳ có thể trả làm nhiều lần, nên tỉ lệ < 1 chưa chắc là trả thiếu
    df["PAID_RATIO"] = safe_ratio(df["AMT_PAYMENT"], df["AMT_INSTALMENT"])

    out = aggregate(df, {
        "SK_ID_PREV": ["nunique", "size"],
        "DAYS_LATE": ["mean", "max", "sum"],
        "DAYS_EARLY": ["mean", "max"],
        "IS_LATE": ["mean", "sum"],
        "PAID_RATIO": ["mean", "min"],
        "AMT_INSTALMENT": ["mean", "max", "sum"],
        "AMT_PAYMENT": ["mean", "min", "sum"],
        "DAYS_INSTALMENT": ["min", "max"],
    }, "INST")

    # Riêng 365 ngày gần nhất: hành vi mới thường nói nhiều hơn hành vi cũ
    recent = df[df["DAYS_INSTALMENT"] >= -365]
    out_recent = aggregate(recent, {
        "DAYS_LATE": ["mean", "max"],
        "IS_LATE": ["mean", "sum"],
        "PAID_RATIO": ["mean"],
    }, "INST_1Y")
    return out.join(out_recent)


def previous_features():
    """previous_application: mỗi dòng là một đơn vay trước đây tại Home Credit."""
    df = load_table("previous_application", usecols=[
        ID_COL, "NAME_CONTRACT_STATUS", "NAME_CONTRACT_TYPE", "AMT_ANNUITY",
        "AMT_APPLICATION", "AMT_CREDIT", "AMT_DOWN_PAYMENT", "CNT_PAYMENT",
        "DAYS_DECISION"])

    status = df["NAME_CONTRACT_STATUS"]
    df["IS_APPROVED"] = (status == "Approved").astype("int8")
    df["IS_REFUSED"] = (status == "Refused").astype("int8")
    df["IS_CASH"] = (df["NAME_CONTRACT_TYPE"] == "Cash loans").astype("int8")
    df["IS_REVOLVING"] = (df["NAME_CONTRACT_TYPE"] == "Revolving loans").astype("int8")
    # Xin vay nhiều hơn số được duyệt thì tỉ lệ này lớn hơn 1
    df["ASK_CREDIT_RATIO"] = safe_ratio(df["AMT_APPLICATION"], df["AMT_CREDIT"])

    out = aggregate(df, {
        "DAYS_DECISION": ["size", "mean", "min", "max"],
        "IS_APPROVED": ["mean", "sum"],
        "IS_REFUSED": ["mean", "sum"],
        "IS_CASH": ["mean"],
        "IS_REVOLVING": ["mean"],
        "ASK_CREDIT_RATIO": ["mean", "max"],
        "AMT_ANNUITY": ["mean", "max"],
        "AMT_CREDIT": ["mean", "max", "sum"],
        "AMT_DOWN_PAYMENT": ["mean", "max"],
        "CNT_PAYMENT": ["mean", "max"],
    }, "PREV")

    # Đơn trước gần nhất có bị từ chối không
    last = df.sort_values("DAYS_DECISION").groupby(ID_COL)["IS_REFUSED"].last()
    out["PREV_LAST_IS_REFUSED"] = last.astype("float32")
    return out


def pos_features():
    """POS_CASH_balance: mỗi dòng là tình trạng một khoản vay trong một tháng."""
    df = load_table("POS_CASH_balance", usecols=[
        ID_COL, "SK_ID_PREV", "MONTHS_BALANCE", "CNT_INSTALMENT",
        "CNT_INSTALMENT_FUTURE", "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF"])

    df["IS_COMPLETED"] = (df["NAME_CONTRACT_STATUS"] == "Completed").astype("int8")
    df["HAS_DPD"] = (df["SK_DPD"] > 0).astype("int8")   # DPD = số ngày quá hạn

    out = aggregate(df, {
        "SK_ID_PREV": ["nunique", "size"],
        "MONTHS_BALANCE": ["min", "max"],
        "CNT_INSTALMENT": ["mean", "max"],
        "CNT_INSTALMENT_FUTURE": ["mean", "max"],
        "IS_COMPLETED": ["mean", "sum"],
        "HAS_DPD": ["mean", "sum"],
        "SK_DPD": ["mean", "max"],
        "SK_DPD_DEF": ["mean", "max"],
    }, "POS")

    recent = df[df["MONTHS_BALANCE"] >= -12]
    out_recent = aggregate(recent, {
        "HAS_DPD": ["mean"],
        "SK_DPD_DEF": ["mean", "max"],
    }, "POS_1Y")
    return out.join(out_recent)


def bureau_balance_features():
    """bureau_balance: gộp theo KHOẢN VAY (SK_ID_BUREAU), chưa phải theo khách."""
    df = load_table("bureau_balance")
    # STATUS: 0 = đúng hạn, 1..5 = trễ ngày càng nặng, C = đã đóng, X = không rõ
    levels = {"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "C": 0}   # X thành ô trống
    df["LATE_LEVEL"] = df["STATUS"].map(levels).astype("float32")
    df["IS_LATE"] = (df["LATE_LEVEL"] > 0).astype("int8")
    return aggregate(df, {
        "MONTHS_BALANCE": ["size"],
        "LATE_LEVEL": ["mean", "max"],
        "IS_LATE": ["mean"],
    }, "BB", key="SK_ID_BUREAU")


def bureau_features():
    """bureau: mỗi dòng là một khoản vay ở tổ chức khác. Ghép luôn bureau_balance vào."""
    df = load_table("bureau", usecols=[
        ID_COL, "SK_ID_BUREAU", "CREDIT_ACTIVE", "CREDIT_TYPE", "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE", "DAYS_CREDIT_ENDDATE", "AMT_CREDIT_MAX_OVERDUE",
        "CNT_CREDIT_PROLONG", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT",
        "AMT_CREDIT_SUM_OVERDUE"])

    df["IS_ACTIVE"] = (df["CREDIT_ACTIVE"] == "Active").astype("int8")
    df["DEBT_RATIO"] = safe_ratio(df["AMT_CREDIT_SUM_DEBT"], df["AMT_CREDIT_SUM"])
    df = df.merge(bureau_balance_features(), how="left",
                  left_on="SK_ID_BUREAU", right_index=True)

    out = aggregate(df, {
        "DAYS_CREDIT": ["size", "mean", "min", "max"],
        "IS_ACTIVE": ["mean", "sum"],
        "CREDIT_TYPE": ["nunique"],
        "CREDIT_DAY_OVERDUE": ["mean", "max"],
        "DAYS_CREDIT_ENDDATE": ["mean", "max"],
        "AMT_CREDIT_MAX_OVERDUE": ["mean", "max"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "AMT_CREDIT_SUM": ["mean", "max", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["mean", "max", "sum"],
        "AMT_CREDIT_SUM_OVERDUE": ["sum"],
        "DEBT_RATIO": ["mean", "max"],
        "BB_MONTHS_BALANCE_SIZE": ["mean", "sum"],
        "BB_LATE_LEVEL_MEAN": ["mean"],
        "BB_LATE_LEVEL_MAX": ["max"],
        "BB_IS_LATE_MEAN": ["mean", "max"],
    }, "BUREAU")

    active = df[df["IS_ACTIVE"] == 1]
    out_active = aggregate(active, {
        "DAYS_CREDIT": ["mean", "max"],
        "AMT_CREDIT_SUM": ["sum"],
        "AMT_CREDIT_SUM_DEBT": ["sum"],
        "DEBT_RATIO": ["mean"],
    }, "BUREAU_ACTIVE")
    return out.join(out_active)


def credit_card_features():
    """credit_card_balance: mỗi dòng là tình trạng một thẻ trong một tháng."""
    df = load_table("credit_card_balance", usecols=[
        ID_COL, "SK_ID_PREV", "MONTHS_BALANCE", "AMT_BALANCE",
        "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_ATM_CURRENT",
        "AMT_DRAWINGS_CURRENT", "AMT_PAYMENT_TOTAL_CURRENT", "SK_DPD", "SK_DPD_DEF"])

    # Đang dùng bao nhiêu phần hạn mức thẻ
    df["LIMIT_USED"] = safe_ratio(df["AMT_BALANCE"], df["AMT_CREDIT_LIMIT_ACTUAL"])

    out = aggregate(df, {
        "SK_ID_PREV": ["nunique", "size"],
        "MONTHS_BALANCE": ["min"],
        "AMT_BALANCE": ["mean", "max"],
        "AMT_CREDIT_LIMIT_ACTUAL": ["mean", "max"],
        "LIMIT_USED": ["mean", "max"],
        "AMT_DRAWINGS_ATM_CURRENT": ["mean", "max"],
        "AMT_DRAWINGS_CURRENT": ["mean", "max"],
        "AMT_PAYMENT_TOTAL_CURRENT": ["mean"],
        "SK_DPD": ["mean", "max"],
        "SK_DPD_DEF": ["mean", "max"],
    }, "CC")

    recent = df[df["MONTHS_BALANCE"] >= -12]
    out_recent = aggregate(recent, {
        "LIMIT_USED": ["mean", "max"],
        "AMT_DRAWINGS_ATM_CURRENT": ["mean"],
    }, "CC_1Y")
    return out.join(out_recent)


# Tên ngắn của từng bảng và hàm tạo feature tương ứng
FEATURE_BUILDERS = {
    "installments": installments_features,
    "previous": previous_features,
    "pos": pos_features,
    "bureau": bureau_features,
    "credit_card": credit_card_features,
}


def add_table(df, table_features):
    """Ghép feature của một bảng phụ vào bảng đơn vay. Khách không có lịch sử thì để trống."""
    n_rows = len(df)
    df = df.merge(table_features, how="left", left_on=ID_COL, right_index=True)
    assert len(df) == n_rows, "Ghép bảng làm thay đổi số dòng"
    return df
