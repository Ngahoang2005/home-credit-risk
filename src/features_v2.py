"""Feature vòng 1: tỉ lệ, trả góp tính theo kỳ, nhiều cửa sổ thời gian, thống kê theo từng khoản vay.

Không hàm nào dùng TARGET, nên tính một lần cho mọi fold không làm lộ nhãn.
Mọi hàm trả về bảng có index là SK_ID_CURR, trừ khi ghi khác.
"""
import numpy as np
import pandas as pd

from src.config import ID_COL
from src.data import load_table
from src.features import aggregate, bureau_balance_features, safe_ratio

EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


# ---------------------------------------------------------------- ba nhóm đã thử ở error_analysis


def ratio_features(app):
    """Nhóm 1: các tỉ lệ đơn giản từ bảng chính mà baseline chưa có."""
    out = pd.DataFrame(index=app.index)
    out["X_CREDIT_ANNUITY"] = safe_ratio(app["AMT_CREDIT"], app["AMT_ANNUITY"])
    out["X_CREDIT_GOODS"] = safe_ratio(app["AMT_CREDIT"], app["AMT_GOODS_PRICE"])
    out["X_ANNUITY_INCOME"] = safe_ratio(app["AMT_ANNUITY"], app["AMT_INCOME_TOTAL"])
    out["X_CREDIT_INCOME"] = safe_ratio(app["AMT_CREDIT"], app["AMT_INCOME_TOTAL"])
    out["X_EMPLOYED_AGE"] = safe_ratio(app["DAYS_EMPLOYED"], app["DAYS_BIRTH"])
    ext = app[EXT]
    out["X_EXT_MEAN"] = ext.mean(axis=1)
    out["X_EXT_MIN"] = ext.min(axis=1)
    out["X_EXT_MAX"] = ext.max(axis=1)
    out["X_EXT_STD"] = ext.std(axis=1)
    out["X_EXT_PROD"] = ext.prod(axis=1, skipna=False)
    return out.astype("float32")


def load_instalments():
    """Gộp các lần trả của cùng một kỳ thành một dòng.

    Bảng gốc có một dòng cho mỗi LẦN trả. Khách trả một kỳ làm hai lần sẽ có hai
    dòng, dòng nào cũng trông như trả thiếu. Ở đây một dòng = một KỲ.
    """
    keys = ["SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"]
    df = load_table("installments_payments", usecols=keys + [
        ID_COL, "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"])
    df["DAYS_LATE"] = (df["DAYS_ENTRY_PAYMENT"] - df["DAYS_INSTALMENT"]).clip(lower=0)
    df["LATE_MONEY"] = df["DAYS_LATE"] * df["AMT_PAYMENT"]
    df["LINE_RATIO"] = safe_ratio(df["AMT_PAYMENT"], df["AMT_INSTALMENT"])

    inst = df.groupby(keys, sort=False).agg(
        **{ID_COL: (ID_COL, "first")},
        DUE=("DAYS_INSTALMENT", "first"),
        AMT_INSTALMENT=("AMT_INSTALMENT", "first"),
        N_AMOUNTS=("AMT_INSTALMENT", "nunique"),
        AMT_PAYMENT=("AMT_PAYMENT", "sum"),
        DAYS_LATE=("DAYS_LATE", "max"),
        LATE_MONEY=("LATE_MONEY", "sum"),
        LINE_RATIO_MIN=("LINE_RATIO", "min"),
        N_PAYMENTS=("DAYS_INSTALMENT", "size"),
    ).reset_index()
    inst["PAID_RATIO"] = safe_ratio(inst["AMT_PAYMENT"], inst["AMT_INSTALMENT"])
    inst["IS_LATE"] = (inst["DAYS_LATE"] > 0).astype("int8")
    inst["IS_UNDERPAID"] = (inst["PAID_RATIO"] < 0.999).astype("int8")
    # Số ngày trễ tính theo phần tiền bị trễ: trễ 10 ngày cho 1% kỳ trả thì gần như bằng 0
    inst["LATE_WEIGHTED"] = safe_ratio(inst["LATE_MONEY"], inst["AMT_INSTALMENT"])
    return inst


def fixed_inst_features(inst):
    """Nhóm 2: vẫn các ý của baseline, nhưng tính theo kỳ thay vì theo lần trả."""
    out = inst.groupby(ID_COL).agg(
        F_PAID_RATIO_MEAN=("PAID_RATIO", "mean"),
        F_PAID_RATIO_MIN=("PAID_RATIO", "min"),
        F_UNDERPAID_MEAN=("IS_UNDERPAID", "mean"),
        F_UNDERPAID_SUM=("IS_UNDERPAID", "sum"),
        F_LATE_WEIGHTED_MEAN=("LATE_WEIGHTED", "mean"),
        F_LATE_WEIGHTED_MAX=("LATE_WEIGHTED", "max"),
        F_SPLIT_MEAN=("N_PAYMENTS", lambda s: (s > 1).mean()),
    )
    return out.astype("float32")


def time_inst_features(inst):
    """Nhóm 3: hành vi thay đổi theo thời gian, thứ mà mean/max cả lịch sử làm mất."""
    parts = []
    for days in (90, 180, 365, 730):
        g = inst[inst["DUE"] >= -days].groupby(ID_COL)
        parts.append(g.agg(**{
            f"T_LATE_MEAN_{days}": ("IS_LATE", "mean"),
            f"T_LATE_DAYS_{days}": ("DAYS_LATE", "mean"),
            f"T_UNDERPAID_{days}": ("IS_UNDERPAID", "mean"),
        }))
    out = pd.concat(parts, axis=1)
    whole = inst.groupby(ID_COL)["IS_LATE"].mean()
    out = out.reindex(whole.index)
    # Dương = gần đây trễ nhiều hơn bình thường của chính khách đó
    out["T_LATE_180_MINUS_ALL"] = out["T_LATE_MEAN_180"] - whole
    out["T_LATE_365_MINUS_ALL"] = out["T_LATE_MEAN_365"] - whole
    late = inst[inst["IS_LATE"] == 1].groupby(ID_COL)["DUE"]
    out["T_DAYS_SINCE_LATE"] = late.max()
    out["T_FIRST_LATE_DUE"] = late.min()

    # Xu hướng số ngày trễ trên 12 kỳ gần nhất, xếp cũ đến mới (dương = đang xấu đi)
    last = inst.sort_values([ID_COL, "DUE"]).groupby(ID_COL).tail(12).copy()
    last["Y"] = last["DAYS_LATE"].clip(upper=60)
    last["T"] = last.groupby(ID_COL).cumcount()
    g = last.groupby(ID_COL)
    dt = last["T"] - g["T"].transform("mean")
    dy = last["Y"] - g["Y"].transform("mean")
    slope = (dt * dy).groupby(last[ID_COL]).sum() / (dt ** 2).groupby(last[ID_COL]).sum().replace(0, np.nan)
    out["T_LATE_SLOPE_12"] = slope
    out["T_LATE_LAST_3"] = last.groupby(ID_COL).tail(3).groupby(ID_COL)["Y"].mean()
    return out.astype("float32")


# ---------------------------------------------------------------- mỗi dòng một khoản vay


def loan_table(inst):
    """Mỗi dòng là một đơn vay cũ tại Home Credit, kèm khoản vay đó đã được trả thế nào.

    Bảng này dùng hai lần: gộp theo khách để làm feature (loan_features), và làm đầu vào
    cho mô hình chấm điểm từng khoản vay (src/stage1.py).
    """
    df = load_table("previous_application").drop(columns=[
        "WEEKDAY_APPR_PROCESS_START", "HOUR_APPR_PROCESS_START", "FLAG_LAST_APPL_PER_CONTRACT",
        "NFLAG_LAST_APPL_IN_DAY", "RATE_INTEREST_PRIMARY", "RATE_INTEREST_PRIVILEGED"])
    days = [c for c in df if c.startswith("DAYS_") and c != "DAYS_DECISION"]
    df[days] = df[days].replace(365243, np.nan)   # mã giả, nghĩa là không có ngày
    df["ASK_CREDIT_RATIO"] = safe_ratio(df["AMT_APPLICATION"], df["AMT_CREDIT"])
    df["CREDIT_GOODS_RATIO"] = safe_ratio(df["AMT_CREDIT"], df["AMT_GOODS_PRICE"])
    df["CREDIT_ANNUITY_RATIO"] = safe_ratio(df["AMT_CREDIT"], df["AMT_ANNUITY"])
    # Tổng tiền phải trả chia số tiền vay: càng lớn thì khoản vay càng đắt
    df["COST_RATIO"] = safe_ratio(df["AMT_ANNUITY"] * df["CNT_PAYMENT"], df["AMT_CREDIT"])
    df["ENDED_EARLY_DAYS"] = df["DAYS_LAST_DUE_1ST_VERSION"] - df["DAYS_LAST_DUE"]

    inst = inst.sort_values(["SK_ID_PREV", "DUE"])
    inst = inst.assign(CAPPED=inst["DAYS_LATE"].clip(upper=60))
    g = inst.groupby("SK_ID_PREV")
    paid = g.agg(
        L_N_DUE=("DUE", "size"), L_LAST_DUE=("DUE", "max"),
        L_LATE_MEAN=("IS_LATE", "mean"), L_LATE_DAYS_MEAN=("CAPPED", "mean"),
        L_LATE_DAYS_MAX=("DAYS_LATE", "max"), L_LATE_WEIGHTED=("LATE_WEIGHTED", "mean"),
        L_UNDERPAID=("IS_UNDERPAID", "mean"), L_PAID_SUM=("AMT_PAYMENT", "sum"),
        L_DUE_SUM=("AMT_INSTALMENT", "sum"))
    paid["L_LATE_FIRST_3"] = g.head(3).groupby("SK_ID_PREV")["CAPPED"].mean()
    paid["L_LATE_LAST_3"] = g.tail(3).groupby("SK_ID_PREV")["CAPPED"].mean()
    paid["L_LATE_CHANGE"] = paid["L_LATE_LAST_3"] - paid["L_LATE_FIRST_3"]   # dương = xấu đi

    pos = load_table("POS_CASH_balance", usecols=[
        "SK_ID_PREV", "MONTHS_BALANCE", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE",
        "NAME_CONTRACT_STATUS", "SK_DPD", "SK_DPD_DEF"]).sort_values(["SK_ID_PREV", "MONTHS_BALANCE"])
    pos["DONE"] = (pos["NAME_CONTRACT_STATUS"] == "Completed").astype("int8")
    g = pos.groupby("SK_ID_PREV")
    pos_loan = g.agg(
        L_POS_LAST_MONTH=("MONTHS_BALANCE", "max"), L_POS_LEFT=("CNT_INSTALMENT_FUTURE", "last"),
        L_POS_TERM=("CNT_INSTALMENT", "last"), L_POS_DONE=("DONE", "max"),
        L_POS_DPD_MAX=("SK_DPD", "max"), L_POS_DPD_DEF_MAX=("SK_DPD_DEF", "max"),
        L_POS_DPD_DEF_MEAN=("SK_DPD_DEF", "mean"))
    # Kỳ hạn ở tháng đầu so với tháng cuối: khác nhau tức là đã đổi lịch trả
    pos_loan["L_POS_TERM_CHANGE"] = pos_loan["L_POS_TERM"] - g["CNT_INSTALMENT"].first()

    df = df.merge(paid, how="left", left_on="SK_ID_PREV", right_index=True)
    df = df.merge(pos_loan, how="left", left_on="SK_ID_PREV", right_index=True)
    df["L_PAID_SHARE"] = safe_ratio(df["L_PAID_SUM"], df["AMT_CREDIT"])
    # Khoản còn đang trả: số kỳ còn lại nhân tiền trả mỗi kỳ
    running = (df["L_POS_LAST_MONTH"] >= -2) & (df["L_POS_DONE"] == 0)
    df["DEBT_LEFT"] = (df["L_POS_LEFT"] * df["AMT_ANNUITY"]).where(running)
    df["ANNUITY_RUNNING"] = df["AMT_ANNUITY"].where(running)
    return df


def loan_features(loans):
    """Gộp loan_table theo khách: tách khoản được duyệt, bị từ chối, và các khoản gần nhất."""
    loans = loans.sort_values([ID_COL, "DAYS_DECISION", "SK_ID_PREV"])
    approved = loans[loans["NAME_CONTRACT_STATUS"] == "Approved"]
    refused = loans[loans["NAME_CONTRACT_STATUS"] == "Refused"]
    money = {
        "AMT_ANNUITY": ["mean", "max"], "AMT_CREDIT": ["mean", "max"],
        "ASK_CREDIT_RATIO": ["mean", "max"], "CREDIT_ANNUITY_RATIO": ["mean", "min"],
        "RATE_DOWN_PAYMENT": ["mean", "max"], "CNT_PAYMENT": ["mean", "max"],
        "DAYS_DECISION": ["mean", "max"]}
    behaviour = {
        "COST_RATIO": ["mean", "max"], "ENDED_EARLY_DAYS": ["mean", "max"],
        "DAYS_LAST_DUE_1ST_VERSION": ["max"], "DAYS_FIRST_DRAWING": ["max"],
        "L_LATE_MEAN": ["mean", "max"], "L_LATE_WEIGHTED": ["mean", "max"],
        "L_LATE_FIRST_3": ["mean", "max"], "L_LATE_CHANGE": ["mean", "max"],
        "L_UNDERPAID": ["max"], "L_PAID_SHARE": ["mean", "min"],
        "L_POS_DPD_DEF_MAX": ["mean", "max"], "L_POS_TERM_CHANGE": ["mean", "min"],
        "L_POS_LEFT": ["mean", "max"]}
    parts = [
        aggregate(approved, money | behaviour | {"DEBT_LEFT": ["sum"], "ANNUITY_RUNNING": ["sum", "count"]}, "LOAN_OK"),
        aggregate(refused, money | {"SK_ID_PREV": ["size"]}, "LOAN_NO"),
        aggregate(approved.groupby(ID_COL).tail(1), {c: ["mean"] for c in money | behaviour}, "LOAN_LAST1"),
        aggregate(approved.groupby(ID_COL).tail(3), {c: ["mean"] for c in behaviour}, "LOAN_LAST3"),
        aggregate(loans[loans["DAYS_DECISION"] >= -365], {
            "SK_ID_PREV": ["size"], "AMT_APPLICATION": ["sum"], "ASK_CREDIT_RATIO": ["mean"]}, "LOAN_1Y"),
    ]
    # Tỉ lệ từng loại trong lịch sử, ví dụ bao nhiêu phần đơn bị từ chối vì điểm thấp (SCO)
    for col, values in {
        "CODE_REJECT_REASON": ["HC", "LIMIT", "SCO", "SCOFR"],
        "NAME_YIELD_GROUP": ["high", "middle", "low_normal", "low_action"],
        "NAME_CONTRACT_STATUS": ["Canceled", "Unused offer"],
        "NAME_PORTFOLIO": ["Cash", "POS", "Cards"],
        "NAME_PRODUCT_TYPE": ["walk-in", "x-sell"],
        "NAME_CLIENT_TYPE": ["New", "Refreshed"],
    }.items():
        flags = pd.DataFrame({f"LOAN_{col}_{v}".upper().replace(" ", "_").replace("-", "_"):
                              (loans[col] == v).astype("float32") for v in values})
        parts.append(flags.groupby(loans[ID_COL]).mean())
    return pd.concat(parts, axis=1).astype("float32")


# ---------------------------------------------------------------- bureau, POS, thẻ


def bureau_table():
    """Mỗi dòng là một khoản vay ở tổ chức khác, đã ghép bureau_balance."""
    df = load_table("bureau")
    df["DEBT_RATIO"] = safe_ratio(df["AMT_CREDIT_SUM_DEBT"], df["AMT_CREDIT_SUM"])
    df["OVERDUE_RATIO"] = safe_ratio(df["AMT_CREDIT_MAX_OVERDUE"], df["AMT_CREDIT_SUM"])
    df["TERM"] = df["DAYS_CREDIT_ENDDATE"] - df["DAYS_CREDIT"]
    df["ENDED_EARLY_DAYS"] = df["DAYS_CREDIT_ENDDATE"] - df["DAYS_ENDDATE_FACT"]
    return df.merge(bureau_balance_features(), how="left", left_on="SK_ID_BUREAU", right_index=True)


def bureau_wide_features(bureau):
    """Gộp bureau theo tình trạng khoản vay, loại khoản vay và thời gian vay."""
    aggs = {
        "DAYS_CREDIT": ["size", "mean", "max"], "AMT_CREDIT_SUM": ["mean", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["mean", "sum"], "DEBT_RATIO": ["mean", "max"],
        "AMT_CREDIT_MAX_OVERDUE": ["mean", "max"], "OVERDUE_RATIO": ["max"],
        "DAYS_CREDIT_ENDDATE": ["mean", "max"], "BB_IS_LATE_MEAN": ["mean"]}
    kind = bureau["CREDIT_TYPE"]
    groups = {
        "ACTIVE": bureau["CREDIT_ACTIVE"] == "Active", "CLOSED": bureau["CREDIT_ACTIVE"] == "Closed",
        "CONSUMER": kind == "Consumer credit", "CARD": kind == "Credit card",
        "MORTGAGE": kind == "Mortgage", "MICRO": kind == "Microloan",
        "1Y": bureau["DAYS_CREDIT"] >= -365, "2Y": bureau["DAYS_CREDIT"] >= -730}
    parts = [aggregate(bureau[mask], aggs, f"BUR_{name}") for name, mask in groups.items()]
    parts.append(aggregate(bureau, {
        "TERM": ["mean", "max"], "ENDED_EARLY_DAYS": ["mean", "min"], "DAYS_ENDDATE_FACT": ["mean", "max"],
        "DAYS_CREDIT_UPDATE": ["mean", "max"], "AMT_ANNUITY": ["mean", "sum"],
        "AMT_CREDIT_SUM_LIMIT": ["mean", "sum"], "OVERDUE_RATIO": ["mean"]}, "BUR"))
    # Trung bình bao lâu lại vay một khoản mới
    days = bureau.sort_values([ID_COL, "DAYS_CREDIT"])
    gap = days.groupby(ID_COL)["DAYS_CREDIT"].diff()
    parts.append(gap.groupby(days[ID_COL]).agg(["mean", "min"]).set_axis(["BUR_GAP_MEAN", "BUR_GAP_MIN"], axis=1))
    return pd.concat(parts, axis=1).astype("float32")


def card_wide_features():
    """Thẻ tín dụng: các cửa sổ 3, 6, 12 tháng và mức thay đổi so với cả lịch sử."""
    df = load_table("credit_card_balance", usecols=[
        ID_COL, "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "AMT_DRAWINGS_ATM_CURRENT",
        "AMT_DRAWINGS_CURRENT", "AMT_INST_MIN_REGULARITY", "AMT_PAYMENT_CURRENT",
        "CNT_DRAWINGS_ATM_CURRENT", "CNT_DRAWINGS_CURRENT", "SK_DPD_DEF"])
    df["USED"] = safe_ratio(df["AMT_BALANCE"], df["AMT_CREDIT_LIMIT_ACTUAL"])
    df["PAID_MIN"] = safe_ratio(df["AMT_PAYMENT_CURRENT"], df["AMT_INST_MIN_REGULARITY"]).clip(upper=20)
    df["ATM_SHARE"] = safe_ratio(df["AMT_DRAWINGS_ATM_CURRENT"], df["AMT_DRAWINGS_CURRENT"])
    df["HAS_DEBT"] = (df["AMT_BALANCE"] > 0).astype("int8")
    aggs = {c: ["mean", "max"] for c in ["USED", "AMT_BALANCE", "AMT_DRAWINGS_CURRENT", "CNT_DRAWINGS_CURRENT",
                                         "CNT_DRAWINGS_ATM_CURRENT", "SK_DPD_DEF"]}
    aggs |= {"PAID_MIN": ["mean", "min"], "ATM_SHARE": ["mean"], "HAS_DEBT": ["mean"]}
    parts = [aggregate(df, aggs, "CARD")]
    for months in (3, 6, 12):
        parts.append(aggregate(df[df["MONTHS_BALANCE"] >= -months], aggs, f"CARD_{months}M"))
    out = pd.concat(parts, axis=1)
    out["CARD_USED_CHANGE"] = out["CARD_3M_USED_MEAN"] - out["CARD_USED_MEAN"]
    out["CARD_BALANCE_CHANGE"] = out["CARD_3M_AMT_BALANCE_MEAN"] - out["CARD_AMT_BALANCE_MEAN"]
    return out.astype("float32")


def money_inst_features(inst):
    """Trả góp: số tiền phải trả và trả thật trong từng cửa sổ, để so với thu nhập."""
    parts = []
    for days in (90, 365, 730):
        g = inst[inst["DUE"] >= -days].groupby(ID_COL)
        parts.append(g.agg(**{
            f"M_DUE_{days}": ("AMT_INSTALMENT", "sum"), f"M_PAID_{days}": ("AMT_PAYMENT", "sum"),
            f"M_LATE_WEIGHTED_{days}": ("LATE_WEIGHTED", "mean"), f"M_LATE_MAX_{days}": ("DAYS_LATE", "max"),
            f"M_N_DUE_{days}": ("DUE", "size")}))
    # Kỳ trễ từ 1, 7, 30 ngày trở lên trong toàn lịch sử
    late = pd.DataFrame({f"M_LATE_OVER_{d}": (inst["DAYS_LATE"] >= d).astype("float32") for d in (7, 30)})
    parts.append(late.groupby(inst[ID_COL]).mean())
    return pd.concat(parts, axis=1).astype("float32")


# ---------------------------------------------------------------- so khoản đang xin với lịch sử


def cross_features(app, wide):
    """So khoản vay đang xin với thu nhập, nợ hiện có và các khoản vay cũ. Index theo app."""
    w = app[[ID_COL]].join(wide, on=ID_COL)
    income, annuity, credit = app["AMT_INCOME_TOTAL"], app["AMT_ANNUITY"], app["AMT_CREDIT"]
    out = pd.DataFrame(index=app.index)
    out["C_DEBT_LEFT_INCOME"] = w["LOAN_OK_DEBT_LEFT_SUM"] / income
    out["C_ANNUITY_ALL_INCOME"] = (annuity + w["LOAN_OK_ANNUITY_RUNNING_SUM"].fillna(0)
                                   + w["BUR_AMT_ANNUITY_SUM"].fillna(0)) / income
    out["C_BUREAU_DEBT_INCOME"] = w["BUR_ACTIVE_AMT_CREDIT_SUM_DEBT_SUM"] / income
    out["C_BUREAU_DEBT_CREDIT"] = w["BUR_ACTIVE_AMT_CREDIT_SUM_DEBT_SUM"] / credit
    out["C_ANNUITY_VS_OLD"] = annuity / w["LOAN_OK_AMT_ANNUITY_MEAN"].replace(0, np.nan)
    out["C_CREDIT_VS_OLD"] = credit / w["LOAN_OK_AMT_CREDIT_MEAN"].replace(0, np.nan)
    out["C_CREDIT_VS_OLD_MAX"] = credit / w["LOAN_OK_AMT_CREDIT_MAX"].replace(0, np.nan)
    out["C_TERM_VS_OLD"] = credit / annuity / w["LOAN_OK_CREDIT_ANNUITY_RATIO_MEAN"].replace(0, np.nan)
    out["C_DUE_365_INCOME"] = w["M_DUE_365"] / income
    out["C_PAID_90_ANNUITY"] = w["M_PAID_90"] / annuity
    out["C_CARD_BALANCE_INCOME"] = w["CARD_3M_AMT_BALANCE_MEAN"] / income

    # Vài so sánh chỉ cần bảng chính
    ext = app[EXT]
    out["C_EXT_WEIGHTED"] = (ext * [2, 3, 4]).sum(axis=1) / (ext.notna() * [2, 3, 4]).sum(axis=1).replace(0, np.nan)
    out["C_EXT_CREDIT_TERM"] = out["C_EXT_WEIGHTED"] * annuity / credit
    out["C_INCOME_PER_PERSON"] = income / app["CNT_FAM_MEMBERS"]
    out["C_CAR_AGE"] = app["OWN_CAR_AGE"] / -app["DAYS_BIRTH"]
    out["C_PHONE_EMPLOYED"] = app["DAYS_LAST_PHONE_CHANGE"] / app["DAYS_EMPLOYED"].replace(0, np.nan)
    out["C_DOCUMENTS"] = app[[c for c in app if c.startswith("FLAG_DOCUMENT_")]].sum(axis=1)
    out["C_INCOME_VS_JOB"] = income / income.groupby(app["ORGANIZATION_TYPE"], observed=True).transform("median")
    return out.replace([np.inf, -np.inf], np.nan).astype("float32")


def build_wide(inst, loans, bureau):
    """Các nhóm feature mới theo khách, tách riêng để thử từng nhóm."""
    return {
        "inst": pd.concat([fixed_inst_features(inst), time_inst_features(inst)], axis=1),
        "money": money_inst_features(inst),
        "loan": loan_features(loans),
        "bureau": bureau_wide_features(bureau),
        "card": card_wide_features(),
    }
