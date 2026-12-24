"""Phân tích lỗi: mô hình LightGBM ghép đủ bảng (lgbm_5_card) yếu ở đâu và vì sao.

    python -m src.error_analysis            # chạy hết
    python -m src.error_analysis main       # chỉ phần 1 đến 5
    python -m src.error_analysis probes     # chỉ phần 6 (chạy lâu nhất)
    python -m src.error_analysis ti_le      # phần 6, chỉ một nhóm feature

Các phần:
    1. overfit   AUC trên data đã học so với data chưa học, và học bằng một nửa data
    2. segments  AUC theo từng nhóm khách, nhóm nào góp nhiều lỗi nhất
    3. scores    xác suất dự đoán có khớp thực tế không, bỏ sót bao nhiêu khách vỡ nợ
    4. shift     tập test khác tập train ở đâu, có giải thích được phần AUC bị tụt không
    5. residual  thông tin nào mô hình chưa dùng hết
    6. probes    thêm từng nhóm feature rồi train lại, xem AUC có tăng thật không

Mọi điểm dùng để phân tích đều là điểm ngoài fold (đơn đó chưa được mô hình học).
Kết quả ghi vào outputs/error_*.csv và in ra màn hình.
"""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import ID_COL, MODEL_SEEDS, N_FOLDS, OUTPUT_DIR, ROOT, SEED, TARGET_COL
from src.data import load_table
from src.features import FEATURE_BUILDERS, add_table, safe_ratio
from src.models import MODELS
from src.train import load_test, load_train

NOT_FEATURES = (ID_COL, TARGET_COL, "FOLD")
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def show(title, table, name=None):
    """In một bảng ra log và ghi ra file."""
    print(f"\n===== {title} =====")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.5g}"), flush=True)
    if name:
        table.to_csv(OUTPUT_DIR / f"error_{name}.csv", index=False)


# ---------------------------------------------------------------- feature để thử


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


def paid_ratio_check(inst):
    """PAID_RATIO tính theo từng lần trả sai lệch bao nhiêu so với tính theo kỳ."""
    split = inst["N_PAYMENTS"] > 1
    looks_under = inst["LINE_RATIO_MIN"] < 0.999
    really_under = inst["IS_UNDERPAID"] == 1
    fake = looks_under & ~really_under
    client = pd.DataFrame({ID_COL: inst[ID_COL], "fake": fake, "real": really_under}
                          ).groupby(ID_COL).max()
    rows = [
        ("số kỳ", len(inst)),
        ("tỉ lệ kỳ trả nhiều lần", split.mean()),
        ("trong đó, số tiền phải trả khác nhau giữa các dòng", (inst.loc[split, "N_AMOUNTS"] > 1).mean()),
        ("tỉ lệ kỳ TRÔNG như trả thiếu (theo lần trả)", looks_under.mean()),
        ("tỉ lệ kỳ trả thiếu THẬT (theo kỳ)", really_under.mean()),
        ("trong các kỳ trông như trả thiếu, tỉ lệ báo nhầm", (fake.sum() / max(looks_under.sum(), 1))),
        ("tỉ lệ khách có ít nhất một kỳ bị báo nhầm", client["fake"].mean()),
        ("tỉ lệ khách có ít nhất một kỳ trả thiếu thật", client["real"].mean()),
    ]
    return pd.DataFrame(rows, columns=["muc", "gia_tri"])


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


# ---------------------------------------------------------------- train lấy điểm ngoài fold


def oof(df, model_name="lgbm", seeds=MODEL_SEEDS, label="", fit_fraction=1.0):
    """Train theo đúng 5 fold của baseline. Trả về điểm ngoài fold, AUC từng lần, độ quan trọng."""
    features = [c for c in df.columns if c not in NOT_FEATURES]
    scores, rows, gains = np.zeros(len(df)), [], []
    for seed in seeds:
        for fold in range(N_FOLDS):
            start = time.time()
            train, valid = df[df["FOLD"] != fold], df[df["FOLD"] == fold]
            if fit_fraction < 1:
                train, _ = train_test_split(train, train_size=fit_fraction,
                                            stratify=train[TARGET_COL], random_state=seed)
            pred, model = MODELS[model_name](
                train[features], train[TARGET_COL], valid[features], seed)
            scores[valid.index] += pred / len(seeds)
            row = {"label": label, "seed": seed, "fold": fold,
                   "auc_valid": roc_auc_score(valid[TARGET_COL], pred)}
            if model is not None:
                # 10% dùng để dừng sớm cũng nằm trong train, nên AUC train hơi thấp hơn phần đã học
                row["auc_train"] = roc_auc_score(
                    train[TARGET_COL], model.predict_proba(train[features])[:, 1])
                row["trees"] = model.best_iteration_
                gains.append(pd.Series(model.booster_.feature_importance("gain"), index=features))
            rows.append(row)
            print(f"  {label} seed {seed} fold {fold}: {row['auc_valid']:.5f} "
                  f"({time.time() - start:.0f} giây)", flush=True)
    gain = pd.concat(gains, axis=1).mean(axis=1) if gains else None
    return scores, pd.DataFrame(rows), gain


# ---------------------------------------------------------------- 2. nhóm khách


def pair_errors(y, score):
    """Mỗi khách góp bao nhiêu lỗi xếp hạng.

    AUC là tỉ lệ cặp (một khách vỡ nợ, một khách trả được) mà mô hình xếp đúng.
    Với khách vỡ nợ: tỉ lệ khách trả được lại bị chấm rủi ro cao hơn họ.
    Với khách trả được: tỉ lệ khách vỡ nợ lại bị chấm rủi ro thấp hơn họ.
    Trung bình của mỗi phía đều đúng bằng 1 - AUC.
    """
    y, score = np.asarray(y), np.asarray(score)
    err = np.zeros(len(y))
    good, bad = np.sort(score[y == 0]), np.sort(score[y == 1])

    def share(ref, s):   # tỉ lệ ref nhỏ hơn s, hoà tính một nửa
        return (np.searchsorted(ref, s, "left") + np.searchsorted(ref, s, "right")) / 2 / len(ref)
    err[y == 1] = 1 - share(good, score[y == 1])
    err[y == 0] = share(bad, score[y == 0])
    return err


def auc_se(auc, n_bad, n_good):
    """Sai số chuẩn của AUC (Hanley-McNeil), để biết chênh lệch giữa nhóm có đáng tin không."""
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_bad - 1) * (q1 - auc ** 2)
           + (n_good - 1) * (q2 - auc ** 2)) / (n_bad * n_good)
    return np.sqrt(var)


def make_segments(df):
    """Các cách chia khách thành nhóm."""
    seg = pd.DataFrame(index=df.index)
    n_ext = df[EXT].notna().sum(axis=1)
    seg["số EXT_SOURCE có giá trị"] = n_ext.astype(str)
    seg["có lịch sử trả góp"] = np.where(df["INST_SK_ID_PREV_SIZE"].notna(), "có", "không")
    seg["có dữ liệu bureau"] = np.where(df["BUREAU_DAYS_CREDIT_SIZE"].notna(), "có", "không")
    seg["có thẻ tín dụng"] = np.where(df["CC_SK_ID_PREV_SIZE"].notna(), "có", "không")
    n_hist = (df["INST_SK_ID_PREV_SIZE"].notna().astype(int)
              + df["BUREAU_DAYS_CREDIT_SIZE"].notna().astype(int))
    seg["lịch sử (trả góp, bureau)"] = n_hist.map({0: "không có gì", 1: "một nguồn", 2: "cả hai"})
    seg["số lần trả trong lịch sử"] = pd.cut(
        df["INST_SK_ID_PREV_SIZE"].fillna(0), [-1, 0, 6, 12, 24, 60, np.inf],
        labels=["0", "1-6", "7-12", "13-24", "25-60", ">60"]).astype(str)
    seg["kỳ trả gần nhất cách đây"] = pd.cut(
        -df["INST_DAYS_INSTALMENT_MAX"], [-np.inf, 60, 365, 1095, np.inf],
        labels=["≤60 ngày", "61-365", "1-3 năm", ">3 năm"]).astype(str)
    seg["tỉ lệ trả trễ"] = pd.cut(
        df["INST_IS_LATE_MEAN"], [-1, 0, .05, .2, 1], labels=["0", "0-5%", "5-20%", ">20%"]).astype(str)
    seg["loại vay"] = df["NAME_CONTRACT_TYPE"].astype(str)
    seg["tuổi"] = pd.cut(-df["DAYS_BIRTH"] / 365.25, [0, 30, 40, 50, 60, 100],
                         labels=["<30", "30-40", "40-50", "50-60", ">60"]).astype(str)
    seg["giới tính"] = df["CODE_GENDER"].astype(str)
    seg["thâm niên"] = pd.cut(-df["DAYS_EMPLOYED"] / 365.25, [-1, 1, 3, 10, 100],
                              labels=["<1 năm", "1-3", "3-10", ">10"]).astype(str)
    seg["thu nhập"] = df["NAME_INCOME_TYPE"].astype(str)
    seg["học vấn"] = df["NAME_EDUCATION_TYPE"].astype(str)
    seg["số tiền vay"] = pd.qcut(df["AMT_CREDIT"], 5, labels=[f"nhóm {i}" for i in range(1, 6)]).astype(str)
    return seg


def segment_table(df, score, base_score):
    """AUC trong từng nhóm, và phần lỗi mà nhóm đó góp vào toàn mô hình."""
    y = df[TARGET_COL].to_numpy()
    err = pair_errors(y, score)
    seg = make_segments(df)
    rows = []
    for col in seg:
        for value, idx in seg.groupby(col).groups.items():
            m = np.zeros(len(df), bool)
            m[idx] = True
            n_bad, n_good = int(y[m].sum()), int((1 - y[m]).sum())
            if n_bad < 100:
                continue
            auc = roc_auc_score(y[m], score[m])
            rows.append({
                "chia_theo": col, "nhom": value, "so_khach": int(m.sum()),
                "ti_le_vo_no": y[m].mean(), "diem_tb": score[m].mean(),
                "auc": auc, "sai_so": auc_se(auc, n_bad, n_good),
                "tang_nho_bang_phu": auc - roc_auc_score(y[m], base_score[m]),
                # > 1 nghĩa là khách vỡ nợ của nhóm này khó bắt hơn trung bình
                "loi_khach_vo_no": err[m & (y == 1)].mean() / err[y == 1].mean(),
                "loi_khach_tot": err[m & (y == 0)].mean() / err[y == 0].mean(),
                "phan_khach_vo_no": n_bad / y.sum(),
                "phan_loi": err[m & (y == 1)].sum() / err[y == 1].sum(),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. điểm số


def score_tables(df, score):
    y = df[TARGET_COL].to_numpy()
    decile = pd.qcut(score, 10, labels=False, duplicates="drop") + 1
    calib = pd.DataFrame({"nhom_diem": decile, "y": y, "s": score}).groupby("nhom_diem").agg(
        so_khach=("y", "size"), du_doan=("s", "mean"), thuc_te=("y", "mean"), so_vo_no=("y", "sum")
    ).reset_index()
    calib["phan_vo_no_bat_duoc"] = calib["so_vo_no"] / y.sum()

    order = np.argsort(-score)
    rows = [{"tu_choi_top": f"{p:.0%}",
             "bat_duoc_vo_no": y[order[:int(len(y) * p)]].sum() / y.sum(),
             "ti_le_vo_no_trong_do": y[order[:int(len(y) * p)]].mean()} for p in (.05, .1, .2, .3, .5)]
    return calib, pd.DataFrame(rows)


def missed_profile(df, score, gain, top=25):
    """So khách vỡ nợ bị bỏ sót (nửa điểm thấp) với khách vỡ nợ bắt được (20% điểm cao nhất)."""
    y = df[TARGET_COL].to_numpy()
    pct = pd.Series(score).rank(pct=True).to_numpy()
    missed, caught = (y == 1) & (pct <= .5), (y == 1) & (pct > .8)
    good_low = (y == 0) & (pct <= .5)
    rows = []
    for col in gain.sort_values(ascending=False).index:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        r = df[col].rank(pct=True)   # dùng thứ hạng để so được các cột khác đơn vị
        rows.append({"feature": col, "gain": gain[col],
                     "bo_sot": r[missed].mean(), "bat_duoc": r[caught].mean(),
                     "khach_tot_diem_thap": r[good_low].mean(),
                     "bo_sot_tru_khach_tot": r[missed].mean() - r[good_low].mean()})
        if len(rows) == top:
            break
    counts = f"bỏ sót {missed.sum()}, bắt được {caught.sum()}, tổng vỡ nợ {y.sum()}"
    return pd.DataFrame(rows), counts


# ---------------------------------------------------------------- 4. test khác train ở đâu


def shift_analysis(train, test, scores, feature_sets):
    """Dạy một mô hình phân biệt đơn train và đơn test.

    AUC gần 0,5 nghĩa là hai tập giống nhau. Từ mô hình đó suy ra trọng số cho từng đơn
    train: đơn nào giống test thì nặng hơn. AUC tính có trọng số là ước lượng điểm trên test.
    """
    is_test = np.r_[np.zeros(len(train)), np.ones(len(test))].astype(int)
    rows, tops = [], []
    for set_name, features in feature_sets.items():
        X = pd.concat([train[features], test[features]], ignore_index=True)
        for col in features:   # nối hai bảng có thể làm mất kiểu category
            if not pd.api.types.is_numeric_dtype(train[col]):
                X[col] = pd.Categorical(X[col], categories=train[col].cat.categories)
        p, gains = np.zeros(len(X)), []
        for fit, val in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, is_test):
            model = lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31,
                                       min_child_samples=100, subsample=.8, subsample_freq=1,
                                       colsample_bytree=.5, n_jobs=-1, verbose=-1, random_state=SEED)
            model.fit(X.iloc[fit], is_test[fit])
            p[val] = model.predict_proba(X.iloc[val])[:, 1]
            gains.append(pd.Series(model.booster_.feature_importance("gain"), index=features))
        p_train = np.clip(p[:len(train)], 1e-4, 1 - 1e-4)
        w = p_train / (1 - p_train)
        w = np.minimum(w, np.quantile(w, .995))   # chặn vài đơn có trọng số quá lớn
        w /= w.mean()
        y = train[TARGET_COL].to_numpy()
        for name, s in scores.items():
            rows.append({"dua_tren": set_name, "auc_train_vs_test": roc_auc_score(is_test, p),
                         "co_mau_hieu_dung": w.sum() ** 2 / (w ** 2).sum(), "mo_hinh": name,
                         "auc_valid": roc_auc_score(y, s),
                         "auc_neu_giong_test": roc_auc_score(y, s, sample_weight=w)})
        g = pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False).head(15)
        for col, value in g.items():
            row = {"dua_tren": set_name, "feature": col, "gain": value,
                   "thieu_train": train[col].isna().mean(), "thieu_test": test[col].isna().mean()}
            if pd.api.types.is_numeric_dtype(train[col]):
                row.update(trung_vi_train=train[col].median(), trung_vi_test=test[col].median())
            tops.append(row)
    return pd.DataFrame(rows), pd.DataFrame(tops)


# ---------------------------------------------------------------- 5. thông tin chưa dùng hết


def residual_signal(df, score, candidates):
    """Trong nhóm khách được chấm điểm gần như nhau, feature này còn tách được ai vỡ nợ không?

    Chia khách thành 50 nhóm theo điểm mô hình, tính AUC của feature trong từng nhóm
    rồi lấy trung bình. 0,5 = mô hình đã dùng hết thông tin. |z| > 3 mới đáng chú ý.
    """
    y = df[TARGET_COL].to_numpy()
    band = pd.qcut(score, 50, labels=False, duplicates="drop")
    rows = []
    for col in candidates:
        x = candidates[col].to_numpy()
        ok = ~np.isnan(x)
        aucs, weights = [], []
        for b in np.unique(band):
            m = ok & (band == b)
            n1, n0 = y[m].sum(), (1 - y[m]).sum()
            if n1 < 10 or n0 < 10:
                continue
            aucs.append(roc_auc_score(y[m], x[m]))
            weights.append(12 * n1 * n0 / (n1 + n0 + 1))   # nghịch đảo phương sai khi AUC = 0,5
        if not aucs:
            continue
        w = np.array(weights)
        auc = np.average(aucs, weights=w)
        rows.append({"feature": col, "co_gia_tri": ok.mean(),
                     "auc_rieng": roc_auc_score(y[ok], x[ok]),
                     "auc_trong_nhom_cung_diem": auc, "z": (auc - .5) * np.sqrt(w.sum())})
    out = pd.DataFrame(rows)
    return out.reindex(out["z"].abs().sort_values(ascending=False).index)


def load_baseline_runs():
    """AUC từng seed và fold của lgbm_5_card đã đo trước đó, dùng làm mốc nên không phải train lại."""
    df = pd.read_csv(ROOT / "results" / "baseline_results.csv")
    df = df[df["experiment"] == "lgbm_5_card"].set_index("seed")
    folds = df[[f"auc_fold{i}" for i in range(N_FOLDS)]].set_axis(range(N_FOLDS), axis=1)
    return folds.rename_axis(columns="fold").stack()


def main(parts):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    app = load_train()
    tables = {name: build() for name, build in FEATURE_BUILDERS.items()}
    full = app
    for table in tables.values():
        full = add_table(full, table)
    print("train đủ bảng:", full.shape, flush=True)

    inst = load_instalments()
    groups = {
        "ti_le": ratio_features(app),
        "tra_gop_theo_ky": app[[ID_COL]].join(fixed_inst_features(inst), on=ID_COL).drop(columns=ID_COL),
        "tra_gop_theo_thoi_gian": app[[ID_COL]].join(time_inst_features(inst), on=ID_COL).drop(columns=ID_COL),
    }

    if "main" in parts:
        show("PAID_RATIO: tính theo lần trả so với theo kỳ", paid_ratio_check(inst), "paid_ratio")

        s_full, r_full, gain = oof(full, label="đủ bảng")
        s_app, r_app, _ = oof(app, label="bảng chính")
        s_log, r_log, _ = oof(app, "logistic", [SEED], "logistic")
        _, r_half, _ = oof(full, seeds=[SEED], label="đủ bảng, nửa data", fit_fraction=.5)
        pd.DataFrame({ID_COL: full[ID_COL], TARGET_COL: full[TARGET_COL], "FOLD": full["FOLD"],
                      "full": s_full, "app": s_app, "logistic": s_log}
                     ).to_csv(OUTPUT_DIR / "error_oof.csv", index=False)
        runs = pd.concat([r_full, r_app, r_log, r_half])
        runs.to_csv(OUTPUT_DIR / "error_runs.csv", index=False)
        show("1. Học quá khớp?", runs.groupby("label", sort=False).agg(
            auc_train=("auc_train", "mean"), auc_valid=("auc_valid", "mean"),
            so_cay=("trees", "mean")).reset_index())
        one = r_full[r_full["seed"] == SEED]["auc_valid"].mean()
        print(f"Cùng seed {SEED}: đủ data {one:.5f}, nửa data {r_half['auc_valid'].mean():.5f}")
        show("Feature quan trọng nhất", gain.sort_values(ascending=False).head(30)
             .rename_axis("feature").rename("gain").reset_index())

        y = full[TARGET_COL].to_numpy()
        print(f"\nAUC gộp mọi fold: đủ bảng {roc_auc_score(y, s_full):.5f}, "
              f"bảng chính {roc_auc_score(y, s_app):.5f}, log loss {log_loss(y, s_full):.5f}")
        show("2. AUC theo nhóm khách", segment_table(full, s_full, s_app), "segments")
        calib, capture = score_tables(full, s_full)
        show("3a. Dự đoán so với thực tế", calib, "calibration")
        show("3b. Bắt được bao nhiêu khách vỡ nợ", capture, "capture")
        profile, counts = missed_profile(full, s_full, gain)
        show(f"3c. Khách vỡ nợ bị bỏ sót ({counts})", profile, "missed")

        test = load_test(app)
        for table in tables.values():
            test = add_table(test, table)
        sets = {"bảng chính": [c for c in app if c not in NOT_FEATURES],
                "đủ bảng": [c for c in full if c not in NOT_FEATURES]}
        shift, top = shift_analysis(full, test, {"đủ bảng": s_full, "bảng chính": s_app,
                                                 "logistic": s_log}, sets)
        show("4a. Nếu tập train giống tập test thì AUC là bao nhiêu", shift, "shift")
        show("4b. Cột nào khác nhau nhất giữa train và test", top, "shift_features")
        kind = pd.DataFrame({"train": full["NAME_CONTRACT_TYPE"].value_counts(normalize=True),
                             "test": test["NAME_CONTRACT_TYPE"].value_counts(normalize=True)})
        show("4c. Loại vay", kind.rename_axis("loai").reset_index())

        cands = pd.concat(list(groups.values()), axis=1)
        used = [c for c in gain.sort_values(ascending=False).index
                if pd.api.types.is_numeric_dtype(full[c])][:20]
        show("5. Thông tin mô hình chưa dùng hết (X_, F_, T_ là cột mới; còn lại là cột đã có, để đối chứng)",
             residual_signal(full, s_full, cands.join(full[used])), "residual")

    groups["ca_ba_nhom"] = pd.concat(groups.values(), axis=1)
    chosen = [g for g in groups if g in parts or "probes" in parts]
    if chosen:
        base = load_baseline_runs()
        runs = []
        for name in chosen:
            _, r, _ = oof(full.join(groups[name]), label=name)
            runs.append(r)
            table = pd.concat(runs)
            table.to_csv(OUTPUT_DIR / "error_probe_runs.csv", index=False)
            diff = table.set_index(["label", "seed", "fold"])["auc_valid"].unstack("label").sub(base, axis=0)
            by_fold = diff.groupby("fold").mean()
            show("6. Thêm từng nhóm feature, so với lgbm_5_card", pd.DataFrame({
                "them_nhom": diff.columns, "auc": diff.mean().values + base.mean(),
                "tang": diff.mean().values, "std_giua_fold": by_fold.std(ddof=1).values,
                "so_fold_tang": (by_fold > 0).sum().values,
                "so_lan_tang_tren_15": (diff > 0).sum().values}), "probes")


if __name__ == "__main__":
    main(sys.argv[1:] or ["main", "probes"])
