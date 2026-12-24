"""Các vòng cải tiến. Mỗi thí nghiệm chỉ khác thí nghiệm trước nó một điểm.

    python -m src.improve wide               # chạy một thí nghiệm
    python -m src.improve wide wide_slow     # chạy nhiều thí nghiệm

Mọi thí nghiệm dùng đúng 5 fold và các seed của baseline, nên so được từng lần train một.
Đặt N_SEEDS=1 để sàng lọc nhanh, bỏ trống để chạy đủ 3 seed.
Ghi vào outputs/: improve_runs.csv, improve_summary.csv, và pred_<tên>.csv (điểm ngoài
fold của train, điểm trung bình của test).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import ID_COL, MODEL_SEEDS, N_FOLDS, OUTPUT_DIR, ROOT, TARGET_COL
from src.features import FEATURE_BUILDERS, add_table
from src.features_v2 import (build_wide, bureau_table, cross_features, load_instalments, loan_table,
                             ratio_features)
from src.models import LGBM_PARAMS, predict_lgbm
from src.nested import TEST, train_columns, valid_versions
from src.self_labels import late_features, rate_features
from src.stage1 import neighbour_scores, row_scores
from src.train import load_test, load_train

# Cây nhỏ hơn, mỗi cây thấy ít feature hơn, học chậm hơn: hợp với bảng nhiều trăm cột
SLOW = LGBM_PARAMS | {"n_estimators": 12000, "learning_rate": 0.015, "num_leaves": 24,
                      "min_child_samples": 150, "colsample_bytree": 0.12, "reg_lambda": 20.0}
ALL_WIDE = ["ratio", "inst", "money", "loan", "bureau", "card", "cross"]

# Tên: (nhóm feature không dùng nhãn, điểm tầng 1, tham số LightGBM)
EXPERIMENTS = {
    "debug": (["ratio", "inst"], [], LGBM_PARAMS),          # mốc 0,7921 của phần phân tích lỗi
    "wide": (ALL_WIDE, [], LGBM_PARAMS),
    "wide_slow": (ALL_WIDE, [], SLOW),
    "row": (ALL_WIDE, ["loan", "bureau"], SLOW),            # điểm từng khoản vay
    "knn": (ALL_WIDE, ["knn"], SLOW),                       # 500 khách giống nhất
    "gru": (ALL_WIDE, ["seq_gru"], SLOW),
    "gru_shuffle": (ALL_WIDE, ["seq_gru_shuffle"], SLOW),
    "transformer": (ALL_WIDE, ["seq_transformer"], SLOW),
    # Vòng 4: thêm vào bản "row", đang tốt nhất
    "row_rate": (ALL_WIDE + ["rate"], ["loan", "bureau"], SLOW),    # lãi suất ước tính
    "row_late": (ALL_WIDE + ["late"], ["loan", "bureau"], SLOW),    # tự gắn nhãn trả trễ
    "row_gru": (ALL_WIDE, ["loan", "bureau", "seq_gru"], SLOW),
    "all": (ALL_WIDE, ["loan", "bureau", "knn", "seq_gru", "seq_transformer"], SLOW),
}
# N_SEEDS=1 để sàng lọc nhanh, 3 (mặc định) để có số chính thức
SEEDS = MODEL_SEEDS[:int(os.environ.get("N_SEEDS", len(MODEL_SEEDS)))]
FOLD_COLS = [f"auc_fold{i}" for i in range(N_FOLDS)]


def load_clients():
    """Đơn train, đơn test, số fold (test = -1) và nhãn của từng khách."""
    train = load_train()
    test = load_test(train)
    fold = pd.concat([train.set_index(ID_COL)["FOLD"],
                      pd.Series(TEST, index=test[ID_COL].to_numpy())]).rename("FOLD")
    fold.index.name = ID_COL
    return train, test, fold, train.set_index(ID_COL)[TARGET_COL]


def load_sequence_scores(name):
    """Điểm mạng nơ-ron do src/sequence.py ghi ra, tìm trong outputs/ hoặc SEQ_DIR."""
    for folder in (OUTPUT_DIR, Path(os.environ.get("SEQ_DIR", OUTPUT_DIR))):
        found = sorted(folder.rglob(f"{name}.pkl"))
        if found:
            return pd.read_pickle(found[0])
    raise FileNotFoundError(f"Chưa có {name}.pkl, chạy src/sequence.py trước")


class Data:
    """Đọc và tính mỗi nhóm feature đúng một lần, rồi dùng cho mọi thí nghiệm."""

    def __init__(self, names):
        start = time.time()
        train, test, self.fold, self.target = load_clients()
        self.n_train = len(train)
        base = pd.concat([train, test], ignore_index=True)
        for col in train:   # nối hai bảng có thể làm mất kiểu category
            if isinstance(train[col].dtype, pd.CategoricalDtype):
                base[col] = pd.Categorical(base[col], categories=train[col].cat.categories)
        inst = load_instalments()
        loans = loan_table(inst)
        bureau = bureau_table()
        self.loans, self.bureau = loans, bureau   # src/fusion.py dùng lại
        wide = build_wide(inst, loans, bureau)
        self.groups = {k: base[[ID_COL]].join(v, on=ID_COL).drop(columns=ID_COL) for k, v in wide.items()}
        self.groups["ratio"] = ratio_features(base)
        self.groups["cross"] = cross_features(base, pd.concat(wide.values(), axis=1))
        app = base.set_index(ID_COL)
        wanted = {g for n in names for g in EXPERIMENTS[n][0]}
        if "rate" in wanted:
            self.groups["rate"] = rate_features(base, loans)
        if "late" in wanted:
            self.groups["late"] = late_features(base, loans, inst, self.target)
        for build in FEATURE_BUILDERS.values():
            base = add_table(base, build())
        self.base = base
        self.ids = pd.Index(base[ID_COL])
        print(f"Feature: {base.shape[1] - 3} cột cũ, "
              + ", ".join(f"{k} {v.shape[1]}" for k, v in self.groups.items())
              + f", {time.time() - start:.0f} giây", flush=True)

        self.stage1 = {}
        for name in {s for n in names for s in EXPERIMENTS[n][1]}:
            if name == "loan":
                self.stage1[name] = row_scores(loans, "DAYS_DECISION", "S1_LOAN", self.fold, self.target)
            elif name == "bureau":
                self.stage1[name] = row_scores(bureau, "DAYS_CREDIT", "S1_BUREAU", self.fold, self.target)
            elif name == "knn":
                self.stage1[name] = neighbour_scores(app, self.fold, self.target)
            else:
                self.stage1[name] = load_sequence_scores(name)
            pd.to_pickle(self.stage1[name], OUTPUT_DIR / f"stage1_{name}.pkl")

    def matrix(self, groups):
        X = pd.concat([self.base.drop(columns=[ID_COL, TARGET_COL, "FOLD"])]
                      + [self.groups[g] for g in groups], axis=1)
        assert X.columns.is_unique
        return X


def run_experiment(data, name, seeds=SEEDS):
    """Train 5 fold x 3 seed. Trả về AUC từng lần, điểm ngoài fold, điểm test, độ quan trọng."""
    groups, stage1, params = EXPERIMENTS[name]
    X = data.matrix(groups)
    n, y = data.n_train, data.target.to_numpy()
    fold = data.fold.to_numpy()[:n]
    ids = data.ids
    test_ids = ids[n:]
    oof, test_pred, rows, gains = np.zeros(n), np.zeros(len(test_ids)), [], []

    for k in range(N_FOLDS):
        fit, valid = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        both = np.r_[valid, np.arange(n, len(X))]
        X_fit, versions = X.iloc[fit], [X.iloc[both]]
        if stage1:
            extra = pd.concat([train_columns(data.stage1[s], data.fold.iloc[:n], k) for s in stage1], axis=1)
            X_fit = X_fit.join(extra.reindex(ids[fit]).set_axis(X_fit.index))
            per_set = [valid_versions(data.stage1[s], ids[both], k) for s in stage1]
            versions = [X.iloc[both].join(pd.concat(v, axis=1).set_axis(both)) for v in zip(*per_set)]
        for seed in seeds:
            start = time.time()
            _, model = predict_lgbm(X_fit, y[fit], versions[0].head(1), seed, params)
            pred = np.mean([model.predict_proba(v)[:, 1] for v in versions], axis=0)
            auc = roc_auc_score(y[valid], pred[:len(valid)])
            oof[valid] += pred[:len(valid)] / len(seeds)
            test_pred += pred[len(valid):] / len(seeds) / N_FOLDS
            rows.append({"experiment": name, "n_features": X_fit.shape[1], "seed": seed, "fold": k,
                         "auc": auc, "trees": model.best_iteration_})
            gains.append(pd.Series(model.booster_.feature_importance("gain"), index=X_fit.columns))
            print(f"  {name} fold {k} seed {seed}: {auc:.5f}, {model.best_iteration_} cây "
                  f"({time.time() - start:.0f} giây)", flush=True)

    pred = pd.DataFrame({ID_COL: ids, "FOLD": data.fold.to_numpy(), "SCORE": np.r_[oof, test_pred]})
    return pd.DataFrame(rows), pred, pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False)


def summarize(runs):
    """AUC trung bình và số lần train thắng baseline lgbm_5_card, so cùng seed cùng fold."""
    old = pd.read_csv(ROOT / "results" / "baseline_results.csv")
    old = old[old["experiment"] == "lgbm_5_card"].set_index("seed")[FOLD_COLS].set_axis(range(N_FOLDS), axis=1)
    old = old.rename_axis(columns="fold").stack()
    # Không dùng unstack(sort=False): bản pandas trên Kaggle xếp nhầm giá trị giữa các cột
    auc = runs.pivot(index=["seed", "fold"], columns="experiment", values="auc")
    auc = auc[list(runs["experiment"].unique())]
    diff = auc.sub(old.reindex(auc.index), axis=0)
    return pd.DataFrame({
        "n_features": runs.groupby("experiment", sort=False)["n_features"].first(),
        "auc_mean": auc.mean(), "gain_vs_baseline": diff.mean(),
        "std_folds": auc.groupby("fold").mean().std(ddof=1),
        "std_seeds": auc.groupby("seed").mean().std(ddof=1),
        "wins": (diff > 0).sum(), "runs": auc.notna().sum()}).rename_axis("experiment").reset_index()


def main(names):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = Data(names)
    all_runs = []
    for name in names:
        runs, pred, gain = run_experiment(data, name)
        all_runs.append(runs)
        table = pd.concat(all_runs)
        table.to_csv(OUTPUT_DIR / "improve_runs.csv", index=False)
        summary = summarize(table)
        summary.to_csv(OUTPUT_DIR / "improve_summary.csv", index=False)
        pred.to_csv(OUTPUT_DIR / f"pred_{name}.csv", index=False)
        gain.rename("gain").to_csv(OUTPUT_DIR / f"improve_importance_{name}.csv", index_label="feature")
        print(f"\n===== {name} =====")
        print(summary.round(5).to_string(index=False))
        print("Feature mạnh nhất:", ", ".join(gain.index[:25]), "\n", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["wide", "wide_slow"])
