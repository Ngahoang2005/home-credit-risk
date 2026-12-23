"""Chạy tất cả baseline và ghi AUC ra file.

    python -m src.run_baselines                 # chạy hết
    python -m src.run_baselines lgbm_app        # chỉ chạy một thí nghiệm

Kết quả nằm trong outputs/:
    results.csv    mỗi dòng một lần chạy (thí nghiệm + seed), có AUC từng fold
    summary.csv    mỗi dòng một thí nghiệm, đã gộp các seed
"""
import sys
import time

import numpy as np
import pandas as pd

from src.config import ID_COL, MODEL_SEEDS, N_FOLDS, OUTPUT_DIR, SEED, TARGET_COL
from src.features import FEATURE_BUILDERS, add_table
from src.train import cross_validate, load_train

# Tên thí nghiệm: (mô hình, các bảng phụ ghép thêm vào application_train)
EXPERIMENTS = {
    # Mốc sàn: chỉ dùng application_train
    "logistic_app": ("logistic", []),
    "lgbm_app": ("lgbm", []),
    # Thêm dần từng bảng
    "lgbm_1_inst": ("lgbm", ["installments"]),
    "lgbm_2_prev": ("lgbm", ["installments", "previous"]),
    "lgbm_3_pos": ("lgbm", ["installments", "previous", "pos"]),
    "lgbm_4_bureau": ("lgbm", ["installments", "previous", "pos", "bureau"]),
    "lgbm_5_card": ("lgbm", ["installments", "previous", "pos", "bureau", "credit_card"]),
    # Chỉ thêm đúng một bảng, để so các bảng với nhau mà không phụ thuộc thứ tự thêm
    "lgbm_only_prev": ("lgbm", ["previous"]),
    "lgbm_only_pos": ("lgbm", ["pos"]),
    "lgbm_only_bureau": ("lgbm", ["bureau"]),
    "lgbm_only_card": ("lgbm", ["credit_card"]),
}
FOLD_COLS = [f"auc_fold{i}" for i in range(N_FOLDS)]


def summarize(results):
    """Gộp các seed của mỗi thí nghiệm và so với lgbm_app."""
    rows = []
    for name, runs in results.groupby("experiment", sort=False):
        rows.append({
            "experiment": name,
            "tables": runs["tables"].iloc[0],
            "n_features": runs["n_features"].iloc[0],
            "n_seeds": len(runs),
            "auc_mean": runs["auc_mean"].mean(),
            # Fold này khó hơn fold kia bao nhiêu (tính trên AUC đã trung bình qua các seed)
            "std_folds": runs[FOLD_COLS].mean().std(ddof=1),
            # Chỉ đổi seed của mô hình thì AUC trung bình dao động bao nhiêu
            "std_seeds": runs["auc_mean"].std(ddof=1),
        })
    summary = pd.DataFrame(rows)
    base = summary.loc[summary["experiment"] == "lgbm_app", "auc_mean"]
    summary["gain_vs_lgbm_app"] = summary["auc_mean"] - (base.iloc[0] if len(base) else np.nan)
    return summary


def main(names):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    app = load_train()
    print("application_train:", app.shape, flush=True)

    # Mỗi bảng phụ chỉ gộp một lần rồi giữ lại dùng cho nhiều thí nghiệm
    needed = {table for name in names for table in EXPERIMENTS[name][1]}
    tables = {}
    for table in FEATURE_BUILDERS:
        if table in needed:
            start = time.time()
            tables[table] = FEATURE_BUILDERS[table]()
            print(f"{table}: {tables[table].shape}, {time.time() - start:.0f} giây", flush=True)

    rows = []
    for name in names:
        model_name, table_names = EXPERIMENTS[name]
        df = app
        for table in table_names:
            df = add_table(df, tables[table])

        # Logistic regression cho kết quả giống nhau với mọi seed nên chỉ cần chạy một lần
        seeds = MODEL_SEEDS if model_name == "lgbm" else [SEED]
        all_scores, all_importance = [], []
        for seed in seeds:
            print(f"{name}, seed {seed}", flush=True)
            start = time.time()
            fold_aucs, scores, importance = cross_validate(df, model_name, seed)
            rows.append({
                "experiment": name,
                "model": model_name,
                "tables": "+".join(["application"] + table_names),
                "n_features": df.shape[1] - 3,   # trừ SK_ID_CURR, TARGET, FOLD
                "seed": seed,
                **dict(zip(FOLD_COLS, fold_aucs)),
                "auc_mean": np.mean(fold_aucs),
                "auc_std": np.std(fold_aucs, ddof=1),
                "minutes": round((time.time() - start) / 60, 1),
            })
            all_scores.append(scores)
            all_importance.append(importance)

            # Ghi ngay sau mỗi lần chạy, để lỡ dừng giữa chừng vẫn còn số
            results = pd.DataFrame(rows)
            results.to_csv(OUTPUT_DIR / "results.csv", index=False)
            summarize(results).to_csv(OUTPUT_DIR / "summary.csv", index=False)

        # Điểm của mỗi đơn khi nó nằm ở fold chưa được học, trung bình qua các seed
        pd.DataFrame({ID_COL: df[ID_COL], TARGET_COL: df[TARGET_COL], "FOLD": df["FOLD"],
                      "SCORE": np.mean(all_scores, axis=0)}
                     ).to_csv(OUTPUT_DIR / f"scores_{name}.csv", index=False)
        if all_importance[0] is not None:
            importance = pd.concat(all_importance, axis=1).mean(axis=1)
            importance.sort_values(ascending=False).rename("gain").to_csv(
                OUTPUT_DIR / f"importance_{name}.csv", index_label="feature")

    print(summarize(pd.DataFrame(rows)).round(5).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or list(EXPERIMENTS))
