"""Dự đoán tập test và tạo file nộp cho Kaggle.

    python -m src.predict_test                 # các thí nghiệm trong DEFAULT
    python -m src.predict_test lgbm_4_bureau   # một thí nghiệm khác

Tập test không có nhãn nên không tự tính AUC được. File submission_*.csv trong
outputs/ phải nộp lên Kaggle mới biết điểm.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import ID_COL, MODEL_SEEDS, N_FOLDS, OUTPUT_DIR, SEED, TARGET_COL
from src.features import FEATURE_BUILDERS, add_table
from src.models import MODELS
from src.run_baselines import EXPERIMENTS
from src.train import load_test, load_train

DEFAULT = ["logistic_app", "lgbm_app", "lgbm_5_card"]


def predict_test(train, test, model_name):
    """Điểm của mỗi đơn test là trung bình của tất cả mô hình (5 fold x số seed)."""
    features = [c for c in train.columns if c not in (ID_COL, TARGET_COL, "FOLD")]
    seeds = MODEL_SEEDS if model_name == "lgbm" else [SEED]
    test_scores, valid_aucs = [], []

    for seed in seeds:
        for fold in range(N_FOLDS):
            fit = train[train["FOLD"] != fold]
            valid = train[train["FOLD"] == fold]
            # Dự đoán valid và test cùng lúc. AUC của valid phải khớp với run_baselines
            both = pd.concat([valid[features], test[features]])
            pred, _ = MODELS[model_name](fit[features], fit[TARGET_COL], both, seed)

            valid_aucs.append(roc_auc_score(valid[TARGET_COL], pred[:len(valid)]))
            test_scores.append(pred[len(valid):])
            print(f"  seed {seed}, fold {fold}: AUC valid {valid_aucs[-1]:.5f}", flush=True)

    return np.mean(test_scores, axis=0), np.mean(valid_aucs)


def main(names):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    app_train = load_train()
    app_test = load_test(app_train)
    print("train:", app_train.shape, "test:", app_test.shape, flush=True)

    needed = {table for name in names for table in EXPERIMENTS[name][1]}
    tables = {t: FEATURE_BUILDERS[t]() for t in FEATURE_BUILDERS if t in needed}

    for name in names:
        print(name, flush=True)
        model_name, table_names = EXPERIMENTS[name]
        train, test = app_train, app_test
        for table in table_names:
            train = add_table(train, tables[table])
            test = add_table(test, tables[table])

        scores, valid_auc = predict_test(train, test, model_name)
        submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET_COL: scores})
        assert submission[ID_COL].is_unique and submission[TARGET_COL].between(0, 1).all()

        path = OUTPUT_DIR / f"submission_{name}.csv"
        submission.to_csv(path, index=False)
        print(f"{name}: AUC valid {valid_auc:.5f}, {len(submission)} dòng, "
              f"điểm trung bình {scores.mean():.4f}, ghi vào {path.name}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
