from sklearn.model_selection import StratifiedKFold

from src.config import ID_COL, N_FOLDS, SEED, TARGET_COL
from src.data import clean_application, load_table


def add_folds(df):
    """Thêm cột FOLD (0 đến 4), giữ tỉ lệ nhãn đều giữa các fold."""
    # Sắp theo mã đơn để thứ tự dòng luôn giống nhau
    df = df.sort_values(ID_COL).reset_index(drop=True)
    df["FOLD"] = -1

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, valid_idx) in enumerate(skf.split(df, df[TARGET_COL])):
        df.loc[valid_idx, "FOLD"] = fold
    return df


if __name__ == "__main__":
    df = clean_application(load_table("application_train"))
    df = add_folds(df)
    print(df.groupby("FOLD")[TARGET_COL].agg(["count", "mean"]))