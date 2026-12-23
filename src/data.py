import numpy as np
import pandas as pd

from src.config import DATA_DIR, TARGET_COL


def load_table(name, nrows=None, usecols=None):
    """Đọc một bảng CSV. usecols giúp chỉ đọc các cột cần dùng cho đỡ tốn RAM."""
    path = DATA_DIR / f"{name}.csv"
    return pd.read_csv(path, nrows=nrows, usecols=usecols)


def clean_application(df):
    """Đổi các mã đặc biệt thành ô trống."""
    df = df.copy()
    df["NOT_EMPLOYED"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["CODE_GENDER"] = df["CODE_GENDER"].replace("XNA", np.nan)
    return df


if __name__ == "__main__":
    df = load_table("application_train")
    print("Kích thước:", df.shape)
    print("Tỷ lệ TARGET = 1:", round(df[TARGET_COL].mean(), 4))
