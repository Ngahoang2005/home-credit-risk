import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", ROOT / "outputs"))

SEED = 52          # dùng để chia fold, không đổi
N_FOLDS = 5
MODEL_SEEDS = [52, 53, 54]   # chạy lại LightGBM với 3 seed để biết AUC dao động bao nhiêu

ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"
