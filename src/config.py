import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT /"data"))

SEED = 52
N_FOLDS = 5

ID_COL = "SK_ID_CURR"
TARGET_COL = "TARGET"