# -*- coding: utf-8 -*-

import math
from pathlib import Path
import torch

BASE_DIR    = Path(__file__).parent
DATA_PATH   = BASE_DIR / "Data" / "Example.xlsx"
RESULTS_DIR = BASE_DIR / "Results"
TARGET_COL  = "DO"
TRAIN_RATIO = 0.7
NUM_EPOCHS = 1000
BATCH_SIZE = 32
N_TRIALS   = 200
DEVICE_TYPE = "test1"  

if DEVICE_TYPE.lower() == "test1":
    V_PLUS, V_MINUS, PMAX = 0.1052, -0.2771, 25
elif DEVICE_TYPE.lower() == "test2":
    V_PLUS, V_MINUS, PMAX = 0.29, -0.10, 50
else:
    raise ValueError("DEVICE_TYPE must be 'test1' or 'test2'")

G_MIN, G_MAX = 0.0, 1.0

DEVICE       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PRED_VIS_MAX = None
