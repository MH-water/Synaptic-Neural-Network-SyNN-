# -*- coding: utf-8 -*-

from pathlib import Path

import numpy as np
import pandas as pd
import torch


ALLOWED_FEATS = ["Temp", "Rain", "Suntime", "Sunirr", "Flow"]


class MultivarLookbackDataset(torch.utils.data.Dataset):

    def __init__(self, X: torch.Tensor, y: torch.Tensor,
                 lookback: int = 4, allow_nan_y: bool = False):
        assert X.dim() == 2
        if y.dim() == 1:
            y = y.unsqueeze(1)
        assert X.size(0) == y.size(0)
        self.X = X.float()
        self.y = y.float()
        self.lb = int(lookback)
        self.allow_nan_y = bool(allow_nan_y)

        self.T, self.F = self.X.shape
        assert self.T > self.lb
        start = self.lb

        valid = []
        for t in range(start, self.T):
            if self.allow_nan_y:
                valid.append(t)
            else:
                if torch.isfinite(self.y[t]).all():
                    valid.append(t)

        self.valid_idx = torch.tensor(valid, dtype=torch.long)
        self.N = len(self.valid_idx)
        assert self.N > 0

    def __len__(self):
        return self.N

    def __getitem__(self, i):
        t = int(self.valid_idx[i].item())
        sl = slice(t - self.lb, t + 1)
        x_win = self.X[sl].reshape(-1)
        return x_win, self.y[t]


def load_wq_make_xy(data_path: Path, target_col: str, lookback: int, train_ratio: float):
    df = pd.read_excel(data_path)
    df.columns = [str(c).strip() for c in df.columns]
    assert "Date" in df.columns
    assert target_col in df.columns

    df["Date"] = pd.to_datetime(df["Date"])
    df = (df.groupby("Date", as_index=False).mean(numeric_only=True)
            .sort_values("Date").reset_index(drop=True).set_index("Date"))

    for c in ALLOWED_FEATS + [target_col]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    feat_cols = [c for c in ALLOWED_FEATS if c in df.columns]
    missing   = [c for c in ALLOWED_FEATS if c not in feat_cols]
    assert len(feat_cols) > 0
    if missing:
        print(f"[warn]: {missing}")

    T        = len(df)
    split_tv = int(train_ratio * T)
    split_tr = int(split_tv * 0.7)

    df_tr  = df.iloc[:split_tr].copy()
    df_val = df.iloc[split_tr:split_tv].copy()
    df_te  = df.iloc[split_tv:].copy()

    X_tr_df  = df_tr[feat_cols].ffill().bfill()
    X_val_df = df_val[feat_cols].ffill()
    X_te_df  = df_te[feat_cols].ffill()

    y_tr_raw  = df_tr[target_col].astype(float).to_numpy(np.float32)
    y_val_raw = df_val[target_col].astype(float).to_numpy(np.float32)
    y_te_raw  = df_te[target_col].astype(float).to_numpy(np.float32)

    X_tr_np  = X_tr_df.to_numpy(np.float32)
    X_val_np = X_val_df.to_numpy(np.float32)
    X_te_np  = X_te_df.to_numpy(np.float32)

    feat_means = np.nanmean(X_tr_np, axis=0)
    feat_stds  = np.nanstd (X_tr_np, axis=0)
    feat_stds[feat_stds == 0] = 1.0

    X_tr_std  = (X_tr_np  - feat_means) / feat_stds
    X_val_std = (X_val_np - feat_means) / feat_stds
    X_te_std  = (X_te_np  - feat_means) / feat_stds

    y_tr_valid = y_tr_raw[~np.isnan(y_tr_raw)]
    assert y_tr_valid.size > 1
    y_mean = float(np.nanmean(y_tr_valid))
    y_std  = float(np.nanstd (y_tr_valid)) or 1.0

    y_tr_std  = (y_tr_raw  - y_mean) / y_std
    y_val_std = (y_val_raw - y_mean) / y_std
    y_te_std  = (y_te_raw  - y_mean) / y_std

    X_all = torch.tensor(np.vstack([X_tr_std, X_val_std, X_te_std]), dtype=torch.float32)
    y_all = torch.tensor(np.concatenate([y_tr_std, y_val_std, y_te_std]),
                         dtype=torch.float32).view(-1, 1)

    train_ds = MultivarLookbackDataset(
        X_all[:split_tr], y_all[:split_tr],
        lookback=lookback, allow_nan_y=False
    )
    val_ds = MultivarLookbackDataset(
        X_all[split_tr - lookback:split_tv], y_all[split_tr - lookback:split_tv],
        lookback=lookback, allow_nan_y=False
    )
    test_ds = MultivarLookbackDataset(
        X_all[split_tv - lookback:], y_all[split_tv - lookback:],
        lookback=lookback, allow_nan_y=False
    )

    infer_ds = MultivarLookbackDataset(
        X_all[split_tv - lookback:], y_all[split_tv - lookback:],
        lookback=lookback, allow_nan_y=True
    )

    stats = dict(
        y_mean=y_mean, y_std=y_std,
        feat_means=feat_means, feat_stds=feat_stds,
        feature_names=feat_cols,
        X_all=X_all, y_all=y_all,
    )
    return train_ds, val_ds, test_ds, infer_ds, stats
