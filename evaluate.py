# -*- coding: utf-8 -*-

import math
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from config import (
    TARGET_COL, DEVICE, RESULTS_DIR, BATCH_SIZE,
    DATA_PATH, TRAIN_RATIO, PRED_VIS_MAX
)
from model import MemristorNetwork
from dataset import MultivarLookbackDataset, load_wq_make_xy
from train import eval_rmse


@torch.no_grad()
def make_pred_vs_actual_df_any_y(model, ds_any_y, stats, lookback, split_tv, dates, max_points=None):

    y_mean   = stats["y_mean"]
    y_std    = stats["y_std"]

    base_global = split_tv - lookback
    nT = len(ds_any_y) if (max_points is None) else min(max_points, len(ds_any_y))
    rows = []

    model.eval()
    for i in range(nT):
        xi, yi_std = ds_any_y[i]
        pred_std = model(xi.unsqueeze(0).to(DEVICE)).cpu().squeeze(0).item()
        pred = float(pred_std * y_std + y_mean)

        yi_std_val = float(yi_std.item())
        if np.isfinite(yi_std_val):
            actual = float(yi_std_val * y_std + y_mean)
            err    = pred - actual
            aerr   = abs(err)
        else:
            actual = np.nan
            err    = np.nan
            aerr   = np.nan

        local_t  = int(ds_any_y.valid_idx[i].item())
        global_t = base_global + local_t
        date = pd.to_datetime(dates[global_t]) if (0 <= global_t < len(dates)) else pd.NaT

        rows.append({
            "Date":       date,
            "global_idx": global_t,
            "local_idx":  local_t,
            "time_idx":   i,
            "actual":     actual,
            "pred":       pred,
            "error":      err,
            "abs_error":  aerr,
        })

    return pd.DataFrame(rows)


def save_to_excel(out_xlsx, df_pred_vs_actual=None):
    with pd.ExcelWriter(out_xlsx, engine="xlsxwriter") as writer:
        if df_pred_vs_actual is not None:
            df_pred_vs_actual.to_excel(writer, sheet_name="pred_vs_actual_anyY", index=False)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    bundle_path = RESULTS_DIR / "best_model_bundle.pt"
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"best_model_bundle.pt not found in {RESULTS_DIR}\n"
            "Please run train.py first."
        )

    print(f"Loading model from: {bundle_path}")
    bundle = torch.load(bundle_path, map_location=DEVICE)

    config     = bundle["config"]
    stats      = bundle["stats"]
    lookback   = config["lookback"]

    F           = len(stats["feature_names"])
    in_dim      = F * (lookback + 1)
    layer_sizes = [in_dim] + [config["hidden_width"]] * config["n_hidden"] + [1]
    model = MemristorNetwork(
        layer_sizes,
        use_groupnorm=config["use_groupnorm"],
        act=config["activation"]
    ).to(DEVICE)
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    val_rmse = bundle.get('best_val_rmse')
    val_rmse_str = f"{val_rmse:.4f}" if val_rmse is not None else "N/A"
    print(f"Model loaded — Target: {bundle.get('target_col', TARGET_COL)}, "
          f"Best Val RMSE: {val_rmse_str}")
    print(f"Config: {config}")

    X_all    = stats["X_all"]
    y_all    = stats["y_all"]
    split_tv = int(TRAIN_RATIO * len(X_all))
    dates    = pd.read_excel(DATA_PATH, usecols=["Date"], parse_dates=["Date"])["Date"].sort_values().to_numpy()

    test_ds = MultivarLookbackDataset(
        X_all[split_tv - lookback:], y_all[split_tv - lookback:],
        lookback=lookback, allow_nan_y=False
    )
    infer_ds = MultivarLookbackDataset(
        X_all[split_tv - lookback:], y_all[split_tv - lookback:],
        lookback=lookback, allow_nan_y=True
    )

    test_ld  = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    y_mean_t = torch.tensor(stats["y_mean"], dtype=torch.float32, device=DEVICE)
    y_std_t  = torch.tensor(stats["y_std"],  dtype=torch.float32, device=DEVICE)
    te_rmse  = eval_rmse(model, test_ld, y_mean_t, y_std_t)
    print(f"\nTest RMSE: {te_rmse:.4f}")

    df_pred = make_pred_vs_actual_df_any_y(model, infer_ds, stats, lookback, split_tv, dates, max_points=PRED_VIS_MAX)

    plt.figure(figsize=(12, 5))
    plt.plot(df_pred["time_idx"], df_pred["actual"],
             label=f"Ground Truth ({TARGET_COL})", linewidth=2, alpha=0.8)
    plt.plot(df_pred["time_idx"], df_pred["pred"],
             label="Prediction", linewidth=2, alpha=0.8)
    plt.xlabel("Time Index in Test Window", fontsize=12)
    plt.ylabel(f"{TARGET_COL} (original scale)", fontsize=12)
    plt.title(f"Prediction vs Ground Truth ({TARGET_COL})", fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "prediction_vs_actual_anyY.png", dpi=150)
    plt.show()

    df_pred.to_csv(RESULTS_DIR / "prediction_vs_actual_anyY.csv", index=False)
    print("Saved: prediction_vs_actual_anyY.png, prediction_vs_actual_anyY.csv")

    # ---- Excel ----
    out_xlsx = RESULTS_DIR / "analysis_anyY.xlsx"
    save_to_excel(out_xlsx, df_pred_vs_actual=df_pred)
    print(f"Saved: {out_xlsx}")

    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    print(f"\nResults saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
