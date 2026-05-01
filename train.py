# -*- coding: utf-8 -*-

import math, copy, time, random
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from config import (
    DATA_PATH, TARGET_COL, TRAIN_RATIO,
    NUM_EPOCHS, BATCH_SIZE, N_TRIALS,
    DEVICE, DEVICE_TYPE, V_PLUS, V_MINUS, PMAX,
    RESULTS_DIR, PRED_VIS_MAX
)
from model import MemristorLinear, MemristorNetwork
from dataset import load_wq_make_xy, MultivarLookbackDataset


@torch.no_grad()
def eval_rmse(model, loader, y_mean_t, y_std_t) -> float:
    sse, n = 0.0, 0
    for x, yb_std in loader:
        x = x.to(DEVICE); yb_std = yb_std.to(DEVICE).view(-1, 1)
        pred_std = model(x)
        pred = pred_std * y_std_t + y_mean_t
        yb   = yb_std   * y_std_t + y_mean_t
        e = (pred - yb)
        sse += float((e**2).sum().item()); n += yb.numel()
    return math.sqrt(sse / n) if n > 0 else float("inf")


def train_eval_once(cfg: Dict[str, Any], verbose: bool = False) -> Dict[str, Any]:
    lookback      = cfg["lookback"]
    hidden_width  = cfg["hidden_width"]
    n_hidden      = cfg["n_hidden"]
    use_groupnorm = cfg["use_groupnorm"]
    activation    = cfg["activation"]
    lr            = cfg["lr"]
    weight_decay  = cfg["weight_decay"]
    K             = cfg["K"]
    maj_frac      = cfg["maj_frac"]

    train_ds, val_ds, test_ds, infer_ds, stats = load_wq_make_xy(DATA_PATH, TARGET_COL, lookback, TRAIN_RATIO)
    y_mean, y_std = stats["y_mean"], stats["y_std"]

    train_ld = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_ld   = torch.utils.data.DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    in_dim  = train_ds.F * (lookback + 1)
    out_dim = 1
    layer_sizes = [in_dim] + [hidden_width] * n_hidden + [out_dim]

    model = MemristorNetwork(layer_sizes, use_groupnorm=use_groupnorm, act=activation).to(DEVICE)
    criterion = nn.SmoothL1Loss(beta=0.5)

    trainable = []
    for m in model.modules():
        if isinstance(m, nn.GroupNorm):
            trainable += [p for p in m.parameters() if p.requires_grad]
        if isinstance(m, MemristorLinear):
            trainable.append(m.alpha)
            if m.use_bias:
                trainable.append(m.bias)

    adam = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)

    MAJ = max(1, int(math.ceil(maj_frac * K)))

    best_val_rmse    = float("inf")
    best_sd          = copy.deepcopy(model.state_dict())
    no_improve       = 0
    memristor_frozen = False
    min_epoch, patience = 25, 3

    y_mean_t = torch.tensor(y_mean, dtype=torch.float32, device=DEVICE)
    y_std_t  = torch.tensor(y_std,  dtype=torch.float32, device=DEVICE)

    tr_hist, val_hist = [], []

    for epoch in range(NUM_EPOCHS):
        model.train()
        batch_idx = 0

        for x, yb in train_ld:
            x = x.to(DEVICE); yb = yb.to(DEVICE).view(-1, 1)
            adam.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, yb)
            loss.backward()

            with torch.no_grad():
                for m in model.modules():
                    if isinstance(m, MemristorLinear):
                        if (m.sign_accum is None) or (m.sign_accum.shape != m.last_W.shape):
                            m.sign_accum = torch.zeros_like(m.last_W)
                        m.sign_accum.add_(m.last_W.grad.sign())

            adam.step()
            with torch.no_grad():
                for m in model.modules():
                    if isinstance(m, MemristorLinear):
                        m.alpha.data.clamp_(0.5, 1.5)

            batch_idx += 1

            if (batch_idx % K == 0) and (not memristor_frozen):
                with torch.no_grad():
                    for m in model.modules():
                        if isinstance(m, MemristorLinear):
                            mask = m.sign_accum.abs() >= MAJ
                            grad_proxy = torch.zeros_like(m.sign_accum)
                            grad_proxy[mask] = m.sign_accum.sign()[mask]
                            m.pulse_update(grad_proxy, step=1)
                            m.sign_accum.zero_()

                if (epoch >= 25) and (epoch % 5 == 0):
                    with torch.no_grad():
                        for m in model.modules():
                            if isinstance(m, MemristorLinear):
                                m.soft_recenter(step=0.05, ratio=0.10)

        tr_rmse  = eval_rmse(model, train_ld, y_mean_t, y_std_t)
        val_rmse = eval_rmse(model, val_ld,   y_mean_t, y_std_t)
        tr_hist.append(tr_rmse); val_hist.append(val_rmse)

        if val_rmse < best_val_rmse - 1e-6:
            best_val_rmse = val_rmse
            best_sd       = copy.deepcopy(model.state_dict())
            no_improve    = 0
        else:
            no_improve += 1

        if (epoch >= min_epoch) and not memristor_frozen and (no_improve >= patience):
            model.load_state_dict(best_sd)
            memristor_frozen = True
            for m in model.modules():
                if isinstance(m, MemristorLinear) and (m.sign_accum is not None):
                    m.sign_accum.zero_()

    model.load_state_dict(best_sd)

    return dict(
        best_val_rmse = best_val_rmse,
        model         = model,
        stats         = stats,
        tr_hist       = tr_hist,
        val_hist      = val_hist,
        config        = cfg,
    )


def sample_config(rng: random.Random) -> Dict[str, Any]:
    lookback      = rng.randint(2, 10)
    hidden_width  = rng.choice([64, 96, 128, 160, 192, 256])
    n_hidden      = rng.choice([1, 2, 3])
    activation    = rng.choice(["tanh", "relu"])
    use_groupnorm = rng.choice([True, False])
    lr            = 10 ** rng.uniform(-3.5, -3.0)
    weight_decay  = rng.choice([0.0, 1e-5, 5e-5, 1e-4, 3e-4])
    K             = rng.choice([4, 6, 8, 10, 12])
    maj_frac      = rng.uniform(0.55, 0.8)

    return dict(
        lookback=lookback,
        hidden_width=hidden_width, n_hidden=n_hidden,
        activation=activation, use_groupnorm=use_groupnorm,
        lr=lr, weight_decay=weight_decay,
        K=K, maj_frac=maj_frac
    )


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_hpo_for_seed(seed: int) -> Dict[str, Any]:
    set_all_seeds(seed)
    print(f"\n[HPO] start random search (trials={N_TRIALS}) — "
          f"device={DEVICE_TYPE} (v+={V_PLUS}, v-={V_MINUS}, Pmax={PMAX})")

    best = None
    rng  = random.Random(seed)

    for t in range(1, N_TRIALS + 1):
        cfg = sample_config(rng)
        t0  = time.time()
        set_all_seeds(seed + t)

        res = train_eval_once(cfg, verbose=False)
        dt  = time.time() - t0

        if (best is None) or (res["best_val_rmse"] < best["best_val_rmse"]):
            best = res

        cfg_disp = (
            f"lb={cfg['lookback']}, hid={cfg['hidden_width']}x{cfg['n_hidden']}, "
            f"act={cfg['activation']}, GN={cfg['use_groupnorm']}, "
            f"lr={cfg['lr']:.4g}, wd={cfg['weight_decay']}, "
            f"K={cfg['K']}, maj={cfg['maj_frac']:.2f}"
        )
        print(f"[Trial {t:03d}] "
              f"ValRMSE={res['best_val_rmse']:.4f}  cfg: {cfg_disp}  [{dt/60:.1f} min]")

    
    print(f"best ValRMSE={best['best_val_rmse']:.4f}")
    return best


def main():
    seed = 1

    RESULTS_DIR.mkdir(exist_ok=True)
    print(f"Results will be saved to: {RESULTS_DIR}")

    best = run_hpo_for_seed(seed)

    torch.save(best["model"].state_dict(), RESULTS_DIR / "best_model_final.pth")
    print("Saved: best_model_final.pth")

    bundle = {
        "state_dict": best["model"].state_dict(),
        "config":     best["config"],
        "stats":      best["stats"],
    }
    torch.save(bundle, RESULTS_DIR / "best_model_bundle.pt")
    print("Saved: best_model_bundle.pt")

    print("\n=== Best configuration ===")
    print(best["config"])
    print(f"Best Val  RMSE : {best['best_val_rmse']:.4f}")

    model    = best["model"]
    lookback = best["config"]["lookback"]
    _, _, test_ds, _, stats = load_wq_make_xy(DATA_PATH, TARGET_COL, lookback, TRAIN_RATIO)
    test_ld  = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    y_mean_t = torch.tensor(stats["y_mean"], dtype=torch.float32, device=DEVICE)
    y_std_t  = torch.tensor(stats["y_std"],  dtype=torch.float32, device=DEVICE)
    te_rmse  = eval_rmse(model, test_ld, y_mean_t, y_std_t)
    print(f"Best Test RMSE : {te_rmse:.4f}")

    plt.figure(figsize=(10, 4))
    plt.plot(best["tr_hist"],  label="Train RMSE", linewidth=2)
    plt.plot(best["val_hist"], label="Val RMSE",   linewidth=2)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel(f"RMSE ({TARGET_COL})", fontsize=12)
    plt.title("Training & Validation RMSE", fontsize=13)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_curve.png", dpi=150)
    plt.show()
    print("Saved: training_curve.png")


if __name__ == "__main__":
    main()
