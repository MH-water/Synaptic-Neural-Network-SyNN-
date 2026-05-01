# -*- coding: utf-8 -*-

import math
import torch
import torch.nn as nn

from config import V_PLUS, V_MINUS, PMAX, G_MIN, G_MAX


def _norm_curve(v: float, P: torch.Tensor, Pmax: int) -> torch.Tensor:
    if abs(v) < 1e-8:
        return torch.clamp(P / float(Pmax), 0., 1.)
    num = 1.0 - torch.exp(v * P)
    den = 1.0 - math.e**(v * Pmax)
    den = den if abs(den) > 1e-12 else 1e-12
    x = num / den
    return torch.clamp(x, 0., 1.)

def G_plus(P: torch.Tensor) -> torch.Tensor:
    return G_MIN + (G_MAX - G_MIN) * _norm_curve(V_PLUS, P, PMAX)

def G_minus_raw(P: torch.Tensor) -> torch.Tensor:
    return G_MIN + (G_MAX - G_MIN) * (1.0 - _norm_curve(V_MINUS, P, PMAX))

def G_minus_eff(P: torch.Tensor) -> torch.Tensor:
    g_raw = G_minus_raw(P)
    return (G_MIN + G_MAX) - g_raw


class MemristorLinear(nn.Module):
    def __init__(self, in_features, out_features, use_bias=True):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.use_bias = use_bias

        self.register_buffer("P_plus",  torch.full((out_features, in_features), PMAX * 0.5))
        self.register_buffer("P_minus", torch.full((out_features, in_features), PMAX * 0.5))

        self.alpha = nn.Parameter(torch.tensor(1.0))
        if use_bias:
            self.bias = nn.Parameter(torch.zeros(out_features))

        self.last_W     = None
        self.sign_accum = None

    def current_weights(self) -> torch.Tensor:
        Gp = G_plus(self.P_plus)
        Gm = G_minus_eff(self.P_minus)
        return Gp - Gm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W_eff = self.current_weights().detach().requires_grad_(True)
        self.last_W = W_eff
        y = x.matmul(W_eff.t()) * self.alpha
        if self.use_bias:
            y = y + self.bias
        return y

    @torch.no_grad()
    def pulse_update(self, gradW: torch.Tensor, step: int = 1):
        if gradW is None or step <= 0:
            return
        inc_mask = (gradW < 0)
        dec_mask = (gradW > 0)
        self.P_plus  = torch.clamp(self.P_plus  + inc_mask.float() * step, 0.0, float(PMAX))
        self.P_minus = torch.clamp(self.P_minus + dec_mask.float() * step, 0.0, float(PMAX))

    @torch.no_grad()
    def soft_recenter(self, step: float = 0.05, ratio: float = 0.10):
        target = PMAX * 0.5
        m = (torch.rand_like(self.P_plus) < ratio)
        self.P_plus  = torch.where(m, self.P_plus  + step * (target - self.P_plus),  self.P_plus)
        self.P_minus = torch.where(m, self.P_minus + step * (target - self.P_minus), self.P_minus)
        self.P_plus.clamp_(0.0, float(PMAX))
        self.P_minus.clamp_(0.0, float(PMAX))


class MemristorNetwork(nn.Module):
    def __init__(self, layer_sizes, use_groupnorm=True, gn_groups=32, act="tanh"):
        super().__init__()
        act_layer = nn.Tanh if act.lower() == "tanh" else nn.ReLU
        layers = []
        for i in range(len(layer_sizes) - 1):
            in_dim, out_dim = layer_sizes[i], layer_sizes[i + 1]
            layers.append(MemristorLinear(in_dim, out_dim, use_bias=True))
            if i < len(layer_sizes) - 2:
                if use_groupnorm:
                    g = min(gn_groups, max(1, out_dim // 4))
                    layers.append(nn.GroupNorm(g, out_dim))
                layers.append(act_layer())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
