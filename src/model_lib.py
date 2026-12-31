"""Shared features, graph network and model helpers. experiments.py, train.py and app.py all build features here,
so the dashboard's what-if numbers are computed exactly as in training."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
PROCESSED, ARTIFACTS = ROOT / "data" / "processed", ROOT / "artifacts"

CENSUS = ["log_pop_density", "sex_ratio", "literacy_rate", "female_literacy_rate", "worker_share",
          "marginal_worker_share", "urban_share", "pop_growth_decade"]
RAW_RATES = ["homicide_rate_t", "homicide_rate_t1", "homicide_rate_t2", "violent_rate_t", "violent_rate_t1", "violent_rate_t2",
             "ipc_rate_t", "rape_rate_t", "kidnap_rate_t", "riots_rate_t"]
HISTORY = RAW_RATES + ["homicide_mean3", "homicide_trend", "violent_mean3", "violent_trend"]
SPATIAL = ["nbr_homicide_rate_t", "nbr_violent_rate_t", "nbr_ipc_rate_t"]
GCN_PRED = ["gcn_log_homicide", "gcn_log_violent"]
TARGETS = {"homicide": "homicide_rate", "violent": "violent_rate"}
NODE_INPUTS = CENSUS + HISTORY

PRETTY = {
    "log_pop_density": "Population density (log)", "sex_ratio": "Sex ratio (F per 1000 M)", "literacy_rate": "Literacy rate %",
    "female_literacy_rate": "Female literacy %", "worker_share": "Workers % of population", "marginal_worker_share": "Marginal workers %",
    "urban_share": "Urban share %", "pop_growth_decade": "Population growth, last decade %",
    "homicide_rate_t": "Homicide rate (this year)", "homicide_rate_t1": "Homicide rate (1 yr ago)", "homicide_rate_t2": "Homicide rate (2 yrs ago)",
    "homicide_mean3": "Homicide rate, 3-yr mean", "homicide_trend": "Homicide trend (2 yrs)", "violent_rate_t": "Violent-crime rate (this year)",
    "violent_rate_t1": "Violent-crime rate (1 yr ago)", "violent_rate_t2": "Violent-crime rate (2 yrs ago)", "violent_mean3": "Violent-crime rate, 3-yr mean",
    "violent_trend": "Violent-crime trend (2 yrs)", "ipc_rate_t": "Total IPC crime rate", "rape_rate_t": "Rape rate", "kidnap_rate_t": "Kidnapping rate",
    "riots_rate_t": "Riots rate", "nbr_homicide_rate_t": "Neighbours' homicide rate", "nbr_violent_rate_t": "Neighbours' violent-crime rate",
    "nbr_ipc_rate_t": "Neighbours' total IPC rate", "gcn_log_homicide": "Graph network score (homicide)", "gcn_log_violent": "Graph network score (violent)",
}


def load_inputs():
    return tuple(pd.read_csv(PROCESSED / f"{n}.csv") for n in ("units", "census_features", "district_year", "edges"))


def adjacency(units: pd.DataFrame, edges: pd.DataFrame) -> np.ndarray:
    idx = {d: i for i, d in enumerate(units.district_id)}
    a = np.zeros((len(idx), len(idx)), np.float32)
    a[edges.src.map(idx), edges.dst.map(idx)] = 1
    return a


def derive(p: pd.DataFrame) -> pd.DataFrame:
    """Columns computed from the raw rates. Called in training AND after a what-if edit."""
    p = p.copy()
    for k in ("homicide", "violent"):
        p[f"{k}_mean3"] = p[[f"{k}_rate_t", f"{k}_rate_t1", f"{k}_rate_t2"]].mean(axis=1)
        p[f"{k}_trend"] = p[f"{k}_rate_t"] - p[f"{k}_rate_t2"]
    return p


def add_spatial_lag(p: pd.DataFrame, units: pd.DataFrame, a: np.ndarray) -> pd.DataFrame:
    """Mean of bordering districts' rates in the same (past) year t."""
    out = []
    for _, g in p.groupby("year", sort=True):
        g = g.set_index("district_id").reindex(units.district_id)
        for c in SPATIAL:
            v = g[c.replace("nbr_", "")].to_numpy(float)
            ok = np.isfinite(v)
            w = a[:, ok].sum(1)
            g[c] = np.divide(a[:, ok] @ v[ok], w, out=np.full(len(v), np.nan), where=w > 0)
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


def build_panel(units, census, dy, a, census_year_for) -> pd.DataFrame:
    """One row per district and feature year t (needs t, t-1, t-2); target = rate in t+1.
    census_year_for(t) says which census was available for year t."""
    years = range(dy.year.min(), dy.year.max() + 1)
    full = pd.MultiIndex.from_product([units.district_id, years], names=["district_id", "year"]).to_frame(index=False)
    p = full.merge(dy, on=["district_id", "year"], how="left").sort_values(["district_id", "year"])
    g = p.groupby("district_id")
    out = p[["district_id", "year"]].copy()
    for k in ("homicide", "violent"):
        for lag, s in ((0, ""), (1, "1"), (2, "2")):
            out[f"{k}_rate_t{s}"] = g[f"{k}_rate"].shift(lag)
        out[f"target_{k}"] = g[f"{k}_rate"].shift(-1)
    for c in ("ipc", "rape", "kidnap", "riots"):
        out[f"{c}_rate_t"] = p[f"{c}_rate"]
    out["target_year"] = out.year + 1
    out = add_spatial_lag(derive(out), units, a)
    out["census_year"] = out.year.map(census_year_for)
    out = out.merge(census, on=["district_id", "census_year"], how="left")
    return out.merge(units[["district_id", "state", "district"]], on="district_id")


def usable(panel: pd.DataFrame, need_target: bool = True) -> pd.DataFrame:
    need = ["homicide_rate_t", "homicide_rate_t1", "homicide_rate_t2"] + (["target_homicide", "target_violent"] if need_target else [])
    return panel.dropna(subset=need)


# ------------------------------------------------------------------ graph network
class GCN(nn.Module):
    """Two graph-convolution layers (Kipf & Welling 2017) + a skip connection. Predicts next year's log homicide and violent rates."""

    def __init__(self, in_dim: int, hidden: int = 32, emb: int = 8, dropout: float = 0.2):
        super().__init__()
        self.l1, self.l2, self.head, self.drop = nn.Linear(in_dim, hidden), nn.Linear(hidden, emb), nn.Linear(emb + in_dim, 2), nn.Dropout(dropout)

    def forward(self, x, a_hat):
        z = torch.tanh(a_hat @ self.l2(self.drop(torch.relu(a_hat @ self.l1(x)))))
        return self.head(torch.cat([z, x], -1))


def norm_adj(a: np.ndarray) -> torch.Tensor:
    m = torch.tensor(a) + torch.eye(len(a))
    d = m.sum(1).pow(-0.5)
    return d[:, None] * m * d[None]


def node_input(panel: pd.DataFrame) -> pd.DataFrame:
    x = panel[NODE_INPUTS].copy()
    rates = [c for c in NODE_INPUTS if "rate_t" in c or "mean3" in c]
    x[rates] = np.log1p(x[rates].clip(lower=0))
    return x


def tensors(panel, units, years, mean, std):
    xs, ts, ms = [], [], []
    for y in years:
        g = panel[panel.year == y].set_index("district_id").reindex(units.district_id)
        xs.append(((node_input(g) - mean) / std).clip(-5, 5).fillna(0).to_numpy(np.float32))
        t = np.log1p(g[["target_homicide", "target_violent"]].to_numpy(np.float32))
        ms.append(np.isfinite(t).all(1) & g.homicide_rate_t2.notna().to_numpy()); ts.append(np.nan_to_num(t))
    return torch.tensor(np.stack(xs)), torch.tensor(np.stack(ts)), torch.tensor(np.stack(ms))


def fit_gcn(panel, units, a_hat, fit_years, val_years, seed: int, epochs: int = 300, patience: int = 60):
    """fit_years / val_years are FEATURE years t."""
    fx = node_input(panel[panel.year.isin(fit_years)])
    mean, std = fx.mean(), fx.std().replace(0, 1)
    X, T, M = tensors(panel, units, fit_years, mean, std)
    Xv, Tv, Mv = tensors(panel, units, val_years, mean, std)
    torch.manual_seed(seed)
    m = GCN(X.shape[-1]); opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        m.train(); opt.zero_grad()
        loss = ((m(X, a_hat) - T)[M] ** 2).mean(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = ((m(Xv, a_hat) - Tv)[Mv] ** 2).mean().item()
        if v < best - 1e-5:
            best, state, wait = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        elif (wait := wait + 1) >= patience:
            break
    m.load_state_dict(state); m.eval()
    return m, mean, std


def gcn_scores(fitted, panel, units, a_hat, years) -> pd.DataFrame:
    m, mean, std = fitted
    X, _, _ = tensors(panel, units, years, mean, std)
    with torch.no_grad():
        p = m(X, a_hat).numpy()
    return pd.concat([pd.DataFrame(p[i], columns=GCN_PRED).assign(district_id=units.district_id.values, year=y) for i, y in enumerate(years)])


def oof_gcn_scores(panel, units, a_hat, fit_years, seed: int, folds: int = 4) -> pd.DataFrame:
    """Out-of-fold graph scores for the rows XGBoost trains on: each year is scored by a network that never saw it.
    (Without this the scores look better in training than they are on new years.)"""
    fit_years = np.array(sorted(fit_years))
    parts = [f for f in np.array_split(np.random.default_rng(seed).permutation(fit_years), min(folds, len(fit_years))) if len(f)]
    out = []
    for i, held in enumerate(parts):
        rest = [y for y in fit_years if y not in held]
        stop = parts[(i + 1) % len(parts)]           # one other fold is used for early stopping
        fit = [y for y in rest if y not in stop] or rest
        out.append(gcn_scores(fit_gcn(panel, units, a_hat, fit, list(stop), seed), panel, units, a_hat, list(held)))
    return pd.concat(out)


# ------------------------------------------------------------------ boosted trees
XGB = dict(n_estimators=1500, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0)


def fit_xgb(train, val, feats, target, seed, n_jobs=1):
    m = XGBRegressor(**XGB, random_state=seed, n_jobs=n_jobs, early_stopping_rounds=80)
    m.fit(train[feats], np.log1p(train[target]), eval_set=[(val[feats], np.log1p(val[target]))], verbose=False)
    return m


def risk_band(rate: pd.Series, cuts: dict) -> pd.Series:
    return pd.cut(rate, [-np.inf, cuts["p40"], cuts["p75"], cuts["p90"], np.inf], labels=["Low", "Medium", "High", "Very high"])
