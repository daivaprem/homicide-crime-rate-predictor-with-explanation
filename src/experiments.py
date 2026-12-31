"""Rolling-origin comparison. For every test year Y the models see only targets up to Y-1.

  main period : test years 2009-2014 (6 years x 5 seeds), Census 2001 features only (always already published)
  later check : models trained on targets up to 2014, frozen, then tested on 2020-2022 with Census 2011 features

One process per test year:  python src/experiments.py          (runs all in parallel, then summarises)
"""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model_lib import (ARTIFACTS, CENSUS, GCN_PRED, HISTORY, SPATIAL, TARGETS, adjacency, build_panel, fit_gcn, fit_xgb,
                       gcn_scores, load_inputs, node_input, norm_adj, oof_gcn_scores, usable)

warnings.filterwarnings("ignore")
MAIN_TEST, LATE_TEST, SEEDS = list(range(2009, 2015)), [2020, 2021, 2022], [0, 1, 2, 3, 4]
MODELS = {
    "M1": "Last year's rate (persistence)", "M2": "3-year average", "M3": "Ridge regression", "M4": "Random forest",
    "M5": "XGBoost: census only", "M6": "XGBoost: crime history only", "M7": "XGBoost: census + history",
    "M8": "XGBoost: + neighbours' rates", "M9": "Graph network (GCN) alone", "M10": "Fusion: XGBoost + neighbours + GCN",
}


def run(job: str) -> pd.DataFrame:
    import torch
    torch.set_num_threads(1)
    late = job == "late"
    test_years = LATE_TEST if late else [int(job)]
    first_test = 2015 if late else int(job)
    units, census, dy, edges = load_inputs()
    a = adjacency(units, edges); a_hat = norm_adj(a)
    panel = build_panel(units, census, dy, a, lambda t: 2001 if t <= 2013 else 2011)
    lab = usable(panel)
    fit_t, val_t = list(range(2003, first_test - 2)), [first_test - 2]     # feature years: targets end at first_test-1
    train0, val0, test0 = (lab[lab.year.isin(y)] for y in (fit_t, val_t, [y - 1 for y in test_years]))
    both0 = pd.concat([train0, val0])
    out = []

    def keep(tkey, model, seed, pred):
        out.append(pd.DataFrame({"district_id": test0.district_id.values, "year": test0.target_year.values, "target": tkey, "model": model,
                                 "seed": seed, "pred": np.clip(pred, 0, None), "actual": test0[f"target_{tkey}"].values}))

    base = CENSUS + HISTORY + SPATIAL
    logx = lambda d: pd.concat([node_input(d), np.log1p(d[SPATIAL])], axis=1)
    for t in TARGETS:
        keep(t, "M1", 0, test0[f"{t}_rate_t"].to_numpy()); keep(t, "M2", 0, test0[f"{t}_mean3"].to_numpy())
        r = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0)).fit(logx(both0), np.log1p(both0[f"target_{t}"]))
        keep(t, "M3", 0, np.expm1(r.predict(logx(test0))))
    for s in SEEDS:
        final = fit_gcn(panel, units, a_hat, fit_t, val_t, s)
        oof = oof_gcn_scores(panel, units, a_hat, fit_t, s)
        new = gcn_scores(final, panel, units, a_hat, val_t + [y - 1 for y in test_years])
        k = ["district_id", "year"]
        train, val, test = train0.merge(oof, on=k), val0.merge(new, on=k), test0.merge(new, on=k)
        assert (test.district_id.values == test0.district_id.values).all()
        for i, t in enumerate(TARGETS):
            y = f"target_{t}"
            rf = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(300, min_samples_leaf=3, max_features=0.5, random_state=s, n_jobs=1))
            keep(t, "M4", s, np.expm1(rf.fit(both0[CENSUS + HISTORY], np.log1p(both0[y])).predict(test[CENSUS + HISTORY])))
            for m, f in (("M5", CENSUS), ("M6", HISTORY), ("M7", CENSUS + HISTORY), ("M8", base), ("M10", base + GCN_PRED)):
                keep(t, m, s, np.expm1(fit_xgb(train, val, f, y, s).predict(test[f])))
            keep(t, "M9", s, np.expm1(test[GCN_PRED[i]].to_numpy()))
    return pd.concat(out).assign(period="late" if late else "main")


# ------------------------------------------------------------------ summary
def scores(g: pd.DataFrame) -> pd.Series:
    """Metrics for one model, one seed; ranking metrics are computed inside each year and averaged."""
    e = g.pred - g.actual
    hit = []
    for _, y in g.groupby("year"):
        k = int(round(0.1 * len(y)))
        hit.append(len(set(y.nlargest(k, "pred").district_id) & set(y.nlargest(k, "actual").district_id)) / k)
    return pd.Series({"RMSE": np.sqrt((e ** 2).mean()), "MAE": e.abs().mean(), "R2": 1 - (e ** 2).sum() / ((g.actual - g.actual.mean()) ** 2).sum(),
                      "Spearman": np.mean([spearmanr(y.pred, y.actual).statistic for _, y in g.groupby("year")]), "Top10_hit": np.mean(hit)})


def bootstrap(p: pd.DataFrame, m: str, ref: str, loss: str, n: int = 2000) -> dict:
    """% change in error of m against ref, resampling districts (all years and seeds of a district move together)."""
    e = p[p.model.isin([m, ref])].copy()
    e["l"] = (e.pred - e.actual) ** 2 if loss == "RMSE" else (e.pred - e.actual).abs()
    t = e.groupby(["model", "seed", "district_id"]).l.sum().groupby(level=["model", "district_id"]).mean().unstack(0)
    cnt = p[p.model == ref].groupby("district_id").size().reindex(t.index).to_numpy()
    x, r = t[m].to_numpy(), t[ref].to_numpy()
    f = (lambda v, c: np.sqrt(v.sum(-1) / c.sum(-1))) if loss == "RMSE" else (lambda v, c: v.sum(-1) / c.sum(-1))
    i = np.random.default_rng(0).integers(0, len(x), (n, len(x)))
    d = 100 * (f(x[i], cnt[i]) / f(r[i], cnt[i]) - 1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"model": m, "reference": ref, "metric": loss, "change_%": 100 * (f(x, cnt) / f(r, cnt) - 1), "ci_low": lo, "ci_high": hi, "clear": bool(lo > 0 or hi < 0)}


def summarise() -> None:
    p = pd.read_csv(ARTIFACTS / "rolling_predictions.csv.gz")
    rows, comp, yearly = [], [], []
    for (per, t), g in p.groupby(["period", "target"]):
        s = g.groupby(["model", "seed"]).apply(scores).groupby(level="model").agg(["mean", "std"])
        for m in MODELS:
            rows.append({"period": per, "target": t, "model": m, "name": MODELS[m], **{c: s.loc[m, (c, "mean")] for c in ("RMSE", "MAE", "R2", "Spearman", "Top10_hit")},
                         "RMSE_seed_sd": np.nan_to_num(s.loc[m, ("RMSE", "std")])})
        for m, ref in [(m, "M1") for m in MODELS if m != "M1"] + [("M7", "M6"), ("M8", "M7"), ("M10", "M8"), ("M10", "M7"), ("M10", "M4"), ("M10", "M3"), ("M10", "M2")]:
            comp += [{"period": per, "target": t, **bootstrap(g, m, ref, l)} for l in ("RMSE", "MAE")]
        y = g.assign(se=(g.pred - g.actual) ** 2).groupby(["model", "seed", "year"]).se.mean().pow(0.5).groupby(level=["model", "year"]).mean()
        yearly.append(y.rename("RMSE").reset_index().assign(period=per, target=t))
    pd.DataFrame(rows).round(4).to_csv(ARTIFACTS / "experiment_results.csv", index=False)
    pd.DataFrame(comp).round(3).to_csv(ARTIFACTS / "comparisons.csv", index=False)
    pd.concat(yearly).round(4).to_csv(ARTIFACTS / "rmse_by_year.csv", index=False)
    r, c = pd.DataFrame(rows), pd.DataFrame(comp)
    print(r.drop(columns="name").round(3).to_string()); print(c[c.metric == "RMSE"].round(2).to_string())


if __name__ == "__main__":
    ARTIFACTS.mkdir(exist_ok=True)
    if "--summary" not in sys.argv:
        with ProcessPoolExecutor(7) as ex:
            pd.concat(ex.map(run, [str(y) for y in MAIN_TEST] + ["late"])).to_csv(ARTIFACTS / "rolling_predictions.csv.gz", index=False)
    summarise()
