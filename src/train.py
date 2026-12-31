"""Final dashboard model: fusion (XGBoost + neighbours' rates + graph network), trained on every labelled year
(targets 2004-2014 and 2020-2022), forecasting 2023 from 2022. Accuracy claims come from experiments.py, not from here."""
from __future__ import annotations

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import shap
from xgboost import XGBRegressor

from model_lib import (ARTIFACTS, CENSUS, GCN_PRED, HISTORY, SPATIAL, TARGETS, XGB, adjacency, build_panel, fit_gcn, fit_xgb,
                       gcn_scores, load_inputs, norm_adj, oof_gcn_scores, risk_band, usable)

warnings.filterwarnings("ignore")
SEED, LAST = 0, 2022


def main() -> None:
    units, census, dy, edges = load_inputs()
    a = adjacency(units, edges); a_hat = norm_adj(a)
    panel = build_panel(units, census, dy, a, lambda t: 2001 if t <= 2013 else 2011)
    lab = usable(panel)
    years = sorted(lab.year.unique()); fit_t, val_t = years[:-1], years[-1:]
    gcn = fit_gcn(panel, units, a_hat, fit_t, val_t, SEED)
    full = lab.merge(pd.concat([oof_gcn_scores(panel, units, a_hat, fit_t, SEED), gcn_scores(gcn, panel, units, a_hat, val_t)]), on=["district_id", "year"])
    now = usable(panel[panel.year == LAST], need_target=False).merge(gcn_scores(gcn, panel, units, a_hat, [LAST]), on=["district_id", "year"])
    feats = CENSUS + HISTORY + SPATIAL + GCN_PRED
    models, cuts = {}, {}
    out = now[["district_id", "state", "district", "homicide_rate_t", "violent_rate_t"]].merge(
        units[["district_id", "latitude", "longitude", "pop_2011", "annual_growth"]], on="district_id")
    out["population_2023"] = out.pop_2011 * out.annual_growth ** 12
    for t in TARGETS:
        y = f"target_{t}"
        n = fit_xgb(full[full.year < val_t[0]], full[full.year == val_t[0]], feats, y, SEED, n_jobs=8).best_iteration + 1
        m = XGBRegressor(**{**XGB, "n_estimators": n}, random_state=SEED, n_jobs=8).fit(full[feats], np.log1p(full[y]))
        models[t] = m
        out[f"pred_{t}_rate"] = np.expm1(m.predict(now[feats])).clip(0)
        q = out[f"pred_{t}_rate"].quantile
        cuts[t] = {"p40": float(q(.4)), "p75": float(q(.75)), "p90": float(q(.9))}
        out[f"{t}_risk"] = risk_band(out[f"pred_{t}_rate"], cuts[t]).astype(str)
        out[f"pred_{t}_count"] = out[f"pred_{t}_rate"] * out.population_2023 / 1e5
        sv = shap.TreeExplainer(m).shap_values(now[feats])
        pd.DataFrame(sv, columns=feats).assign(district_id=now.district_id.values).to_csv(ARTIFACTS / f"shap_{t}.csv", index=False)
        pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False).to_csv(ARTIFACTS / f"shap_global_{t}.csv", index=False)
    out.drop(columns=["pop_2011", "annual_growth"]).to_csv(ARTIFACTS / "district_forecast.csv", index=False)
    with open(ARTIFACTS / "app_bundle.pkl", "wb") as fh:
        pickle.dump({"models": models, "features": feats, "gcn_state": gcn[0].state_dict(), "gcn_mean": gcn[1], "gcn_std": gcn[2],
                     "panel_now": panel[panel.year == LAST], "cuts": cuts}, fh)
    s = {"districts": len(units), "labelled_district_years": len(lab), "directed_edges": len(edges), "features": len(feats),
         "feature_year": LAST, "forecast_year": LAST + 1, "trees": {t: m.n_estimators for t, m in models.items()}}
    (ARTIFACTS / "run_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8"); print(s)
    for t in TARGETS:
        print(out.nlargest(5, f"pred_{t}_rate")[["district", "state", f"{t}_rate_t", f"pred_{t}_rate"]].round(2).to_string(index=False), "\nTotal expected", round(out[f"pred_{t}_count"].sum()))


if __name__ == "__main__":
    main()
