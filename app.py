"""Streamlit dashboard: district homicide / violent-crime risk for India with SHAP explanations and what-if inputs.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from model_lib import (ARTIFACTS, GCN, NODE_INPUTS, PRETTY, PROCESSED, add_spatial_lag, adjacency, derive,  # noqa: E402
                       gcn_scores, load_inputs, norm_adj, risk_band)

st.set_page_config(page_title="India Crime Risk (XAI)", layout="wide", page_icon="🗺️")
RISK_COLOURS = {"Low": "#2c7bb6", "Medium": "#fdd835", "High": "#f57c00", "Very high": "#c62828"}
LABEL = {"homicide": "Homicide", "violent": "Violent crime"}
WHATIF = ["literacy_rate", "female_literacy_rate", "worker_share", "marginal_worker_share", "urban_share"]


@st.cache_resource
def load_everything():
    if not (ARTIFACTS / "app_bundle.pkl").exists():
        return None
    with open(ARTIFACTS / "app_bundle.pkl", "rb") as fh:
        bundle = pickle.load(fh)
    units, _, _, edges = load_inputs()
    gcn = GCN(len(NODE_INPUTS))
    gcn.load_state_dict(bundle["gcn_state"])
    gcn.eval()
    adj = adjacency(units, edges)
    bundle.update({
        "units": units, "adj": adj, "a_hat": norm_adj(adj), "gcn": (gcn, bundle["gcn_mean"], bundle["gcn_std"]),
        "forecast": pd.read_csv(ARTIFACTS / "district_forecast.csv"),
        "geojson": json.loads((PROCESSED / "districts.geojson").read_text(encoding="utf-8")),
        "results": pd.read_csv(ARTIFACTS / "experiment_results.csv"),
        "summary": json.loads((ARTIFACTS / "run_summary.json").read_text()),
    })
    import shap
    bundle["explainers"] = {k: shap.TreeExplainer(m) for k, m in bundle["models"].items()}
    return bundle


B = load_everything()
st.title("Explainable Crime-Risk Forecast for Indian Districts")
st.caption("NCRB district crime (2001–2014, 2017–2022) + Census 2001/2011 + district border graph → XGBoost/GCN fusion → SHAP. "
           "Forecast year: 2023, on Census 2001 district boundaries. For research only: it scores areas, never individuals.")
if B is None:
    st.error("Model artefacts not found. Run `python src/prepare_data.py`, `python src/experiments.py`, then `python src/train.py`.")
    st.stop()

forecast, cuts = B["forecast"].copy(), B["cuts"]
poly_ids = {f["id"] for f in B["geojson"]["features"]}

# ------------------------------------------------------------------ inputs
with st.sidebar:
    st.header("1 · Choose what to see")
    target = st.radio("Crime type", ["homicide", "violent"], format_func=LABEL.get, horizontal=True)
    states = ["All India"] + sorted(forecast.state.unique())
    state = st.selectbox("State / UT", states)
    view = st.radio("Colour map by", ["Risk level", "Predicted rate per 100k"], horizontal=False)
    st.header("2 · Pick a district")
    pool = forecast if state == "All India" else forecast[forecast.state == state]
    default = pool.sort_values(f"pred_{target}_count", ascending=False).district.iloc[0]
    names = sorted(pool.district)
    district = st.selectbox("District", names, index=names.index(default))
    row = pool[pool.district == district].iloc[0]
    did = int(row.district_id)

    st.header("3 · What-if scenario")
    st.caption("Change the district's profile or its 2022 crime rates, then press **Predict**. This shows how the **model** reacts, not what a real policy would cause.")
    base_row = B["panel_now"].set_index("district_id").loc[did]
    edits = {}
    for f in WHATIF:
        lo, hi = 0.0, 100.0
        edits[f] = st.slider(PRETTY[f], lo, hi, float(np.clip(base_row[f], lo, hi)), 0.5, key=f"s_{did}_{f}")
    edits["homicide_rate_t"] = st.number_input("Homicide rate in 2022 (per 100k)", 0.0, 200.0, float(base_row.homicide_rate_t), 0.1, key=f"h_{did}")
    edits["violent_rate_t"] = st.number_input("Violent-crime rate in 2022 (per 100k)", 0.0, 2000.0, float(base_row.violent_rate_t), 1.0, key=f"v_{did}")
    run = st.button("Predict", type="primary", width="stretch")


def predict_with_edits(district_id: int, changes: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-run the whole fusion pipeline (GCN over all districts → XGBoost) with one district's inputs edited."""
    p = B["panel_now"].copy()
    i = p.index[p.district_id == district_id][0]
    for k, v in changes.items():
        p.loc[i, k] = v
    p = add_spatial_lag(derive(p), B["units"], B["adj"])   # same code as training: averages, trends, neighbours' rates
    p = p.merge(gcn_scores(B["gcn"], p, B["units"], B["a_hat"], [int(p.year.max())]), on=["district_id", "year"])
    p = p.dropna(subset=["homicide_rate_t"])
    feats = B["features"]
    out = p[["district_id", "district", "state"]].copy()
    shap_rows = {}
    for t, m in B["models"].items():
        out[f"pred_{t}_rate"] = np.expm1(m.predict(p[feats])).clip(0)
        shap_rows[t] = B["explainers"][t].shap_values(p.loc[p.district_id == district_id, feats])[0]
    return out, pd.DataFrame(shap_rows, index=feats)


# ------------------------------------------------------------------ what-if state
key = f"whatif_{did}"
if run:
    with st.spinner("Re-running graph network and XGBoost…"):
        st.session_state[key] = (predict_with_edits(did, edits), dict(edits))
scenario = st.session_state.get(key)

rate_col = f"pred_{target}_rate"
if scenario is not None:
    (new_preds, _), _ = scenario
    forecast = forecast.drop(columns=[rate_col]).merge(new_preds[["district_id", rate_col]], on="district_id", how="left")
    forecast[f"{target}_risk"] = risk_band(forecast[rate_col], cuts[target]).astype(str)
shown = forecast if state == "All India" else forecast[forecast.state == state]

# ------------------------------------------------------------------ headline numbers
r = forecast[forecast.district_id == did].iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{district}: risk level", r[f"{target}_risk"])
orig = B["forecast"].set_index("district_id").loc[did, rate_col]
c2.metric(f"Predicted {LABEL[target].lower()} rate 2023 (per 100k)", f"{r[rate_col]:.2f}",
          delta=f"{r[rate_col] - orig:+.2f} vs. baseline" if scenario else None, delta_color="inverse")
pop = r.population_2023
c3.metric("Expected cases in 2023", f"{r[rate_col] * pop / 1e5:,.0f}")
obs = scenario[1][f"{target}_rate_t"] if scenario else r[f"{target}_rate_t"]
c4.metric("2022 rate used (per 100k)" if scenario else "Observed rate 2022 (per 100k)", f"{obs:.2f}")
if scenario:
    st.info("Map and numbers show your **what-if scenario**. Neighbouring districts can shift too, because the graph "
            "network passes information along district borders. Change district or reload to reset.")

# ------------------------------------------------------------------ map
tab_map, tab_models, tab_about = st.tabs(["🗺️ Risk map", "📊 Model performance", "ℹ️ Data & method"])
with tab_map:
    left, right = st.columns([3, 2])
    with left:
        in_poly = shown[shown.district_id.isin(poly_ids)]
        hover = {"state": True, rate_col: ":.2f", f"{target}_risk": True, "district_id": False}
        if view == "Risk level":
            fig = px.choropleth_map(in_poly, geojson=B["geojson"], locations="district_id", color=f"{target}_risk",
                                    color_discrete_map=RISK_COLOURS, category_orders={f"{target}_risk": list(RISK_COLOURS)},
                                    hover_name="district", hover_data=hover, opacity=0.75)
        else:
            fig = px.choropleth_map(in_poly, geojson=B["geojson"], locations="district_id", color=rate_col,
                                    color_continuous_scale="YlOrRd", hover_name="district", hover_data=hover, opacity=0.8,
                                    range_color=(0, float(shown[rate_col].quantile(0.97))))
        rest = shown[~shown.district_id.isin(poly_ids)]
        if len(rest):  # districts created after the boundary file: drawn as dots
            fig.add_trace(go.Scattermap(lat=rest.latitude, lon=rest.longitude, mode="markers", name="District (no boundary)",
                                        marker=dict(size=9, color=[RISK_COLOURS.get(v, "#999") for v in rest[f"{target}_risk"]]),
                                        text=rest.district + " – " + rest[f"{target}_risk"], hoverinfo="text"))
        fig.add_trace(go.Scattermap(lat=[r.latitude], lon=[r.longitude], mode="markers+text", text=[district],
                                    textposition="top center", marker=dict(size=14, color="black"), name="Selected"))
        zoom, centre = (3.6, {"lat": 22.5, "lon": 80.5}) if state == "All India" else (5.5, {"lat": shown.latitude.mean(), "lon": shown.longitude.mean()})
        fig.update_layout(map_style="carto-positron", map_zoom=zoom, map_center=centre, height=640,
                          margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h", y=1.02, title=None))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader(f"Why is {district} rated {r[f'{target}_risk']}?")
        if scenario:
            sv = scenario[0][1][target]
        else:
            sv = pd.read_csv(ARTIFACTS / f"shap_{target}.csv").set_index("district_id").loc[did]
        top = sv.reindex(sv.abs().sort_values(ascending=False).index).head(10)[::-1]
        bar = go.Figure(go.Bar(x=top.values, y=[PRETTY.get(i, i) for i in top.index], orientation="h",
                               marker_color=["#c62828" if v > 0 else "#2c7bb6" for v in top.values]))
        bar.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=10), xaxis_title="SHAP (red ↑ risk, blue ↓ risk)")
        st.plotly_chart(bar, width="stretch")
        up = [PRETTY.get(i, i) for i in sv.sort_values(ascending=False).head(3).index if sv[i] > 0]
        down = [PRETTY.get(i, i) for i in sv.sort_values().head(2).index if sv[i] < 0]
        st.markdown(f"**Main drivers up:** {', '.join(up) or '—'}  \n**Main drivers down:** {', '.join(down) or '—'}")
        st.subheader("Highest predicted risk" + ("" if state == "All India" else f" in {state}"))
        top_tbl = shown.sort_values(rate_col, ascending=False).head(10)[["district", "state", rate_col, f"{target}_risk"]]
        st.dataframe(top_tbl.rename(columns={rate_col: "rate /100k (2023)", f"{target}_risk": "risk"}).round(2),
                     hide_index=True, width="stretch")
    st.download_button("Download forecast (CSV)", forecast.to_csv(index=False), "district_forecast_2023.csv", "text/csv")

with tab_models:
    for per, head in [("main", "Test years 2009–2014 (each year predicted only from earlier years)"),
                      ("late", "Later check 2020–2022 (models frozen after 2014)")]:
        res = B["results"].query("target == @target and period == @per")
        st.subheader(f"{LABEL[target]} · {head}")
        st.dataframe(res[["name", "RMSE", "MAE", "R2", "Spearman", "Top10_hit"]].rename(columns={"name": "Model", "Top10_hit": "Top-10% hit rate"}).round(3),
                     hide_index=True, width="stretch")
    st.caption("RMSE/MAE are crimes per 100,000 people, averaged over 5 random seeds. Top-10% hit rate = share of the true top-10% districts that the model "
               "also put in its top 10%. The graph network does not clearly improve on simply adding the neighbours' rates.")
    g = pd.read_csv(ARTIFACTS / f"shap_global_{target}.csv").head(15)[::-1]
    st.plotly_chart(px.bar(g, x="mean_abs_shap", y=g.feature.map(lambda f: PRETTY.get(f, f)), orientation="h",
                           title="Global importance (mean |SHAP|), final fusion model", labels={"y": "", "mean_abs_shap": "mean |SHAP|"}),
                    use_container_width="stretch")

with tab_about:
    s = B["summary"]
    st.markdown(f"""
**Data.** NCRB district-wise IPC crimes 2001–2014 and 2017–2022 (no 2015–2016 file was available), Census 2001 and 2011, GADM boundaries.
All years are mapped to {s['districts']} fixed districts based on Census 2001, giving {s['labelled_district_years']:,} labelled district-years.

**Pipeline.**
1. *Crime history*: last 3 years of homicide and violent-crime rates, plus total IPC, rape, kidnapping and riots rates.
2. *Census*: literacy, work, urban share, sex ratio, density and population growth.
3. *Neighbours*: average rates of bordering districts.
4. *Graph network*: a 2-layer GCN on the district border graph ({s['directed_edges']:,} directed links).
5. *Fusion*: XGBoost on all {s['features']} features predicts next year's rate; SHAP explains each district.

Violent crime = homicide, attempt to murder, rape, kidnapping, dacoity, robbery, riots, dowry deaths and arson. "Hurt" is left out because its counting changed.
Risk levels are relative: Very high = top 10% of districts, High = next 15%, Medium = next 35%, Low = the rest.

**Limits.** NCRB counts are *reported* crime, which depends on policing and reporting. Districts created after 2001 are shown inside their main parent district.
Religion and caste are deliberately excluded. No satellite or road data is used. Do not use this to judge any person or community.
""")
