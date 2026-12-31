"""Build one consistent district panel on fixed Census 2001 boundaries.

Inputs (data/raw)
  ncrb_district_ipc_2001_2012.csv, ncrb_ipc_2013.csv, ncrb_ipc_2014.csv   main study period
  ncrb_district_ipc_2017_onwards.csv                                      later check, 2017-2022 (no 2015-2016 file)
  census_2001_districts.csv, india-districts-census-2011.csv
  india_district_geohacker.geojson                                        district polygons (GADM)
Outputs (data/processed)
  units.csv, census_features.csv (district x census year), district_year.csv, districts.geojson, edges.csv, match_report.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import mapping, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

from crosswalk import Crosswalk, clean, state_key

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
COUNTS = ["murder", "culpable", "attempt", "rape", "kidnap", "dacoity", "robbery", "riots", "hurt", "dowry", "arson"]
HOMICIDE = ["murder", "culpable"]          # murder + culpable homicide not amounting to murder
# "Hurt" is left out: its counting changes in the 2014 and 2017+ files (332k cases in 2013, 209k in 2014, 493k in 2017)
VIOLENT = [c for c in COUNTS if c != "hurt"]
MISSING_2001 = [("andhra pradesh", "East Godavari"), ("manipur", "Senapati"), ("orissa", "Anugul")]  # rows absent from the 2001 file


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[^0-9.\-]", "", regex=True).replace({"": None, "-": None}), errors="coerce")


# ------------------------------------------------------------------ census
def census_2001() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    c = pd.read_csv(RAW / "census_2001_districts.csv")
    name = c.District.str.replace(r"^District\s+", "", regex=True).str.replace(r",.*$", "", regex=True)
    c["district"] = name.str.replace(r"\s*\(\d+\)\s*$", "", regex=True).str.replace("*", "", regex=False).str.strip()
    c["district"] = c.district.replace({"Twenty Four Parganas": "South Twenty Four Parganas", "Mumbai (Suburban)": "Mumbai"})
    st = c.District.str.extract(r", (.*?) \(\d+\)")[0]
    c["state_key"] = [state_key(s) if isinstance(s, str) else state_key(code) for s, code in zip(st, c.State)]
    c.loc[c.state_key == "delhi", "district"] = "Delhi"
    df = pd.DataFrame({
        "unit": c.state_key + "|" + c.district, "pop": num(c.Persons), "male": num(c.Males), "female": num(c.Females),
        "rural": num(c.Rural).fillna(0), "literate": num(c["Persons..literate"]), "f_literate": num(c["Females..Literate"]),
        "graduates": num(c["Graduate.and.Above"]), "educated": num(c["Total.Educated"]), "workers": num(c["Total.workers"]),
        "marginal": num(c["Marginal.workers"]), "households": num(c["Number.of.households"]), "growth": num(c["Growth..1991...2001."]),
    })
    df["pop_prev"] = df["pop"] / (1 + df.growth / 100)
    g = df.drop(columns="growth").groupby("unit").sum(min_count=1)
    g["urban_share"] = 100 * (1 - g.rural / g["pop"])
    units: dict[str, list[str]] = {}
    for u in list(g.index) + [f"{s}|{d}" for s, d in MISSING_2001]:
        s, d = u.split("|")
        units.setdefault(s, []).append(d)
    return g, units


def census_2011(xw: Crosswalk) -> tuple[pd.DataFrame, list[str]]:
    c = pd.read_csv(RAW / "india-districts-census-2011.csv")
    c["unit"] = [xw.unit(s, d) for s, d in zip(c["State name"], c["District name"])]
    bad = c[c.unit.isna()]["District name"].tolist()
    ren = {"Population": "pop", "Male": "male", "Female": "female", "Literate": "literate", "Female_Literate": "f_literate",
           "Graduate_Education": "graduates", "Total_Education": "educated", "Workers": "workers", "Marginal_Workers": "marginal",
           "Households": "households", "Urban_Households": "urban_hh"}
    g = c.rename(columns=ren).groupby("unit")[list(ren.values())].sum()
    g["urban_share"] = 100 * g.urban_hh / g.households
    return g, bad


def census_features(g: pd.DataFrame, area: pd.Series, year: int) -> pd.DataFrame:
    """Indicators that are comparable in BOTH censuses (2011 household and graduate counts are not). Religion and caste are left out on purpose (see report, Ethics)."""
    return pd.DataFrame({
        "census_year": year, "log_pop_density": np.log1p(g["pop"] / area.reindex(g.index)), "sex_ratio": 1000 * g.female / g.male,
        "literacy_rate": 100 * g.literate / g["pop"], "female_literacy_rate": 100 * g.f_literate / g.female,
        "worker_share": 100 * g.workers / g["pop"],
        "marginal_worker_share": 100 * g.marginal / g.workers, "urban_share": g.urban_share,
        "pop_growth_decade": 100 * (g["pop"] / g.pop_prev - 1),
    }, index=g.index)


# ------------------------------------------------------------------ geometry
def geometry(xw: Crosswalk):
    gj = json.loads((RAW / "india_district_geohacker.geojson").read_text(encoding="utf-8"))
    parts, bad = {}, []
    for f in gj["features"]:
        p = f["properties"]
        name = "Diu" if (p["NAME_1"], p["NAME_2"]) == ("Daman and Diu", "Junagadh") else p["NAME_2"]
        u = xw.unit(p["NAME_1"], name)
        if u is None:
            bad.append(f"{p['NAME_1']}: {name}"); continue
        g = shape(f["geometry"]).simplify(0.005, preserve_topology=True)
        parts.setdefault(u, []).append(g if g.is_valid else g.buffer(0))
    return {u: unary_union(gs) for u, gs in parts.items()}, bad


def edges_from(units: pd.DataFrame, polys: dict) -> pd.DataFrame:
    """Districts that share a border. Islands / enclaves with no neighbour are linked to their 2 nearest districts."""
    ids = units.set_index("unit").district_id
    names = [u for u in units.unit if u in polys]
    geoms = [polys[u] for u in names]
    tree, edges = STRtree(geoms), set()
    for i, g in enumerate(geoms):
        for j in tree.query(g.buffer(0.02)):
            if j != i and geoms[j].distance(g) < 0.02:
                edges.add((int(ids[names[i]]), int(ids[names[j]])))
    linked = {a for a, _ in edges}
    xy = units[["latitude", "longitude"]].to_numpy()
    for k, did in enumerate(units.district_id):
        if did not in linked and np.isfinite(xy[k]).all():
            d = ((xy - xy[k]) ** 2).sum(1); d[k] = np.inf
            for j in np.argsort(d)[:2]:
                o = int(units.district_id.iloc[j]); edges |= {(int(did), o), (o, int(did))}
    return pd.DataFrame(sorted(edges), columns=["src", "dst"])


# ------------------------------------------------------------------ crime
def load_crime() -> pd.DataFrame:
    a = pd.concat([pd.read_csv(RAW / "ncrb_district_ipc_2001_2012.csv"), pd.read_csv(RAW / "ncrb_ipc_2013.csv")])
    old = pd.DataFrame({
        "state": a["STATE/UT"], "name": a.DISTRICT, "alt": a.DISTRICT, "year": a.YEAR, "murder": a.MURDER, "culpable": a["CULPABLE HOMICIDE NOT AMOUNTING TO MURDER"],
        "attempt": a["ATTEMPT TO MURDER"], "rape": a.RAPE, "kidnap": a["KIDNAPPING & ABDUCTION"], "dacoity": a.DACOITY, "robbery": a.ROBBERY, "riots": a.RIOTS,
        "hurt": a["HURT/GREVIOUS HURT"], "dowry": a["DOWRY DEATHS"], "arson": a.ARSON, "ipc": a["TOTAL IPC CRIMES"]})
    b = pd.read_csv(RAW / "ncrb_ipc_2014.csv")
    y14 = pd.DataFrame({
        "state": b["States/UTs"], "name": b.District, "alt": b.District, "year": b.Year, "murder": b.Murder, "culpable": b["Culpable Homicide not amounting to Murder"],
        "attempt": b["Attempt to commit Murder"], "rape": b.Rape, "kidnap": b["Kidnapping & Abduction_Total"], "dacoity": b.Dacoity, "robbery": b.Robbery, "riots": b.Riots,
        "hurt": b["Hurt"] + b["Grievous Hurt"], "dowry": b["Dowry Deaths"], "arson": b.Arson, "ipc": np.nan})  # 2014 file has no IPC total
    n = pd.read_csv(RAW / "ncrb_district_ipc_2017_onwards.csv")
    cols = n.columns
    hurt = [c for c in cols if c.startswith(("vlntrly_caus", "grvus_hrt")) and "rsh_nglgnt" not in c] + ["hrt_endgrng_lf_safety", "other_simple_hurt", "other_grievous_hurt", "acid_attack"]
    kid = ["missing_child_kidnpd", "other_kidnp_abduc", "kidnp_abdctn_begging", "kidnp_abdctn_murder", "kidnapping_for_ransom", "kidnp_abdctn_marrg", "other_kidnp_abduc_sec_365_369"]
    riot = [c for c in cols if c.startswith(("rioting", "riot_"))] + ["other_rioting"]
    # disobedience of public orders is left out of the total: it exploded with the 2020 lockdown rules
    total = [c for c in cols[7:] if c != "disbnc_ordr_prmlgtd_pblc_srvnt"]
    new = pd.DataFrame({
        "state": n.state_name, "name": n.registration_circles, "alt": n.district_name, "year": n.year, "murder": n.murder, "culpable": n.clpbl_hmcrd_not_amt_murder,
        "attempt": n.atmpt_cmmt_murder, "rape": n.rape, "kidnap": n[kid].sum(axis=1), "dacoity": n.dacoity + n.dacoity_with_murder, "robbery": n.robbery,
        "riots": n[riot].sum(axis=1), "hurt": n[hurt].sum(axis=1), "dowry": n.dowry_deaths, "arson": n.arson, "ipc": n[total].sum(axis=1)})
    return pd.concat([old, y14, new], ignore_index=True)


def crime_panel(xw: Crosswalk) -> tuple[pd.DataFrame, dict]:
    a = load_crime()
    a = a[~a.name.astype(str).str.contains("total", case=False)]
    a["unit"] = [xw.unit(s, n) or (xw.unit(s, alt) if xw.is_territorial(n) else None) for s, n, alt in zip(a.state, a.name, a.alt)]
    lost = a[a.unit.isna()]
    unknown = sorted({f"{s}: {n}" for s, n in zip(lost.state, lost.name) if xw.is_territorial(n)})
    cover = 1 - lost.groupby("year")[HOMICIDE].sum().sum(axis=1) / a.groupby("year")[HOMICIDE].sum().sum(axis=1)
    p = a.dropna(subset=["unit"]).groupby(["unit", "year"], as_index=False)[COUNTS + ["ipc"]].sum(min_count=1)
    p["homicide_count"], p["violent_count"] = p[HOMICIDE].sum(axis=1), p[VIOLENT].sum(axis=1)
    return p, {"unknown_police_names": unknown, "homicides_mapped_share": cover.round(4).to_dict(),
               "non_territorial_units_dropped": int(lost.name.map(clean).nunique())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    c01, unit_names = census_2001()
    xw = Crosswalk(unit_names)
    c11, bad11 = census_2011(xw)
    polys, bad_geo = geometry(xw)
    units = pd.DataFrame({"unit": sorted(f"{s}|{d}" for s, ds in unit_names.items() for d in ds)})
    units["district_id"] = np.arange(1, len(units) + 1)
    units["state"] = units.unit.str.split("|").str[0].str.title().str.replace(" And ", " and ").replace({"Orissa": "Odisha"})
    units["district"] = units.unit.str.split("|").str[1]
    pt = {u: g.representative_point() for u, g in polys.items()}
    units["latitude"] = [pt[u].y if u in pt else np.nan for u in units.unit]
    units["longitude"] = [pt[u].x if u in pt else np.nan for u in units.unit]
    units["area_km2"] = [polys[u].area * 111.0 ** 2 * np.cos(np.radians(pt[u].y)) if u in polys else np.nan for u in units.unit]
    area = units.set_index("unit").area_km2

    c11["pop_prev"] = c01["pop"].reindex(c11.index)
    feats = pd.concat([census_features(c01, area, 2001), census_features(c11, area, 2011)])
    feats = feats.rename_axis("unit").reset_index().merge(units[["unit", "district_id"]], on="unit").drop(columns="unit")
    units["pop_2001"], units["pop_2011"] = units.unit.map(c01["pop"]), units.unit.map(c11["pop"])
    growth = (units.pop_2011 / units.pop_2001) ** 0.1
    units["annual_growth"] = growth.fillna((units.pop_2011.sum() / units.pop_2001.sum()) ** 0.1)

    dy, rep = crime_panel(xw)
    dy = dy.merge(units[["unit", "district_id", "pop_2011", "annual_growth"]], on="unit")
    # population between / after the two censuses: constant growth rate of that district
    dy["population"] = dy.pop_2011 * dy.annual_growth ** (dy.year - 2011)
    for c, s in [("homicide_count", "homicide"), ("violent_count", "violent"), ("ipc", "ipc"), ("rape", "rape"), ("kidnap", "kidnap"), ("riots", "riots")]:
        dy[f"{s}_rate"] = 1e5 * dy[c] / dy.population
    edges = edges_from(units, polys)

    units.to_csv(OUT / "units.csv", index=False); feats.to_csv(OUT / "census_features.csv", index=False)
    dy.drop(columns=["unit", "pop_2011", "annual_growth"]).to_csv(OUT / "district_year.csv", index=False)
    edges.to_csv(OUT / "edges.csv", index=False)
    ids = units.set_index("unit").district_id
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": int(ids[u]), "properties": {"district_id": int(ids[u])}, "geometry": mapping(g.simplify(0.02, preserve_topology=True))} for u, g in polys.items()]}
    (OUT / "districts.geojson").write_text(json.dumps(fc), encoding="utf-8")
    odd = units[(units.annual_growth > 1.05) | (units.annual_growth < 0.995)]
    rep.update({"districts": len(units), "with_polygon": len(polys), "edges_directed": len(edges), "district_years": len(dy),
                "unmapped_census_2011": bad11, "unmapped_polygons": bad_geo, "units_without_polygon": sorted(set(units.unit) - set(polys)),
                "implausible_population_growth": [f"{u}: {100 * (g ** 10 - 1):.0f}% in 10 yrs" for u, g in zip(odd.unit, odd.annual_growth)]})
    (OUT / "match_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
