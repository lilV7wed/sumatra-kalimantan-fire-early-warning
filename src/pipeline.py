"""
Fire-episode early warning for Sumatra and Kalimantan.
Weekly 1-degree grid cells, VIIRS (SNPP) hotspots + local rainfall + ENSO/IOD.

Run:  python3 -I pipeline.py <data_dir> <out_dir>

Choices fixed BEFORE looking at test results (see README):
  episode  = >= K_EP (10) hotspots in the 2-week window starting LEAD weeks ahead
  lead     = 1 (main), 3, 5, 7 weeks (sensitivity)
  split    = train 2012-2019 | valid 2020-2021 | test 2022-2025 (2-week purge gaps)
  cells    = 1-degree cells with >= 150 hotspots in the TRAIN years only
  models   = LogReg, RandomForest, HistGradientBoosting; threshold tuned on valid
"""
import sys, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, f1_score, precision_score, recall_score
warnings.filterwarnings("ignore")

D, O = sys.argv[1], sys.argv[2]
K_EP = 10
LEADS = [1, 3, 5, 7]
SEED = 42
TRAIN_END, VALID_END = "2019-12-31", "2021-12-31"
PURGE_WEEKS = 2
rng = np.random.default_rng(SEED)

# ------------------------------------------------------------------ load
fire = pd.read_csv(f"{D}/firms_viirs_cells_daily.csv", parse_dates=["date"])
wx = pd.read_csv(f"{D}/openmeteo_daily.csv", parse_dates=["date"])
sites = pd.read_csv(f"{D}/weather_sites.csv")
oni = pd.read_csv(f"{D}/oni_2011_2026.csv")
dmi = pd.read_csv(f"{D}/dmi_2011_2026.csv")
log = {"fire_rows": int(len(fire)), "hotspots": int(fire["count"].sum())}

# ------------------------------------------------------------------ weekly cell panel
fire["week"] = fire["date"].dt.to_period("W-SUN").dt.start_time      # Monday
wk = fire.groupby(["lat", "lon", "region", "week"]).agg(cnt=("count", "sum"), frp=("frp_sum", "sum")).reset_index()
weeks = pd.date_range("2012-01-23", "2025-12-29", freq="7D")        # Mondays, first full week .. last
cells = wk[["lat", "lon", "region"]].drop_duplicates().reset_index(drop=True)
# keep cells that matter, decided on TRAIN years only
trn_tot = wk[wk.week <= TRAIN_END].groupby(["lat", "lon"])["cnt"].sum()
keep = trn_tot[trn_tot >= 150].index
cells = cells.set_index(["lat", "lon"]).loc[keep].reset_index()
log["cells_kept"] = int(len(cells)); log["cells_seen"] = int(wk[["lat","lon"]].drop_duplicates().shape[0])
idx = pd.MultiIndex.from_product([range(len(cells)), weeks], names=["cid", "week"])
P = pd.DataFrame(index=idx).reset_index()
P = P.join(cells[["lat", "lon", "region"]], on="cid")
P = P.merge(wk, on=["lat", "lon", "region", "week"], how="left")
P[["cnt", "frp"]] = P[["cnt", "frp"]].fillna(0)
P = P.sort_values(["cid", "week"]).reset_index(drop=True)
log["panel_rows"] = int(len(P))

# ------------------------------------------------------------------ nearest weather site (same region)
def nearest(r):
    s = sites[sites.region == r.region]
    d = (s.lat - r.lat) ** 2 + (s.lon - r.lon) ** 2
    return s.loc[d.idxmin(), "site"]
cells["site"] = cells.apply(nearest, axis=1)
P["site"] = P.cid.map(cells.site)

# ------------------------------------------------------------------ weather features (daily -> week end Sunday)
W = []
doy_clim = None
for s, g in wx.groupby("site"):
    g = g.sort_values("date").set_index("date").asfreq("D")
    g[["precip_mm", "temp_c", "rh_pct"]] = g[["precip_mm", "temp_c", "rh_pct"]].interpolate(limit=5)
    p = g.precip_mm
    out = pd.DataFrame(index=g.index)
    for n in (14, 30, 60, 90):
        out[f"rain{n}"] = p.rolling(n, min_periods=n).sum()
    wet = (p >= 5).astype(int)
    last_wet = pd.Series(np.where(wet == 1, np.arange(len(g)), np.nan), index=g.index).ffill()
    out["dry_streak"] = (np.arange(len(g)) - last_wet).clip(upper=90).fillna(90)
    out["temp14"] = g.temp_c.rolling(14, min_periods=10).mean()
    out["rh14"] = g.rh_pct.rolling(14, min_periods=10).mean()
    # 30-day rain anomaly vs day-of-year climatology of TRAIN years only (no look-ahead)
    r30 = out["rain30"]
    tr = r30[(r30.index.year >= 2012) & (r30.index.year <= 2019)]
    clim = tr.groupby(tr.index.dayofyear).mean().rolling(15, center=True, min_periods=1).mean()
    out["rain_anom30"] = r30 - r30.index.dayofyear.map(clim).values
    out["rain_ratio30"] = r30 / (r30.index.dayofyear.map(clim).values + 10)
    out["site"] = s
    W.append(out.reset_index())
W = pd.concat(W)
W["week"] = W["date"] - pd.to_timedelta(6, unit="D")      # Sunday -> Monday of same week
W = W[W["date"].dt.dayofweek == 6].drop(columns="date")
P = P.merge(W, on=["site", "week"], how="left")

# ------------------------------------------------------------------ climate drivers (lagged: only released info)
on = {"DJF":1,"JFM":2,"FMA":3,"MAM":4,"AMJ":5,"MJJ":6,"JJA":7,"JAS":8,"ASO":9,"SON":10,"OND":11,"NDJ":12}
oni["month"] = oni.season.map(on)
oni["per"] = pd.PeriodIndex(oni.year.astype(str) + "-" + oni.month.astype(str).str.zfill(2), freq="M")
dmi["per"] = pd.PeriodIndex(dmi.year.astype(str) + "-" + dmi.month.astype(str).str.zfill(2), freq="M")
o = oni.set_index("per").anom; d = dmi.set_index("per").dmi
wend = (P.week + pd.to_timedelta(6, unit="D")).dt.to_period("M")
P["oni_lag2"] = (wend - 2).map(o)         # ONI season centred 2 months earlier
P["oni_chg3"] = P["oni_lag2"] - (wend - 5).map(o)
P["dmi_lag1"] = (wend - 1).map(d)
P["dmi_lag2"] = (wend - 2).map(d)

# ------------------------------------------------------------------ fire-history features
g = P.groupby("cid")
P["lc"] = np.log1p(P.cnt)
for k in (1, 2, 4, 8, 26):
    P[f"fire_sum{k}"] = np.log1p(g.cnt.transform(lambda x: x.rolling(k, min_periods=k).sum()))
P["fire_lag1"] = g.lc.shift(1)
P["frp_mean4"] = np.log1p(g.frp.transform(lambda x: x.rolling(4, min_periods=4).sum()) /
                          (g.cnt.transform(lambda x: x.rolling(4, min_periods=4).sum()) + 1))
reg = P.groupby(["region", "week"]).cnt.sum().rename("reg_cnt").reset_index()
reg["reg_sum2"] = np.log1p(reg.groupby("region").reg_cnt.transform(lambda x: x.rolling(2, min_periods=2).sum()))
P = P.merge(reg[["region", "week", "reg_sum2"]], on=["region", "week"], how="left")
P["is_kal"] = (P.region == "K").astype(int)
P["weeks_since_fire"] = g.cnt.transform(lambda x: (x > 0).astype(int).groupby((x > 0).cumsum()).cumcount()).clip(upper=52)

# ------------------------------------------------------------------ seasonal climatology (TRAIN years only)
P["wk_of_year"] = P.week.dt.isocalendar().week.astype(int).clip(upper=52)
trn = P[P.week <= TRAIN_END]
cl = trn.groupby(["cid", "wk_of_year"]).cnt.mean().rename("cell_clim").reset_index()
# smooth over +-2 weeks (circular)
def smooth(df):
    v = df.set_index("wk_of_year").cell_clim.reindex(range(1, 53)).fillna(0).values
    ext = np.r_[v[-2:], v, v[:2]]
    sm = np.convolve(ext, np.ones(5) / 5, mode="valid")
    return pd.DataFrame({"wk_of_year": range(1, 53), "cell_clim": np.log1p(sm)})
cl = cl.groupby("cid").apply(smooth).reset_index(level=0).reset_index(drop=True)
P = P.merge(cl, on=["cid", "wk_of_year"], how="left")
P["wk_sin"] = np.sin(2 * np.pi * P.wk_of_year / 52); P["wk_cos"] = np.cos(2 * np.pi * P.wk_of_year / 52)

FIRE = ["fire_lag1", "fire_sum1", "fire_sum2", "fire_sum4", "fire_sum8", "fire_sum26", "frp_mean4", "reg_sum2", "weeks_since_fire", "is_kal"]
SEAS = ["cell_clim", "wk_sin", "wk_cos"]
WEA = ["rain14", "rain30", "rain60", "rain90", "dry_streak", "rain_anom30", "rain_ratio30", "temp14", "rh14"]
CLI = ["oni_lag2", "oni_chg3", "dmi_lag1", "dmi_lag2"]
SETS = {"A_fire": FIRE, "B_+season": FIRE + SEAS, "C_+weather": FIRE + SEAS + WEA, "D_+ENSO/IOD": FIRE + SEAS + WEA + CLI}
GROUPS = {"fire history": FIRE, "seasonal climatology": SEAS, "local rainfall/weather": WEA, "ENSO + IOD": CLI}

# ------------------------------------------------------------------ targets for every lead
for L in LEADS:
    fut = sum(g.cnt.shift(-(L + j)) for j in range(2))
    P[f"y{L}"] = (fut >= K_EP).astype(float).where(fut.notna())
P["y_sev"] = ((sum(g.cnt.shift(-(1 + j)) for j in range(2))) >= 50).astype(float).where(g.cnt.shift(-2).notna())
P = P.dropna(subset=FIRE + SEAS + WEA + CLI).reset_index(drop=True)
P.to_csv(f"{O}/model_table.csv", index=False)

def split(L):
    t0, t1 = pd.Timestamp(TRAIN_END), pd.Timestamp(VALID_END)
    gap = pd.Timedelta(weeks=PURGE_WEEKS + L)
    tr = P[P.week <= t0 - gap]
    va = P[(P.week > t0) & (P.week <= t1 - gap)]
    te = P[P.week > t1]
    return tr, va, te

def models():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")),
        "RandForest": RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=20, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED),
        "GradBoost": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0, random_state=SEED),
    }

def best_thr(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / (p + r + 1e-12)
    return float(t[np.nanargmax(f[:-1])])

def block_boot(te, a, b, ycol, n=1000):
    """Month-block bootstrap of PR-AUC(a) - PR-AUC(b) on the test set."""
    m = te.week.dt.to_period("M").astype(str).values
    um = np.unique(m); ix = {k: np.where(m == k)[0] for k in um}
    y = te[ycol].values; out = []
    for _ in range(n):
        pick = np.concatenate([ix[k] for k in rng.choice(um, len(um))])
        if y[pick].sum() < 5: continue
        out.append(average_precision_score(y[pick], a[pick]) - average_precision_score(y[pick], b[pick]))
    return float(np.mean(out)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

# ------------------------------------------------------------------ run
metrics, boots, preds_keep = [], [], {}
for L in LEADS:
    ycol = f"y{L}"
    tr, va, te = split(L)
    tr, va, te = tr.dropna(subset=[ycol]), va.dropna(subset=[ycol]), te.dropna(subset=[ycol])
    prev = {"train": tr[ycol].mean(), "valid": va[ycol].mean(), "test": te[ycol].mean()}
    log[f"prevalence_lead{L}"] = {k: round(float(v), 4) for k, v in prev.items()}
    # baselines
    base = {"prevalence": np.full(len(te), prev["train"]),
            "persistence": te["fire_sum2"].values,
            "climatology": te["cell_clim"].values}
    for nm, s in base.items():
        thr = best_thr(va[ycol], {"prevalence": np.full(len(va), prev["train"]), "persistence": va.fire_sum2.values, "climatology": va.cell_clim.values}[nm]) if nm != "prevalence" else 0.5
        yhat = (s >= thr).astype(int) if nm != "prevalence" else np.ones(len(te), int)
        metrics.append(dict(lead=L, set=nm, model="baseline", pr_auc=average_precision_score(te[ycol], s),
                            roc_auc=roc_auc_score(te[ycol], s) if nm != "prevalence" else 0.5,
                            f1=f1_score(te[ycol], yhat), precision=precision_score(te[ycol], yhat, zero_division=0),
                            recall=recall_score(te[ycol], yhat), n_test=len(te), prev_test=prev["test"]))
    sc = {}
    for sn, feats in SETS.items():
        for mn, mdl in models().items():
            mdl.fit(tr[feats], tr[ycol])
            sv = mdl.predict_proba(va[feats])[:, 1]; st = mdl.predict_proba(te[feats])[:, 1]
            thr = best_thr(va[ycol], sv); yhat = (st >= thr).astype(int)
            sc[(sn, mn)] = st
            metrics.append(dict(lead=L, set=sn, model=mn, pr_auc=average_precision_score(te[ycol], st),
                                roc_auc=roc_auc_score(te[ycol], st), f1=f1_score(te[ycol], yhat),
                                precision=precision_score(te[ycol], yhat, zero_division=0), recall=recall_score(te[ycol], yhat),
                                n_test=len(te), prev_test=prev["test"], thr=thr))
    # bootstrap on GradBoost + RandForest
    for mn in ("GradBoost", "RandForest"):
        for a, b in [("B_+season", "A_fire"), ("C_+weather", "B_+season"), ("D_+ENSO/IOD", "C_+weather"), ("D_+ENSO/IOD", "B_+season")]:
            mu, lo, hi = block_boot(te, sc[(a, mn)], sc[(b, mn)], ycol)
            boots.append(dict(lead=L, model=mn, comparison=f"{a} vs {b}", d_pr_auc=mu, ci_lo=lo, ci_hi=hi))
    if L == 1:
        # keep lead-1 predictions for figures / regime analysis
        te2 = te[["cid", "week", "lat", "lon", "region", "cnt", ycol, "oni_lag2"]].copy()
        for (sn, mn), s in sc.items():
            if mn == "GradBoost": te2[f"p_{sn}"] = s
        te2["p_persistence"] = te.fire_sum2.values; te2["p_climatology"] = te.cell_clim.values
        te2.to_csv(f"{O}/test_predictions_lead1.csv", index=False)
        # grouped permutation importance (GradBoost, full model D) on test
        feats = SETS["D_+ENSO/IOD"]; mdl = models()["GradBoost"].fit(tr[feats], tr[ycol])
        base_ap = average_precision_score(te[ycol], mdl.predict_proba(te[feats])[:, 1]); imp = []
        for gname, cols in GROUPS.items():
            drops = []
            for _ in range(10):
                Xp = te[feats].copy(); perm = rng.permutation(len(Xp))
                Xp[cols] = Xp[cols].values[perm]
                drops.append(base_ap - average_precision_score(te[ycol], mdl.predict_proba(Xp)[:, 1]))
            imp.append(dict(group=gname, drop_pr_auc=float(np.mean(drops)), sd=float(np.std(drops))))
        pd.DataFrame(imp).to_csv(f"{O}/group_importance.csv", index=False)
        # severe-episode target (>= 50 hotspots), lead 1
        ts = tr.dropna(subset=["y_sev"]); vs = va.dropna(subset=["y_sev"]); tes = te.dropna(subset=["y_sev"])
        sev = []
        for sn in ("A_fire", "B_+season", "D_+ENSO/IOD"):
            feats = SETS[sn]; mdl = models()["GradBoost"].fit(ts[feats], ts.y_sev)
            sev.append(dict(set=sn, pr_auc=average_precision_score(tes.y_sev, mdl.predict_proba(tes[feats])[:, 1]), prev_test=tes.y_sev.mean()))
        pd.DataFrame(sev).to_csv(f"{O}/severe_episode_lead1.csv", index=False)

M = pd.DataFrame(metrics); M.to_csv(f"{O}/metrics_test.csv", index=False)
B = pd.DataFrame(boots); B.to_csv(f"{O}/bootstrap_dpr_auc.csv", index=False)
json.dump(log, open(f"{O}/data_quality_log.json", "w"), indent=2)
print(json.dumps(log, indent=1))
print(M[M.model.isin(["baseline", "GradBoost"])].pivot_table(index="set", columns="lead", values="pr_auc").round(3))
print(B[B.model == "GradBoost"].round(3).to_string())
