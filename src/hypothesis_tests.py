"""
Hypothesis tests (Basic Statistics component).  python3 -I hypothesis_tests.py <data_dir> <results_dir>

HYPOTHESES, DIRECTIONS, THRESHOLDS AND TESTS WERE FIXED BEFORE THE FIRST RUN.
alpha = 0.05, Holm correction over the six tests, one-sided where the physical direction is known.

H1  Annual Aug-Oct hotspot total is higher in El Nino years (ASO ONI >= 0.5) than in other years.   Mann-Whitney U (greater)
H2  In Jul-Oct, the 30-day rain anomaly before episode cell-weeks is lower than before non-episode cell-weeks. Mann-Whitney U (less)
H3  In Jul-Oct, P(episode | dry streak >= 30 d) > P(episode | dry streak < 30 d).                      two-proportion z test (greater), odds ratio
H4  Annual Aug-Oct totals differ between Sumatra and Kalimantan (paired by year).                      Wilcoxon signed-rank (two-sided)
H5  Spearman correlation between ASO ONI and annual Aug-Oct total is positive.                         Spearman (greater)
H6  Spearman correlation between Aug-Oct mean DMI (Indian Ocean Dipole) and annual total is positive.  Spearman (greater)
Episode = >= 10 hotspots in the next two weeks (same definition as the forecasting model).
Years 2012-2025 (n = 14). Cell-week tests (H2, H3) are dependent observations, so uncertainty is reported with a year-block bootstrap.
"""
import sys, json, numpy as np, pandas as pd
from scipy import stats
D, R = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(42)

fire = pd.read_csv(f"{D}/firms_viirs_cells_daily.csv", parse_dates=["date"])
oni = pd.read_csv(f"{D}/oni_2011_2026.csv"); dmi = pd.read_csv(f"{D}/dmi_2011_2026.csv")
mt = pd.read_csv(f"{R}/model_table.csv", parse_dates=["week"])

# ---------------- annual Aug-Oct totals
ao = fire[fire.date.dt.month.isin([8, 9, 10])]
ann = ao.groupby([ao.date.dt.year.rename("year"), "region"])["count"].sum().unstack().rename(columns={"S": "sumatra", "K": "kalimantan"})
ann["total"] = ann.sum(axis=1)
ann["oni_aso"] = oni[oni.season == "ASO"].set_index("year").anom.reindex(ann.index)
ann["dmi_aso"] = dmi[dmi.month.isin([8, 9, 10])].groupby("year").dmi.mean().reindex(ann.index)
ann["el_nino"] = ann.oni_aso >= 0.5
ann.to_csv(f"{R}/annual_aug_oct_totals.csv")

res = []
def add(h, desc, test, stat, p, effect, ci=None, n=None):
    res.append(dict(hypothesis=h, description=desc, test=test, statistic=stat, p_value=p, effect=effect, ci95=ci, n=n))

# H1
a, b = ann[ann.el_nino].total, ann[~ann.el_nino].total
u = stats.mannwhitneyu(a, b, alternative="greater")
cles = u.statistic / (len(a) * len(b))
add("H1", "Aug-Oct hotspots higher in El Nino years", "Mann-Whitney U (greater)", float(u.statistic), float(u.pvalue),
    f"P(El Nino year > other year) = {cles:.2f}; medians {a.median():,.0f} vs {b.median():,.0f}", None, f"{len(a)} vs {len(b)} years")
# H2, H3 on Jul-Oct cell-weeks
jo = mt[mt.week.dt.month.isin([7, 8, 9, 10]) & mt.y1.notna()].copy(); jo["year"] = jo.week.dt.year
ep, ne = jo[jo.y1 == 1].rain_anom30, jo[jo.y1 == 0].rain_anom30
u2 = stats.mannwhitneyu(ep, ne, alternative="less"); auc_low = 1 - u2.statistic / (len(ep) * len(ne))   # P(episode week drier)
def boot_auc():
    out = []; yrs = jo.year.unique()
    for _ in range(500):
        s = pd.concat([jo[jo.year == y] for y in rng.choice(yrs, len(yrs))], ignore_index=True)
        x, z = s[s.y1 == 1].rain_anom30.values, s[s.y1 == 0].rain_anom30.values
        if len(x) < 20 or len(z) < 20: continue
        r = stats.rankdata(np.r_[x, z]); out.append(1 - (r[:len(x)].sum() - len(x) * (len(x) + 1) / 2) / (len(x) * len(z)))
    return np.percentile(out, [2.5, 97.5])
lo, hi = boot_auc()
add("H2", "30-day rain anomaly lower before episode weeks (Jul-Oct)", "Mann-Whitney U (less)", float(u2.statistic), float(u2.pvalue),
    f"P(episode week drier than non-episode week) = {auc_low:.3f}; medians {ep.median():.0f} vs {ne.median():.0f} mm",
    f"[{lo:.3f}, {hi:.3f}] (year-block bootstrap)", f"{len(ep):,} vs {len(ne):,} cell-weeks")
jo["dry30"] = jo.dry_streak >= 30
t = pd.crosstab(jo.dry30, jo.y1); p1 = t.loc[True, 1] / t.loc[True].sum(); p0 = t.loc[False, 1] / t.loc[False].sum()
n1, n0 = t.loc[True].sum(), t.loc[False].sum(); pp = (t.loc[True, 1] + t.loc[False, 1]) / (n1 + n0)
z = (p1 - p0) / np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0)); pz = 1 - stats.norm.cdf(z)
orr = (t.loc[True, 1] * t.loc[False, 0]) / (t.loc[True, 0] * t.loc[False, 1])
def boot_or():
    out = []; yrs = jo.year.unique()
    for _ in range(500):
        s = pd.concat([jo[jo.year == y] for y in rng.choice(yrs, len(yrs))], ignore_index=True); tt = pd.crosstab(s.dry30, s.y1)
        try: out.append((tt.loc[True, 1] * tt.loc[False, 0]) / (tt.loc[True, 0] * tt.loc[False, 1]))
        except KeyError: pass
    return np.percentile(out, [2.5, 97.5])
lo, hi = boot_or()
add("H3", "Episode more likely after a dry spell of at least 30 days (Jul-Oct)", "Two-proportion z (greater)", float(z), float(pz),
    f"episode rate {p1:.1%} vs {p0:.1%}; odds ratio {orr:.2f}", f"OR [{lo:.2f}, {hi:.2f}] (year-block bootstrap)", f"{n1:,} vs {n0:,} cell-weeks")
# H4
w = stats.wilcoxon(ann.sumatra, ann.kalimantan, alternative="two-sided")
add("H4", "Sumatra and Kalimantan annual totals differ", "Wilcoxon signed-rank (two-sided)", float(w.statistic), float(w.pvalue),
    f"median Sumatra {ann.sumatra.median():,.0f} vs Kalimantan {ann.kalimantan.median():,.0f}; Sumatra higher in {int((ann.sumatra>ann.kalimantan).sum())}/14 years", None, "14 paired years")
# H5, H6
for h, col, name in [("H5", "oni_aso", "ASO ONI"), ("H6", "dmi_aso", "Aug-Oct DMI")]:
    r = stats.spearmanr(ann[col], ann.total, alternative="greater"); pr = stats.pearsonr(ann[col], np.log(ann.total))
    boots = []
    for _ in range(2000):
        ix = rng.integers(0, len(ann), len(ann)); 
        if ann[col].iloc[ix].nunique() > 2: boots.append(stats.spearmanr(ann[col].iloc[ix], ann.total.iloc[ix])[0])
    loo = [stats.spearmanr(ann[col].drop(y), ann.total.drop(y))[0] for y in ann.index]
    add(h, f"{name} positively related to annual Aug-Oct total", "Spearman (greater)", float(r.statistic), float(r.pvalue),
        f"rho = {r.statistic:.2f}; Pearson r on log total = {pr[0]:.2f}; leave-one-year-out rho range {min(loo):.2f}..{max(loo):.2f}",
        f"[{np.nanpercentile(boots,2.5):.2f}, {np.nanpercentile(boots,97.5):.2f}] (bootstrap)", "14 years")
R_ = pd.DataFrame(res)
order = R_.p_value.argsort().values; m = len(R_); adj = np.empty(m); run = 0
for rank, i in enumerate(order):
    run = max(run, (m - rank) * R_.p_value.iloc[i]); adj[i] = min(1, run)
R_["p_holm"] = adj; R_["reject_H0_at_0.05"] = R_.p_holm < 0.05
R_.to_csv(f"{R}/hypothesis_tests.csv", index=False)

# ---------------- descriptive statistics and normality
weekly = fire.groupby([fire.date.dt.to_period("W-SUN"), "region"])["count"].sum().unstack().fillna(0)
desc = []
for nm, s in [("Weekly hotspots, Sumatra", weekly["S"]), ("Weekly hotspots, Kalimantan", weekly["K"]), ("Annual Aug-Oct total, both islands", ann.total)]:
    desc.append(dict(variable=nm, n=len(s), mean=s.mean(), median=s.median(), sd=s.std(), min=s.min(), max=s.max(), skewness=stats.skew(s),
                     shapiro_p=stats.shapiro(s)[1], shapiro_p_log=stats.shapiro(np.log1p(s))[1]))
pd.DataFrame(desc).to_csv(f"{R}/descriptive_stats.csv", index=False)
print(R_[["hypothesis", "p_value", "p_holm", "reject_H0_at_0.05", "effect", "ci95"]].to_string())
print(pd.DataFrame(desc).round(3).to_string())
print(ann.round(2).to_string())
