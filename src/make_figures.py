"""Figures for the fire early-warning paper. python3 -I make_figures.py <data_dir> <results_dir> <fig_dir>"""
import sys, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score as ap
D,R,F=sys.argv[1:4]
BL,OR,AQ,VI="#257de0","#f47230","#00b894","#6a4ce2"; INK,SUB,GRID="#191919","#666666","#e6e6e6"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.edgecolor":"#bbbbbb","axes.labelcolor":SUB,"xtick.color":SUB,"ytick.color":SUB,
 "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":GRID,"grid.linewidth":.6,"axes.axisbelow":True,"axes.titlesize":10,"axes.titleweight":"bold","axes.titlecolor":INK})
def save(fig,n): fig.savefig(f"{F}/{n}.png",dpi=300,bbox_inches="tight",facecolor="white"); plt.close(fig)

# ---- Fig 1: data overview
f=pd.read_csv(f"{D}/firms_viirs_cells_daily.csv",parse_dates=["date"]); oni=pd.read_csv(f"{D}/oni_2011_2026.csv")
mm={"DJF":1,"JFM":2,"FMA":3,"MAM":4,"AMJ":5,"MJJ":6,"JJA":7,"JAS":8,"ASO":9,"SON":10,"OND":11,"NDJ":12}
oni["d"]=pd.to_datetime(dict(year=oni.year,month=oni.season.map(mm),day=15))
m=f.groupby([f.date.dt.to_period("M").dt.to_timestamp(),"region"])["count"].sum().unstack().fillna(0)
fig=plt.figure(figsize=(8.4,5.4)); gs=fig.add_gridspec(2,2,height_ratios=[2.2,1],width_ratios=[2.0,1],hspace=.35,wspace=.32)
a=fig.add_subplot(gs[0,0]); a.plot(m.index,m["S"]/1e3,color=BL,lw=1.6); a.plot(m.index,m["K"]/1e3,color=OR,lw=1.6)
a.set_ylabel("Hotspots per month (thousands)"); a.set_title("Monthly VIIRS hotspots, 2012–2025",loc="left")
a.text(pd.Timestamp("2013-04-01"),m["S"].max()/1e3*0.97,"Sumatra",color=BL,ha="left",fontweight="bold"); a.text(pd.Timestamp("2016-02-01"),m["K"].max()/1e3*0.55,"Kalimantan",color=OR,fontweight="bold")
a.set_xlim(pd.Timestamp("2012-01-01"),pd.Timestamp("2026-01-01")); a.tick_params(labelbottom=False)
b=fig.add_subplot(gs[1,0],sharex=a); o=oni[(oni.d>="2012-01-01")]
b.fill_between(o.d,0,o.anom,where=o.anom>=0,color=OR,alpha=.85,lw=0); b.fill_between(o.d,0,o.anom,where=o.anom<0,color=BL,alpha=.85,lw=0)
b.axhline(0,color="#999",lw=.8); b.set_ylabel("ONI (°C)"); b.set_title("El Niño (warm) and La Niña (cool) index",loc="left")
c=fig.add_subplot(gs[0,1]); tot=f.groupby(["lat","lon"])["count"].sum().reset_index()
sc=c.scatter(tot.lon+.5,tot.lat+.5,c=np.log10(tot["count"]),s=np.sqrt(tot["count"])/3.2+6,cmap="Blues",edgecolor="#ffffff",linewidth=.4,vmin=2)
c.set_aspect("equal"); c.grid(False); c.set_title("Where it burns",loc="left"); c.set_xlabel("Longitude"); c.set_ylabel("Latitude")
cax=fig.add_subplot(gs[1,1]); cax.axis("off"); cax=cax.inset_axes([0.05,0.75,0.9,0.1]); cb=fig.colorbar(sc,cax=cax,orientation="horizontal"); cb.set_label("Hotspots per cell, 2012–25 (log10)",fontsize=8); cb.outline.set_visible(False)
save(fig,"fig1_data_overview")

# ---- Fig 2: PR-AUC vs lead
M=pd.read_csv(f"{R}/metrics_test.csv"); G=M[M.model=="GradBoost"]
fig,ax=plt.subplots(figsize=(6.2,3.9))
leads=[1,3,5,7]; prev=M[(M.set=="prevalence")].groupby("lead").pr_auc.first()
def line(df,col,ls="-",lw=1.8,lab=None,dy=0,mk="o"):
    y=[df[df.lead==l].pr_auc.iloc[0] for l in leads]; ax.plot(leads,y,ls,color=col,lw=lw,marker=mk,ms=4.5,markeredgecolor="white",markeredgewidth=1.2)
    if lab: ax.text(7.12,y[-1]+dy,lab,color=col,va="center",fontsize=8.5,fontweight="bold")
    return y
line(G[G.set=="A_fire"],"#8a8a8a",lab="Fire history only",dy=0.0)
line(G[G.set=="B_+season"],BL,lab="+ Seasonal climatology",dy=.012)
line(G[G.set=="C_+weather"],AQ,lab="+ Local rainfall",dy=-.006)
line(G[G.set=="D_+ENSO/IOD"],OR,lab="+ ENSO and IOD",dy=-.02,lw=2.2)
ax.plot(leads,[M[(M.set=="persistence")&(M.lead==l)].pr_auc.iloc[0] for l in leads],"--",color=VI,lw=1.4); ax.text(7.12,.43,"Persistence rule",color=VI,va="center",fontsize=8.5,fontweight="bold")
ax.plot(leads,prev.values,":",color="#444",lw=1.2); ax.text(7.12,prev.values[-1],"Always-guess prevalence",color="#444",va="center",fontsize=8.5)
ax.set_xlim(.7,9.6); ax.set_ylim(.15,.82); ax.set_xticks(leads); ax.set_xlabel("Lead time (weeks ahead of the 2-week warning window)"); ax.set_ylabel("Test PR-AUC (2022–2025)")
ax.set_title("Seasonality and climate keep warnings useful out to 5 weeks",loc="left"); save(fig,"fig2_prauc_by_lead")

# ---- Fig 3: forest of delta PR-AUC
B=pd.read_csv(f"{R}/bootstrap_dpr_auc.csv"); B=B[B.model=="GradBoost"]
comps=[("B_+season vs A_fire","Seasonality\nover fire history",BL),("C_+weather vs B_+season","Local rainfall\nover seasonality",AQ),("D_+ENSO/IOD vs C_+weather","ENSO + IOD\nover rainfall",OR)]
fig,axs=plt.subplots(1,3,figsize=(7.4,3.1),sharey=True,sharex=True)
for ax,(k,t,c) in zip(axs,comps):
    d=B[B.comparison==k].set_index("lead").loc[leads]; y=np.arange(len(leads))[::-1]
    ax.hlines(y,d.ci_lo,d.ci_hi,color=c,lw=2.2); ax.plot(d.d_pr_auc,y,"o",color=c,ms=6.5,markeredgecolor="white",markeredgewidth=1.4)
    ax.axvline(0,color="#888",lw=.9); ax.set_title(t,loc="left",fontsize=8.2); ax.set_yticks(y); ax.set_yticklabels([f"{l} wk" for l in leads]); ax.grid(axis="y",visible=False)
axs[1].set_xlabel("Change in PR-AUC (95% month-block bootstrap CI)"); axs[0].set_ylabel("Lead time")
fig.suptitle("What each information source adds",x=.01,ha="left",fontweight="bold",fontsize=10,y=1.08); save(fig,"fig3_gain_forest")

# ---- Fig 4: regimes
t=pd.read_csv(f"{R}/test_predictions_lead1.csv",parse_dates=["week"])
t["enso"]=np.where(t.oni_lag2>=.5,"El Niño",np.where(t.oni_lag2<=-.5,"La Niña","Neutral"))
subs=[("La Niña",t[t.enso=="La Niña"]),("Neutral",t[t.enso=="Neutral"]),("El Niño",t[t.enso=="El Niño"]),("Wet season\nNov–May",t[~t.week.dt.month.isin([6,7,8,9,10])]),("Dry season\nJun–Oct",t[t.week.dt.month.isin([6,7,8,9,10])]),("Sumatra",t[t.region=="S"]),("Kalimantan",t[t.region=="K"])]
fig,ax=plt.subplots(figsize=(7.2,3.6)); x=np.arange(len(subs)); w=.38
vb=[ap(g.y1,g["p_B_+season"]) for _,g in subs]; vd=[ap(g.y1,g["p_D_+ENSO/IOD"]) for _,g in subs]
ax.bar(x-w/2-.01,vb,w,color=BL,label="Fire history + seasonality"); ax.bar(x+w/2+.01,vd,w,color=OR,label="+ rainfall, ENSO, IOD")
for i,(a,b_) in enumerate(zip(vb,vd)): ax.text(i+w/2+.01,b_+.012,f"{b_-a:+.3f}",ha="center",fontsize=7.8,color=INK)
ax.set_xticks(x); ax.set_xticklabels([s for s,_ in subs],fontsize=8); ax.set_ylabel("Test PR-AUC (1-week lead)"); ax.legend(frameon=False,loc="upper left",fontsize=8,ncol=2)
ax.set_ylim(0,1.0); ax.set_title("Weather and climate help most in the dry season and in Sumatra",loc="left"); ax.grid(axis="x",visible=False); save(fig,"fig4_regimes")

# ---- Fig 5: importance
I=pd.read_csv(f"{R}/group_importance.csv").sort_values("drop_pr_auc")
fig,ax=plt.subplots(figsize=(5.6,2.6)); ax.barh(I.group,I.drop_pr_auc,xerr=I.sd,color=BL,height=.55,error_kw=dict(ecolor="#555",lw=1))
for i,v in enumerate(I.drop_pr_auc): ax.text(v+.012,i,f"{v:.3f}",va="center",fontsize=8.5,color=INK)
ax.set_xlabel("Drop in test PR-AUC when the group is shuffled"); ax.set_title("What the model relies on",loc="left"); ax.grid(axis="y",visible=False); ax.set_xlim(0,.33)
save(fig,"fig5_importance")
print("ok")

# ---- Fig 6 and 7: hypothesis-test figures (need results/model_table.csv produced by pipeline.py)
from scipy import stats as st
A=pd.read_csv(f"{R}/annual_aug_oct_totals.csv")
fig,(a1,a2)=plt.subplots(1,2,figsize=(7.4,3.4),gridspec_kw=dict(width_ratios=[1,1.35],wspace=.28))
rng_=np.random.default_rng(1)
for i,(lab,mask,col) in enumerate([("Other years",~A.el_nino,BL),("El Niño years\n(ASO ONI ≥ 0.5)",A.el_nino,OR)]):
    v=A.total[mask]/1e3; a1.scatter(i+rng_.uniform(-.12,.12,len(v)),v,s=38,color=col,edgecolor="white",linewidth=1.2,zorder=3)
    a1.hlines(v.median(),i-.28,i+.28,color=INK,lw=1.6,zorder=4); a1.text(i+.31,v.median(),f"median\n{v.median():.0f}k",va="center",fontsize=7.5,color=SUB)
a1.set_yscale("log"); a1.set_xlim(-.5,1.75); a1.set_xticks([0,1]); a1.set_xticklabels(["Other years","El Niño years\n(ASO ONI ≥ 0.5)"],fontsize=8); a1.grid(axis="x",visible=False)
a1.set_ylabel("Aug–Oct hotspots (thousands, log scale)"); a1.set_title("H1: El Niño years vs others",loc="left",fontsize=9)
a2.scatter(A.oni_aso,A.total/1e3,s=38,color=BL,edgecolor="white",linewidth=1.2,zorder=3); a2.set_yscale("log")
for _,r in A.iterrows():
    if r.year in (2015,2019,2023,2018,2022,2012): a2.text(r.oni_aso+.04,r.total/1e3*1.08,str(int(r.year)),fontsize=7.5,color=SUB)
rho=st.spearmanr(A.oni_aso,A.total)[0]; a2.text(.04,.93,f"Spearman ρ = {rho:.2f}  (n = 14 years)",transform=a2.transAxes,fontsize=8,color=INK)
a2.set_xlabel("ONI, Aug–Oct season (°C)"); a2.set_title("H5: strength of El Niño vs hotspots",loc="left",fontsize=9)
save(fig,"fig6_enso_tests")

M_=pd.read_csv(f"{R}/model_table.csv",parse_dates=["week"]); jo=M_[M_.week.dt.month.isin([7,8,9,10])&M_.y1.notna()]
fig,(b1,b2)=plt.subplots(1,2,figsize=(7.4,3.3),gridspec_kw=dict(wspace=.32))
dat=[jo[jo.y1==0].rain_anom30.values,jo[jo.y1==1].rain_anom30.values]
bp=b1.boxplot(dat,widths=.5,showfliers=False,patch_artist=True,medianprops=dict(color=INK,lw=1.6),whiskerprops=dict(color="#888"),capprops=dict(color="#888"))
for patch,c in zip(bp["boxes"],[BL,OR]): patch.set_facecolor(c); patch.set_alpha(.85); patch.set_edgecolor("white")
b1.axhline(0,color="#888",lw=.8); b1.set_xticklabels(["No episode\nnext 2 weeks","Episode\nnext 2 weeks"],fontsize=8); b1.grid(axis="x",visible=False)
b1.set_ylabel("30-day rain anomaly (mm)"); b1.set_title("H2: rain before episode weeks",loc="left",fontsize=9)
bins=[(0,9,"0–9"),(10,29,"10–29"),(30,59,"30–59"),(60,999,"60+")]; xs=[];ys=[];lo=[];hi=[];ns=[]
for a,b,l in bins:
    s=jo[(jo.dry_streak>=a)&(jo.dry_streak<=b)]; k,n=s.y1.sum(),len(s); p=k/n; z=1.96
    c=(p+z*z/(2*n))/(1+z*z/n); h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n); ys.append(p);lo.append(c-h);hi.append(c+h);ns.append(n)
x=np.arange(4); b2.bar(x,ys,color=[BL,BL,OR,OR],width=.62); b2.errorbar(x,ys,yerr=[np.array(ys)-np.array(lo),np.array(hi)-np.array(ys)],fmt="none",ecolor="#444",capsize=3,lw=1)
for i,(y,n) in enumerate(zip(ys,ns)): b2.text(i,min(y+.065,1.02),f"{y:.0%}",ha="center",fontsize=8,color=INK); pass
b2.set_xticks(x); b2.set_xticklabels([f"{l}\n(n={n:,})" for (*_,l),n in zip(bins,ns)],fontsize=8); b2.set_xlabel("Days since last day with ≥5 mm rain"); b2.set_ylabel("Share of cell-weeks followed by an episode"); b2.set_ylim(0,1.1)
b2.set_title("H3: dry spells and fire episodes",loc="left",fontsize=9); b2.grid(axis="x",visible=False)
save(fig,"fig7_rain_tests")
