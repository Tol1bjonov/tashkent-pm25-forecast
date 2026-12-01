import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from splits import walk_forward

MODELS = ["persistence", "climatology", "linear", "rf", "xgb"]
MAE_LABEL = r"MAE ($\mu$g/m$^3$)"

# ---------- fig4: modellar taqqosi ----------
P = pd.read_csv("data/processed/predictions.csv",
                parse_dates=["datetime_utc"], index_col="datetime_utc")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
x, w = np.arange(3), 0.16
for ax, (title, sub) in zip(axes, [("All test hours", P), ("Nov-Mar only", P[P.cold == 1])]):
    for i, m in enumerate(MODELS):
        v = [(g.y_true - g[m]).abs().mean() for _, g in sub.groupby("horizon")]
        ax.bar(x + (i - 2) * w, v, w, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(["1 h", "24 h", "72 h"])
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel(MAE_LABEL)
axes[0].legend()
fig.savefig("reports/fig4_model_comparison.png", dpi=150, bbox_inches="tight")

# ---------- fig5: eng iflos, yaxshi qamrovli 3 haftalik oyna (h=24) ----------
g = P[P.horizon == 24].sort_index()
g = g[~g.index.duplicated()]
g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="h"))
W = 21 * 24
cov = g["y_true"].notna().astype(float).rolling(W).mean()
mean_obs = g["y_true"].rolling(W, min_periods=1).mean()
is_cold = pd.Series(np.isin(g.index.month, [11, 12, 1, 2, 3]), index=g.index).astype(float)
cold_share = is_cold.rolling(W).mean()
for thr in (0.8, 0.6, 0.4):
    ok_win = (cov >= thr) & (cold_share == 1.0)
    if ok_win.any():
        break
else:
    raise SystemExit("mos oyna topilmadi")
end = mean_obs[ok_win].idxmax()
g = g.loc[end - pd.Timedelta(hours=W - 1):end]
print("fig5 oynasi:", g.index.min(), "->", g.index.max(),
      "| coverage:", round(float(g.y_true.notna().mean()), 2),
      "| mean observed:", round(float(g.y_true.mean()), 1))
tt = g.index + pd.Timedelta(hours=24)  # indeks = prognoz vaqti, nishon = +24 soat
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(tt, g.y_true, color="black", lw=1.2, label="Observed")
ax.plot(tt, g.linear, lw=1.2, label="Linear (24 h ahead)")
ax.plot(tt, g.persistence, lw=1, alpha=0.7, label="Persistence")
ax.set_ylabel(r"PM2.5 ($\mu$g/m$^3$)")
ax.set_title("24 h ahead forecast vs observed (most polluted 3-week window, target time UTC)", fontsize=10)
ax.legend()
ax.grid(alpha=0.3)
fig.autofmt_xdate()
fig.savefig("reports/fig5_episode_forecast.png", dpi=150, bbox_inches="tight")

# ---------- fig6: guruhli permutation importance, h=24 ----------
H = 24
df = pd.read_csv("data/processed/features.csv", parse_dates=["datetime_utc"], index_col="datetime_utc")
feat = [c for c in df.columns if not c.startswith("y_h") and c != "season"]
ycol = f"y_h{H}"
ok = df[feat + [ycol]].notna().all(axis=1).to_numpy()
GROUPS = {
    "PM2.5 history": [c for c in feat if c.startswith("pm25")],
    "temperature": ["temp", "temp_d24"],
    "wind": ["wind", "wind_sin", "wind_cos", "wind_mean24"],
    "humidity/pressure/cloud": ["rh", "pressure", "pressure_d24", "cloud"],
    "precipitation": ["precip", "precip_sum24"],
    "hour of day": ["hour_sin", "hour_cos"],
    "season/calendar": ["doy_sin", "doy_cos", "cold_season", "dow", "is_weekend"],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(feat), "guruhlar feature'larga mos emas"


def make(name):
    if name == "linear":
        return make_pipeline(StandardScaler(), LinearRegression())
    return RandomForestRegressor(n_estimators=150, min_samples_leaf=10, max_features=0.5,
                                 n_jobs=-1, random_state=42)


rng = np.random.default_rng(0)
rows = []
for s, tr, te in walk_forward(df.index):
    trm, tem = tr & ok, te & ok
    Xtr, ytr = df.loc[trm, feat], df.loc[trm, ycol]
    Xte, yte = df.loc[tem, feat], df.loc[tem, ycol].to_numpy()
    cold = Xte["cold_season"].to_numpy() == 1
    for name in ["linear", "rf"]:
        model = make(name).fit(Xtr, ytr)
        base = np.abs(np.clip(model.predict(Xte), 0, None) - yte)
        for grp, cols in GROUPS.items():
            ia, ic = [], []
            for _ in range(5):
                Xp = Xte.copy()
                Xp[cols] = Xte[cols].to_numpy()[rng.permutation(len(Xte))]
                e = np.abs(np.clip(model.predict(Xp), 0, None) - yte)
                ia.append(e.mean() - base.mean())
                ic.append(e[cold].mean() - base[cold].mean())
            rows.append({"model": name, "group": grp, "inc_all": np.mean(ia), "inc_cold": np.mean(ic)})
    print("fold", s, "done", flush=True)

imp = pd.DataFrame(rows).groupby(["model", "group"], as_index=False)[["inc_all", "inc_cold"]].mean()
imp.to_csv("data/processed/importance_h24.csv", index=False)
for col in ["inc_all", "inc_cold"]:
    print(f"\nMAE increase when group is shuffled ({col}):")
    print(imp.pivot(index="group", columns="model", values=col).round(2)
             .sort_values("rf", ascending=False).to_string())

order = imp.pivot(index="group", columns="model", values="inc_all").sort_values("rf").index
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, col, title in zip(axes, ["inc_all", "inc_cold"], ["All test hours", "Nov-Mar only"]):
    imp.pivot(index="group", columns="model", values=col).loc[order].plot.barh(ax=ax)
    ax.set_title(title)
    ax.set_xlabel(r"MAE increase when group is shuffled ($\mu$g/m$^3$)")
fig.savefig("reports/fig6_group_importance.png", dpi=150, bbox_inches="tight")
print("\nsaved fig4, fig5, fig6")
