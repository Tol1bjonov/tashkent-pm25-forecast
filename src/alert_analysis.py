import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = pd.read_csv("data/processed/predictions.csv",
                parse_dates=["datetime_utc"], index_col="datetime_utc")
P = P[P.horizon == 24]
MODELS = ["persistence", "linear", "rf"]
OBS_T = 100
obs = P["y_true"] > OBS_T
print("observed >100:", int(obs.sum()), "of", len(P), f"({obs.mean():.1%})")

# fig7: kalibrovka, prognoz deciliari bo'yicha
fig, ax = plt.subplots(figsize=(5.5, 5))
top = 0
for m in MODELS:
    q = pd.qcut(P[m], 10, duplicates="drop")
    g = P.groupby(q, observed=True).agg(pred=(m, "mean"), obs=("y_true", "mean"))
    ax.plot(g.pred, g.obs, marker="o", label=m)
    top = max(top, g.pred.max(), g.obs.max())
ax.plot([0, top * 1.05], [0, top * 1.05], color="black", lw=0.8, ls="--")
ax.set_xlabel(r"Mean forecast ($\mu$g/m$^3$), by forecast decile")
ax.set_ylabel(r"Mean observed ($\mu$g/m$^3$)")
ax.set_title("Calibration, 24 h ahead")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig("reports/fig7_calibration.png", dpi=150, bbox_inches="tight")

# ogohlantirish chegarasi: prognoz > a  ->  "kuzatuv > 100" ni ushlaymi
rows = []
for m in MODELS:
    for a in range(40, 151, 10):
        pred = P[m] > a
        tp = int((obs & pred).sum())
        fn = int((obs & ~pred).sum())
        fp = int((~obs & pred).sum())
        rows.append({"model": m, "alert_threshold": a, "alerts": tp + fp,
                     "recall": tp / (tp + fn),
                     "precision": tp / (tp + fp) if tp + fp else np.nan})
R = pd.DataFrame(rows)
R.round(3).to_csv("reports/table4_alert_threshold_h24.csv", index=False)
print(R.round(2).to_string(index=False))

fig, ax = plt.subplots(figsize=(5.5, 5))
for m in MODELS:
    r = R[R.model == m]
    ax.plot(r.recall, r.precision, marker="o", ms=3, label=m)
ax.axhline(obs.mean(), color="gray", ls=":", label="base rate")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Detecting PM2.5 > 100, 24 h ahead\n(each point = alert threshold on the forecast)", fontsize=10)
ax.legend()
ax.grid(alpha=0.3)
fig.savefig("reports/fig8_alert_tradeoff.png", dpi=150, bbox_inches="tight")
print("saved fig7, fig8")
