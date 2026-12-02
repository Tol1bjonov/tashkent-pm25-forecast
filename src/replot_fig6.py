import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

imp = pd.read_csv("data/processed/importance_h24.csv")
order = imp.pivot(index="group", columns="model", values="inc_all").sort_values("rf").index
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, sharex=True)
for ax, col, title in zip(axes, ["inc_all", "inc_cold"], ["All test hours", "Nov-Mar only"]):
    imp.pivot(index="group", columns="model", values=col).loc[order].plot.barh(ax=ax, legend=False)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title)
    ax.set_ylabel("")
    ax.set_xlabel(r"MAE increase when group is shuffled ($\mu$g/m$^3$)")
axes[0].legend(title="model", loc="lower right")
fig.savefig("reports/fig6_group_importance.png", dpi=150, bbox_inches="tight")
print("saved fig6")
