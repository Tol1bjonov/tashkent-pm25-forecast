from pathlib import Path

p = Path("src/step7_analysis.py")
t = p.read_text(encoding="utf-8-sig")
a = t.index("# ---------- fig5")
b = t.index("# ---------- fig6")
new = r'''# ---------- fig5: eng iflos, yaxshi qamrovli 3 haftalik oyna (h=24) ----------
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

'''
p.write_text(t[:a] + new + t[b:], encoding="utf-8")
print("patched")
