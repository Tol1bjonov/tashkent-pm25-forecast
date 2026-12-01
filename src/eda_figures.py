import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

UG = r"PM2.5 ($\mu$g/m$^3$)"
df = pd.read_csv("data/processed/tashkent_hourly_clean.csv",
                 parse_dates=["datetime_utc"], index_col="datetime_utc")
local = df.index.tz_convert("Asia/Tashkent")
mo = pd.Series(local.month, index=df.index)
hr = pd.Series(local.hour, index=df.index)

# 1) yil x oy issiqlik xaritasi
m = df["pm25"].groupby([df.index.year, df.index.month]).mean().unstack()
fig, ax = plt.subplots(figsize=(9, 4))
im = ax.imshow(m.values, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(len(m.columns)))
ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][:len(m.columns)])
ax.set_yticks(range(len(m.index)))
ax.set_yticklabels(m.index)
ax.set_title("Monthly mean " + UG + ", US Embassy Tashkent")
fig.colorbar(im, ax=ax)
fig.savefig("reports/fig1_year_month.png", dpi=150, bbox_inches="tight")

# 2) kun ichidagi profil: qish va yoz
winter = df["pm25"][mo.isin([12, 1, 2])].groupby(hr).mean()
summer = df["pm25"][mo.isin([6, 7, 8])].groupby(hr).mean()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(winter.index, winter.values, label="Winter (Dec-Feb)")
ax.plot(summer.index, summer.values, label="Summer (Jun-Aug)")
ax.set_xlabel("Hour of day (Tashkent time)")
ax.set_ylabel("Mean " + UG)
ax.set_title("Diurnal PM2.5 profile")
ax.legend()
ax.grid(alpha=0.3)
fig.savefig("reports/fig2_hourly_profile.png", dpi=150, bbox_inches="tight")

# 3) harorat bo'yicha mediana
t = pd.cut(df["temperature_2m"], bins=range(-20, 45, 5))
med = df["pm25"].groupby(t, observed=True).median()
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(med.index.astype(str), med.values)
ax.set_xlabel(r"Temperature ($^\circ$C)")
ax.set_ylabel("Median " + UG)
ax.set_title("PM2.5 vs air temperature")
plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
fig.savefig("reports/fig3_temperature.png", dpi=150, bbox_inches="tight")
print("saved 3 figures")
