import numpy as np
import pandas as pd

P = pd.read_csv("data/processed/predictions.csv",
                parse_dates=["datetime_utc"], index_col="datetime_utc")
rng = np.random.default_rng(0)
B = 2000
PAIRS = [("linear", "persistence"), ("linear", "climatology"),
         ("rf", "persistence"), ("rf", "climatology"),
         ("linear", "rf"), ("linear", "xgb")]


def block_ci(d, blocks):
    g = pd.DataFrame({"d": d, "b": blocks}).groupby("b")["d"].agg(["sum", "count"])
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(s), size=(B, len(s)))
    means = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])


rows = []
for h in [1, 24, 72]:
    for label, sub in [("all", P[P.horizon == h]),
                       ("Nov-Mar", P[(P.horizon == h) & (P.cold == 1)])]:
        blocks = np.asarray(sub.index.floor("7D").strftime("%Y-%m-%d"))
        for a, b in PAIRS:
            d = ((sub.y_true - sub[a]).abs() - (sub.y_true - sub[b]).abs()).to_numpy()
            lo, hi = block_ci(d, blocks)
            rows.append({"h": h, "subset": label, "A": a, "B": b,
                         "MAE_A_minus_B": round(float(d.mean()), 2),
                         "CI95": f"[{lo:.2f}, {hi:.2f}]",
                         "A_better": "ha" if hi < 0 else ("yo'q" if lo > 0 else "aniq emas")})
print(pd.DataFrame(rows).to_string(index=False))
