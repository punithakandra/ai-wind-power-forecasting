"""Short-term wind power forecasting from SCADA history (no weather forecast needed).

Predicts a turbine's power 1, 3 and 6 hours ahead using only what is known now
(recent power, wind speed, wind direction, time of day) and compares against
simple baselines. Usage:  python wind_forecast.py
"""
import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RATED_KW = 3600          # rated power of this turbine (top of its power curve)
STEP_MIN = 10            # data is a 10-minute average
HORIZONS_H = [1, 3, 6]   # forecast horizons in hours
OUT = "outputs"


def load_data(path="data/T1.csv"):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = ["time", "power", "wind_speed", "curve", "wind_dir"]
    df["time"] = pd.to_datetime(df["time"], format="%d %m %Y %H:%M")
    # The file has ~2,000 missing 10-minute steps. Put them back as gaps (NaN)
    # so that "1 hour earlier" always means exactly 1 hour, not 6 rows.
    df = df.set_index("time").reindex(pd.date_range(df["time"].min(), df["time"].max(), freq="10min"))
    df.index.name = "time"
    df["power"] = df["power"].clip(lower=0)  # tiny negative readings are auxiliary draw
    return df


def build_features(df):
    f = pd.DataFrame(index=df.index)
    for k in [0, 1, 3, 6]:  # now, 10 min, 30 min, 1 hour ago
        f[f"power_lag{k}"] = df["power"].shift(k)
        f[f"wind_lag{k}"] = df["wind_speed"].shift(k)
    f["wind_mean_1h"] = df["wind_speed"].rolling(6).mean()
    f["wind_std_1h"] = df["wind_speed"].rolling(6).std()
    f["wind_trend_1h"] = df["wind_speed"] - df["wind_speed"].shift(6)
    f["wind_dir_sin"] = np.sin(np.radians(df["wind_dir"]))
    f["wind_dir_cos"] = np.cos(np.radians(df["wind_dir"]))
    hour = df.index.hour + df.index.minute / 60
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    # No day-of-year features on purpose: with a single year of data, a model that
    # learns "this month is windy" cannot be tested fairly on unseen months.
    return f


def curve_baseline(df):
    """Power the manufacturer's curve gives for the CURRENT wind speed."""
    return df["curve"]


def evaluate(df, X, horizon_h):
    steps = horizon_h * 60 // STEP_MIN
    y = df["power"].shift(-steps)  # power `horizon_h` hours from now
    ok = X.notna().all(axis=1) & y.notna()
    Xh, yh, months = X[ok], y[ok], X.index[ok].month

    preds = {
        "Persistence (power stays as now)": Xh["power_lag0"].to_numpy(),
        "Power curve at current wind": curve_baseline(df)[ok].to_numpy(),
    }
    models = {
        "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Gradient Boosting": HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.05, max_depth=4,
            min_samples_leaf=100, l2_regularization=1.0, random_state=0),
    }
    for name, model in models.items():
        oof = np.zeros(len(yh))
        for tr, te in GroupKFold(n_splits=6).split(Xh, yh, groups=months):  # whole months held out
            oof[te] = model.fit(Xh.iloc[tr], yh.iloc[tr]).predict(Xh.iloc[te])
        preds[name] = np.clip(oof, 0, RATED_KW * 1.02)

    rows = []
    base = mean_absolute_error(yh, preds["Persistence (power stays as now)"])
    for name, p in preds.items():
        mae = mean_absolute_error(yh, p)
        rows.append({
            "Horizon": f"{horizon_h} h", "Model": name,
            "MAE (% of rated)": round(100 * mae / RATED_KW, 1),
            "RMSE (% of rated)": round(100 * mean_squared_error(yh, p) ** 0.5 / RATED_KW, 1),
            "R2": round(r2_score(yh, p), 3),
            "Skill vs persistence": round(1 - mae / base, 3),
        })
    return pd.DataFrame(rows), yh, preds


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load_data()
    print(f"{df['power'].notna().sum():,} readings, {df.index.min():%d %b %Y} to {df.index.max():%d %b %Y}")
    print(f"Missing 10-min steps restored as gaps: {df['power'].isna().sum():,}")
    stuck = ((df["wind_speed"] > 4) & (df["power"] <= 0)).sum()
    print(f"Readings with usable wind but zero power (stops/curtailment): {stuck:,}\n")

    X = build_features(df)
    tables, last = [], None
    for h in HORIZONS_H:
        t, yh, preds = evaluate(df, X, h)
        tables.append(t)
        print(t.to_string(index=False), "\n")
        last = (h, yh, preds)
    results = pd.concat(tables)
    results.to_csv(f"{OUT}/results.csv", index=False)

    # chart 1: error by horizon
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, g in results.groupby("Model", sort=False):
        ax.plot(g["Horizon"], g["MAE (% of rated)"], marker="o", label=name)
    ax.set_ylabel("Average error (% of rated power)")
    ax.set_title("Wind power forecast error by horizon (lower is better)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{OUT}/1_error_by_horizon.png", dpi=130); plt.close(fig)

    # chart 2: one week, 3-hour-ahead forecast vs actual
    h, yh, preds = 3, *evaluate(df, X, 3)[1:]
    week = yh.index[(yh.index >= "2018-03-12") & (yh.index < "2018-03-19")]
    pos = yh.index.get_indexer(week)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(week, yh.iloc[pos], label="Actual", color="black", lw=1.2)
    ax.plot(week, preds["Gradient Boosting"][pos], label="Gradient Boosting (3 h ahead)", color="tab:green", lw=1)
    ax.plot(week, preds["Persistence (power stays as now)"][pos], label="Persistence", color="tab:red", lw=0.8, alpha=0.7)
    ax.set_ylabel("Power (kW)"); ax.legend(fontsize=8); ax.set_title("One week, forecast made 3 hours ahead")
    fig.tight_layout(); fig.savefig(f"{OUT}/2_week_3h_ahead.png", dpi=130); plt.close(fig)
    print(f"Saved results and charts in '{OUT}/'.")


if __name__ == "__main__":
    main()
