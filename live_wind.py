"""Live wind forecast: wind speed forecast from Open-Meteo -> turbine power.

A power-curve model (learned from the turbine's own history) turns forecast
wind speed and direction into power. Usage:  python live_wind.py [lat lon]
"""
import json
import sys
from datetime import datetime
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from wind_forecast import RATED_KW, load_data

DEFAULT_SITE = (14.68, 77.60)  # Anantapur, Andhra Pradesh: a windy region, for demo only


def curve_features(speed, direction):
    d = np.radians(direction)
    return pd.DataFrame({"wind_speed": speed, "dir_sin": np.sin(d), "dir_cos": np.cos(d)})


def _new_model():
    return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_depth=4, random_state=0)


def train_power_curve(df=None):
    """Learn power from wind speed and direction using the turbine's history."""
    df = (load_data() if df is None else df).dropna(subset=["power", "wind_speed", "wind_dir"])
    return _new_model().fit(curve_features(df["wind_speed"], df["wind_dir"]), df["power"])


def curve_accuracy(df=None):
    """Error when wind speed is KNOWN, on months the model never saw (best case)."""
    df = (load_data() if df is None else df).dropna(subset=["power", "wind_speed", "wind_dir"])
    X, y, months = curve_features(df["wind_speed"], df["wind_dir"]), df["power"], df.index.month
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=6).split(X, y, groups=months):
        oof[te] = _new_model().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
    oof = np.clip(oof, 0, RATED_KW)
    return {
        "MAE (% of rated)": round(100 * np.abs(y - oof).mean() / RATED_KW, 1),
        "R2": round(1 - ((y - oof) ** 2).sum() / ((y - y.mean()) ** 2).sum(), 3),
    }


def fetch_wind(lat, lon):
    query = urlencode({
        "latitude": lat, "longitude": lon,
        "hourly": "wind_speed_100m,wind_direction_100m",
        "wind_speed_unit": "ms", "timezone": "auto", "forecast_days": 4,
    })
    with urlopen(f"https://api.open-meteo.com/v1/forecast?{query}", timeout=30) as r:
        hourly = json.load(r)["hourly"]
    df = pd.DataFrame(hourly).rename(columns={"wind_speed_100m": "wind_speed", "wind_direction_100m": "wind_dir"})
    df["time"] = pd.to_datetime(df["time"])
    return df.dropna().reset_index(drop=True)


def forecast(model, weather):
    out = weather.copy()
    out["predicted_power_kw"] = np.clip(model.predict(curve_features(out["wind_speed"], out["wind_dir"])), 0, RATED_KW)
    start = out["time"].min().normalize() + pd.Timedelta(days=1)
    return out[out["time"] >= start].reset_index(drop=True)


def main():
    lat, lon = (float(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else DEFAULT_SITE
    try:
        weather = fetch_wind(lat, lon)
    except OSError as e:
        sys.exit(f"Could not download live weather: {e}")
    result = forecast(train_power_curve(), weather)
    name = f"wind_forecast_{datetime.now():%Y%m%d_%H%M}.csv"
    result.to_csv(name, index=False, float_format="%.2f")
    daily = result.groupby(result["time"].dt.date)["predicted_power_kw"].agg(["sum", "mean"])
    for day, row in daily.iterrows():
        print(f"{day}: {row['sum']:,.0f} kWh   capacity factor {100 * row['mean'] / RATED_KW:.0f}%")
    print(f"\nHourly forecast saved to {name}")
    print("Demo: a Turkish turbine's power curve applied to forecast wind at this site.")


if __name__ == "__main__":
    main()
