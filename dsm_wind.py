"""Deviation penalty estimate for the wind forecasts (simplified, illustrative).

Compares schedules made 1, 3 and 6 hours ahead. The RULES below are placeholders:
tolerance bands, slabs and tariffs differ by regulation, state and PPA and have
changed over time, so check the current regulation before relying on any number.
Usage:  python dsm_wind.py
"""
import numpy as np
import pandas as pd

from wind_forecast import HORIZONS_H, OUT, RATED_KW, build_features, evaluate, load_data

RULES = {
    "tolerance_pct": 10.0,     # free band, % of capacity (wind; verify current value)
    "slabs": [(5.0, 1.0), (5.0, 1.5), (float("inf"), 2.0)],  # (width in % points, tariff multiplier)
    "tariff_per_kwh": 3.0,     # Rs/kWh, example tariff
}


def deviation_charges(schedule, actual, capacity=RATED_KW, rules=RULES):
    schedule, actual = np.asarray(schedule, float), np.asarray(actual, float)
    excess = np.clip(100 * np.abs(actual - schedule) / capacity - rules["tolerance_pct"], 0, None)
    penalty, lower = np.zeros_like(excess), 0.0
    for width, mult in rules["slabs"]:
        penalty += np.clip(excess - lower, 0, width) / 100 * capacity * rules["tariff_per_kwh"] * mult
        lower += width
    return penalty


def main():
    df = load_data()
    X = build_features(df)
    rows = []
    for h in HORIZONS_H:
        _, actual, preds = evaluate(df, X, h)
        revenue = (actual * RULES["tariff_per_kwh"] / 6).sum()  # kW x 10 min -> kWh
        schedules = {
            "Persistence (power stays as now)": preds["Persistence (power stays as now)"],
            "ML forecast (Gradient Boosting)": preds["Gradient Boosting"],
            "Always the average": np.full(len(actual), actual.mean()),
        }
        for name, sched in schedules.items():
            p = deviation_charges(sched, actual) / 6  # per 10-minute block
            err = 100 * np.abs(actual - sched) / RATED_KW
            rows.append({
                "Horizon": f"{h} h", "Schedule": name,
                "Blocks outside band": f"{(err > RULES['tolerance_pct']).mean():.0%}",
                "Penalty % of revenue": round(100 * p.sum() / revenue, 1),
            })
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/penalty.csv", index=False)
    print(f"Free band +/-{RULES['tolerance_pct']}% of {RATED_KW} kW, tariff Rs {RULES['tariff_per_kwh']}/kWh\n")
    print(table.to_string(index=False))
    print("\nIllustrative only: rules simplified, 10-minute blocks, one turbine.")


if __name__ == "__main__":
    main()
