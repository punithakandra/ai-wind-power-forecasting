# Wind Power Forecasting

Demo:https://ai-wind-power-forecasting-mp7hlmuwcp6jd8abepaj7r.streamlit.app/

Forecasts a wind turbine's power output, with a live dashboard and a deviation
penalty estimate. Built as a companion to my solar forecasting project.

**Live demo:** add your Streamlit link here after deploying.

## What it does
1. **Hours-ahead forecasts** (`wind_forecast.py`): predicts power 1, 3 and 6 hours
   ahead from the turbine's own recent history, tested on months it never saw.
2. **Live forecast** (`live_wind.py`, `app.py`): downloads fresh wind forecasts from
   Open-Meteo and converts them to power with a power-curve model learned from the
   turbine's data. Reports daily energy and capacity factor.
3. **Deviation penalty estimate** (`dsm_wind.py`): compares schedules made 1, 3 and
   6 hours ahead and estimates penalties against actual output.

## Run it
```bash
pip install -r requirements.txt
mkdir -p data
curl -L -o data/T1.csv https://raw.githubusercontent.com/dominodatalab/reference-project-wind-turbine/release-1.0.0/data/T1.csv
python wind_forecast.py     # accuracy tables and charts
python dsm_wind.py          # penalty estimate
python live_wind.py         # live forecast (optional: python live_wind.py LAT LON)
streamlit run app.py        # dashboard
```

## Data
One 3.6 MW turbine in Turkey, 10-minute averages for 2018 (50,530 rows, 2,030
missing steps restored as gaps). Originally published on Kaggle ("Wind Turbine
SCADA Dataset"); this copy comes from the Apache-2.0 repository
`dominodatalab/reference-project-wind-turbine`. Credit goes to the original
data publishers.

## Method
- Features use only information known at forecast time: power and wind speed now,
  10 min, 30 min and 1 h ago, 1-hour wind average, variability and trend, wind
  direction, and time of day.
- Missing steps are kept as gaps so "1 hour ago" is always exactly one hour.
- Whole months are held out in testing (6-fold month-blocked cross-validation).
- No day-of-year features: with a single year of data they cannot be tested fairly.

## Results (average error as % of rated power; lower is better)

| Horizon | Persistence (power stays as now) | Gradient Boosting | Error reduction (RMSE) |
|---|---|---|---|
| 1 h | 8.3% | 8.2% | 3% |
| 3 h | 13.5% | 13.2% | 5% |
| 6 h | 18.7% | 17.8% | 8% |

Persistence is hard to beat over short horizons, so the gain is small at 1 hour
and grows with the horizon. Full tables are in `outputs/results.csv`. The
power-curve model used for live forecasts is off by about 5% of rated power
(R2 0.90) when wind speed is known exactly, on months it never saw.

## Deviation penalty estimate
Using placeholder rules (10% free band, tiered multipliers, example tariff),
the ML schedule gives lower estimated penalties than persistence: about 9% lower
at 3 hours and 12% lower at 6 hours, and about the same at 1 hour. The rules are
simplified and vary by regulation, state and PPA, so compare schedules with each
other rather than quoting rupee amounts. See `outputs/penalty.csv`.

## Limits
- One turbine, one year, one site. Results may not carry over to other turbines.
- Live forecasts apply a Turkish turbine's power curve to forecast wind at a
  different site and ignore air density and hub height, so they are a demo.
  Forecast wind speeds also carry their own error, and this project cannot
  measure it, because it has no archived forecasts to compare with.
- Stops and curtailment (1,788 readings with usable wind but zero power) are left
  in, because a real forecast faces them too.
