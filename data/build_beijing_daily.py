"""
Builds data/beijing_pm25_daily.csv from the hourly Beijing PM2.5 readings (UCI, 2010-2014),
the data of the week 12 notebook. Run from the repository root:

    python data/build_beijing_daily.py

One row per day. Every feature is known at the end of that day; the target looks ahead:
`unhealthy_next_7d` = 1 if any of the next 7 days has a daily mean PM2.5 above 150 µg/m³.
The last 7 days have no complete label yet and are dropped.
"""
import numpy as np
import pandas as pd

HORIZON = 7          # days the label looks ahead
THRESHOLD = 150      # unhealthy daily mean PM2.5 (µg/m³)
MIN_READINGS = 18    # a day with fewer hourly PM2.5 readings stays missing (a real gap)

hourly = pd.read_csv("data/beijing_pm25_hourly.csv")
hourly["date"] = pd.to_datetime(hourly[["year", "month", "day"]])
by_day = hourly.groupby("date")
df = by_day.agg(
    pm25=("pm2.5", "mean"), dewp=("DEWP", "mean"), temp=("TEMP", "mean"), pres=("PRES", "mean"),
    wind=("Iws", "mean"), rain=("Ir", "sum"), wind_dir=("cbwd", lambda s: s.mode().iat[0]),
)
df.loc[by_day["pm2.5"].count() < MIN_READINGS, "pm25"] = np.nan

# Past only: the mean of the 7 days before today (today's own value is already the pm25 column).
df["pm25_prev7"] = df["pm25"].shift(1).rolling(7, min_periods=1).mean()
# A deliberate leak, only for the comparison in the README: it averages 3 days before and 3 after.
df["pm25_centred7"] = df["pm25"].rolling(7, center=True, min_periods=1).mean()
df["month"] = df.index.month.astype(str)       # calendar, as a category

next_days = pd.concat([df["pm25"].shift(-k) for k in range(1, HORIZON + 1)], axis=1)
df["unhealthy_next_7d"] = (next_days.max(axis=1) > THRESHOLD).astype(int)
df = df.iloc[:-HORIZON]

df = df.reset_index()
df["date"] = df["date"].dt.strftime("%Y-%m-%d")
df.round(3).to_csv("data/beijing_pm25_daily.csv", index=False)
print(f"{len(df)} days, {df['pm25'].isna().sum()} without a PM2.5 mean, "
      f"positive rate {df['unhealthy_next_7d'].mean():.2f} -> data/beijing_pm25_daily.csv")
