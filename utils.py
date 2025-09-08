import pandas as pd
from prophet import Prophet
import numpy as np

def prepare_prophet_df(df, destination):
  """Prepare df for Prophet (one destination)."""
  subset = df[df["destination"] == destination].copy()
  subset = subset.rename(columns={"date": "ds", "popularity": "y"})
  return subset

def forecast_with_regressors(df, horizon=90):
  """Fit Prophet model with regressors and forecast."""
  m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)

  for reg in ["search_interest", "flight_bookings", "hotel_bookings", "promo", "event"]:
    m.add_regressor(reg)

  # train
  train_df = df[["ds", "y", "search_interest", "flight_bookings", "hotel_bookings", "promo", "event"]]
  m.fit(train_df)

  # future
  last_date = df["ds"].max()
  future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)

  # naive extrapolation: repeat last values
  future = pd.DataFrame({"ds": future_dates})
  for reg in ["search_interest", "flight_bookings", "hotel_bookings"]:
    future[reg] = df[reg].iloc[-30:].mean()  # use mean of last 30 days
  future["promo"] = 0
  future["event"] = 0

  forecast = m.predict(future)
  return forecast, m

def rank_destinations(forecasts):
  """Rank destinations by predicted popularity on the last forecasted day."""
  last_day = forecasts["ds"].max()
  last_day_df = forecasts[forecasts["ds"] == last_day].copy()
  ranked = last_day_df.groupby("destination")["yhat"].mean().reset_index()
  ranked = ranked.sort_values("yhat", ascending=False)
  return ranked
