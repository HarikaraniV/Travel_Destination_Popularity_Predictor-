import pandas as pd
from utils import prepare_prophet_df, forecast_with_regressors
import os

if __name__ == "__main__":
  os.makedirs("data", exist_ok=True)
  df = pd.read_csv("data/synthetic_dataset.csv", parse_dates=["date"])

  all_forecasts = []

  for dest in df["destination"].unique():
    print(f"📊 Training Prophet model for {dest} ...")
    sub = prepare_prophet_df(df, dest)
    forecast, model = forecast_with_regressors(sub, horizon=90)
    forecast["destination"] = dest
    all_forecasts.append(forecast)

  concat = pd.concat(all_forecasts)
  concat.to_csv("data/forecasts_concat.csv", index=False)
  print("✅ All forecasts saved to data/forecasts_concat.csv")
