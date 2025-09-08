import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_percentage_error

if __name__ == "__main__":
  df = pd.read_csv("data/synthetic_dataset.csv", parse_dates=["date"])
  dest = "Paris"
  sub = df[df["destination"] == dest]

  print("Decomposing time series for:", dest)
  result = seasonal_decompose(sub["popularity"], model="additive", period=365)
  result.plot()

  import matplotlib.pyplot as plt
  plt.show()

  # quick MAPE example: naive forecast = previous day
  y_true = sub["popularity"].iloc[1:]
  y_pred = sub["popularity"].shift(1).iloc[1:]
  mape = mean_absolute_percentage_error(y_true, y_pred)
  print("Naive MAPE:", mape)
