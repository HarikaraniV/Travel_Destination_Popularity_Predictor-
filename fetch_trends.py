from pytrends.request import TrendReq
import pandas as pd

def fetch_google_trends(keywords, start="2020-01-01", end="2023-12-31"):
  pytrends = TrendReq(hl="en-US", tz=360)
  pytrends.build_payload(keywords, timeframe=f"{start} {end}", geo="")
  df = pytrends.interest_over_time()
  df = df.reset_index()
  return df

if __name__ == "__main__":
  kw = ["Paris travel", "Bali vacation"]
  df = fetch_google_trends(kw)
  df.to_csv("data/google_trends.csv", index=False)
  print("✅ Google Trends data saved to data/google_trends.csv")
