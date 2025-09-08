import pandas as pd
import numpy as np
import os

def generate_synthetic_data(start="2020-01-01", end="2023-12-31"):
  np.random.seed(42)
  dates = pd.date_range(start, end, freq="D")

  destinations = [
    # Europe
    "Paris", "London", "Rome", "Barcelona", "Amsterdam",
    "Berlin", "Prague", "Venice", "Athens", "Lisbon",
    # Asia
    "Tokyo", "Bali", "Bangkok", "Singapore", "Hong Kong",
    "Dubai", "Seoul", "Kuala Lumpur", "Maldives", "Phuket",
    # Americas
    "New York", "Los Angeles", "Rio de Janeiro", "Cancun", "Toronto",
    # Oceania & Africa
    "Sydney", "Melbourne", "Cape Town", "Cairo", "Marrakech"
  ]

  data = []

  for dest in destinations:
    base_search = np.random.randint(40, 80)
    base_bookings = np.random.randint(20, 60)

    for d in dates:
      season_factor = 1.0
      if d.month in [6, 7, 8, 12]:  # holiday/travel seasons
        season_factor = 1.5

      event_flag = 1 if (np.random.rand() < 0.05) else 0
      promo_flag = 1 if (np.random.rand() < 0.07) else 0

      search_interest = base_search * season_factor + np.random.randn() * 5
      flight_bookings = base_bookings * season_factor + np.random.randn() * 3
      hotel_bookings = base_bookings * season_factor + np.random.randn() * 3

      popularity = (
        0.5 * search_interest
        + 0.3 * flight_bookings
        + 0.2 * hotel_bookings
        + 10 * promo_flag
        + 15 * event_flag
      )

      data.append([
        d, dest,
        max(0, search_interest),
        max(0, flight_bookings),
        max(0, hotel_bookings),
        promo_flag, event_flag,
        popularity
      ])

  df = pd.DataFrame(data, columns=[
    "date", "destination", "search_interest",
    "flight_bookings", "hotel_bookings",
    "promo", "event", "popularity"
  ])
  return df

if __name__ == "__main__":
  os.makedirs("data", exist_ok=True)
  df = generate_synthetic_data()
  df.to_csv("data/synthetic_dataset.csv", index=False)
  print("✅ Synthetic dataset saved to data/synthetic_dataset.csv with 25 destinations")
