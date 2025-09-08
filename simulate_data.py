import pandas as pd
import numpy as np

# -------------------------------
# Simulate Travel Data
# -------------------------------
np.random.seed(42)

# List of 25 destinations (you can expand further)
destinations = [
    "Paris", "Bali", "New York", "Tokyo", "Sydney",
    "Dubai", "London", "Rome", "Singapore", "Cape Town",
    "Barcelona", "Bangkok", "Los Angeles", "Istanbul", "Amsterdam",
    "Hong Kong", "Maldives", "Phuket", "Berlin", "Hawaii",
    "Venice", "Prague", "Toronto", "Rio de Janeiro", "Moscow"
]

# Date range (3 years of daily data)
dates = pd.date_range(start="2020-01-01", end="2023-12-31", freq="D")

data = []

for dest in destinations:
    base = np.random.randint(30, 100)  # baseline popularity
    seasonality = 20 * np.sin(np.linspace(0, 3 * np.pi, len(dates)))  # seasonal effect
    noise = np.random.normal(0, 10, len(dates))  # random noise

    popularity = base + seasonality + noise
    popularity = np.clip(popularity, 0, None)  # no negative values

    df_temp = pd.DataFrame({
        "date": dates,
        "destination": dest,
        "search_interest": popularity
    })

    data.append(df_temp)

# Combine all destinations
df = pd.concat(data)

# Save to CSV
df.to_csv("simulated_travel_data.csv", index=False)

print("✅ simulated_travel_data.csv generated successfully!")
