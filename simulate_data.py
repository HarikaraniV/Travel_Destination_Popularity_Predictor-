import pandas as pd
import numpy as np

# Expanded list of 50 destinations
destinations = [
    "Paris", "Bali", "Tokyo", "New York", "London", "Sydney", "Rome", "Barcelona",
    "Dubai", "Bangkok", "Cape Town", "Istanbul", "Singapore", "Hawaii",
    "Amsterdam", "Maldives", "Venice", "Los Angeles", "Athens", "Zurich",
    "Prague", "Rio de Janeiro", "Moscow", "Beijing", "Seoul", "Lisbon", "Budapest",
    "Florence", "Edinburgh", "Copenhagen", "Buenos Aires", "Bangor", "Stockholm",
    "Vienna", "Toronto", "San Francisco", "Venice Beach", "Mumbai", "Delhi",
    "Kuala Lumpur", "Phuket", "Oslo", "Reykjavik", "Montreal", "Lima", "Mexico City",
    "Honolulu", "Jerusalem", "Bangkok Island", "Santiago"
]

# Simulation parameters
start_date = "2021-01-01"
end_date = "2023-12-31"
dates = pd.date_range(start=start_date, end=end_date, freq="D")

data = []

np.random.seed(42)  # reproducibility

for dest in destinations:
    base_popularity = np.random.randint(50, 200)  # base popularity
    seasonality = np.sin(np.linspace(0, 3 * 2 * np.pi, len(dates))) * np.random.randint(10, 50)
    
    for i, date in enumerate(dates):
        daily_popularity = base_popularity + seasonality[i] + np.random.normal(0, 5)
        daily_popularity = max(0, daily_popularity)
        data.append([date, dest, daily_popularity])

# Create DataFrame
df = pd.DataFrame(data, columns=["date", "destination", "popularity"])

# Shuffle for realism
df = df.sample(frac=1).reset_index(drop=True)

# Save to CSV
df.to_csv("simulated_travel_data.csv", index=False)

print(f"Simulated dataset created with {len(df)} rows and {len(destinations)} destinations!")
