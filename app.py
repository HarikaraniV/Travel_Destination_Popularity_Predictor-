import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from streamlit_folium import st_folium

# -------------------------------
# Load data
# -------------------------------
@st.cache_data
def load_data():
    return pd.read_csv("simulated_travel_data.csv", parse_dates=["date"])

df = load_data()
destinations = df["destination"].unique()

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🌍 Travel Destination Popularity Predictor")

# Multi-destination selection
selected_destinations = st.multiselect(
    "Select one or more destinations:",
    options=destinations,
    default=[destinations[0]]
)

# Forecast horizon in weeks
# Forecast horizon in weeks (dropdown menu)
horizon_weeks = st.selectbox(
    "Select forecast horizon (weeks):",
    options=[4, 8, 12, 24, 36, 52],
    index=2  # default = 12 weeks
)

# -------------------------------
# Forecast Function
# -------------------------------
def forecast_destination(dest, weeks):
    subset = df[df["destination"] == dest][["date", "search_interest"]].rename(
        columns={"date": "ds", "search_interest": "y"}
    )

    model = Prophet(weekly_seasonality=True, yearly_seasonality=True)
    model.fit(subset)

    future = model.make_future_dataframe(periods=weeks * 7)  # days
    forecast = model.predict(future)
    return model, forecast

# -------------------------------
# Forecasting for Multiple Destinations
# -------------------------------

st.subheader("📊 Destination Popularity Ranking")
all_forecasts = {}
plt.figure(figsize=(12, 6))

for dest in selected_destinations:
    model, forecast = forecast_destination(dest, horizon_weeks)
    all_forecasts[dest] = forecast

    plt.plot(forecast["ds"], forecast["yhat"], label=dest)

plt.legend()
plt.xlabel("Date")
plt.ylabel("Predicted Popularity")
plt.title("Forecasted Popularity Trends")
st.pyplot(plt)

# -------------------------------
# Ranking Bar Chart (interactive)
# -------------------------------


ranking_data = []
for dest, forecast in all_forecasts.items():
    avg_popularity = forecast.tail(horizon_weeks * 7)["yhat"].mean()
    ranking_data.append({"destination": dest, "avg_forecast_popularity": avg_popularity})

ranking_df = pd.DataFrame(ranking_data).sort_values(by="avg_forecast_popularity", ascending=False)

import plotly.express as px  # put this import at the top of your file

# Interactive Ranking Bar Chart


fig = px.bar(
    ranking_df,
    x="avg_forecast_popularity",
    y="destination",
    orientation="h",
    color="avg_forecast_popularity",
    color_continuous_scale="viridis",
    title=f"Average Forecasted Popularity (Next {horizon_weeks} Weeks)"
)

fig.update_layout(
    xaxis_title="Average Forecast Popularity",
    yaxis_title="Destination",
    height=600
)

st.plotly_chart(fig, use_container_width=True)




# -------------------------------
# World Map Visualization
# -------------------------------
st.subheader("🗺️ World Map of Forecasted Popularity")

# Coordinates for destinations (add as many as needed)
destination_coords = {
    "Paris": [48.8566, 2.3522],
    "Bali": [-8.3405, 115.0920],
    "New York": [40.7128, -74.0060],
    "Tokyo": [35.6762, 139.6503],
    "Sydney": [-33.8688, 151.2093],
    "Dubai": [25.276987, 55.296249],
    "London": [51.5072, -0.1276],
    "Rome": [41.9028, 12.4964],
    "Singapore": [1.3521, 103.8198],
    "Cape Town": [-33.9249, 18.4241],
    "Barcelona": [41.3851, 2.1734],
    "Bangkok": [13.7563, 100.5018],
    "Los Angeles": [34.0522, -118.2437],
    "Istanbul": [41.0082, 28.9784],
    "Amsterdam": [52.3676, 4.9041],
    "Hong Kong": [22.3193, 114.1694],
    "Maldives": [3.2028, 73.2207],
    "Phuket": [7.8804, 98.3923],
    "Berlin": [52.5200, 13.4050],
    "Hawaii": [21.3069, -157.8583],
    "Venice": [45.4408, 12.3155],
    "Prague": [50.0755, 14.4378],
    "Toronto": [43.6532, -79.3832],
    "Rio de Janeiro": [-22.9068, -43.1729],
    "Moscow": [55.7558, 37.6173],
}

# Center map
m = folium.Map(location=[20, 0], zoom_start=2)

# Add bubbles for each destination
for _, row in ranking_df.iterrows():
    dest = row["destination"]
    popularity = row["avg_forecast_popularity"]
    coords = destination_coords.get(dest)

    if coords:
        folium.CircleMarker(
            location=coords,
            radius=max(5, popularity / 50),  # bubble size scaled
            color="blue",
            fill=True,
            fill_opacity=0.6,
            tooltip=f"{dest}: {popularity:.2f}"
        ).add_to(m)

# Render in Streamlit
st_folium(m, width=800, height=500)
