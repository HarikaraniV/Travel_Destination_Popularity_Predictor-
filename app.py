import pandas as pd
import numpy as np
import streamlit as st
from prophet import Prophet
import plotly.express as px
import matplotlib.pyplot as plt

# -----------------------------
# Load data with caching
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("simulated_travel_data.csv", parse_dates=["date"])
    return df

df = load_data()

# -----------------------------
# Destination info (budget + segment)
# -----------------------------
destination_info = {
    "Paris": {"budget": 1500, "segment": "Romantic"}, "Bali": {"budget": 1000, "segment": "Adventure"},
    "Tokyo": {"budget": 1800, "segment": "Family"}, "New York": {"budget": 2000, "segment": "Urban"},
    "London": {"budget": 1700, "segment": "Cultural"}, "Sydney": {"budget": 2200, "segment": "Adventure"},
    "Rome": {"budget": 1400, "segment": "Cultural"}, "Barcelona": {"budget": 1300, "segment": "Romantic"},
    "Dubai": {"budget": 1600, "segment": "Luxury"}, "Bangkok": {"budget": 900, "segment": "Adventure"},
    "Cape Town": {"budget": 1200, "segment": "Adventure"}, "Istanbul": {"budget": 1100, "segment": "Cultural"},
    "Singapore": {"budget": 1500, "segment": "Family"}, "Hawaii": {"budget": 2000, "segment": "Romantic"},
    "Amsterdam": {"budget": 1600, "segment": "Cultural"}, "Maldives": {"budget": 2500, "segment": "Luxury"},
    "Venice": {"budget": 1700, "segment": "Romantic"}, "Los Angeles": {"budget": 1900, "segment": "Urban"},
    "Athens": {"budget": 1200, "segment": "Cultural"}, "Zurich": {"budget": 2100, "segment": "Luxury"},
    "Prague": {"budget": 1300, "segment": "Romantic"}, "Rio de Janeiro": {"budget": 1400, "segment": "Adventure"},
    "Moscow": {"budget": 1600, "segment": "Cultural"}, "Beijing": {"budget": 1500, "segment": "Cultural"},
    "Seoul": {"budget": 1400, "segment": "Urban"}, "Lisbon": {"budget": 1200, "segment": "Romantic"},
    "Budapest": {"budget": 1100, "segment": "Cultural"}, "Florence": {"budget": 1300, "segment": "Romantic"},
    "Edinburgh": {"budget": 1250, "segment": "Cultural"}, "Copenhagen": {"budget": 1400, "segment": "Cultural"},
    "Buenos Aires": {"budget": 1000, "segment": "Adventure"}, "Bangor": {"budget": 900, "segment": "Adventure"},
    "Stockholm": {"budget": 1500, "segment": "Cultural"}, "Vienna": {"budget": 1600, "segment": "Cultural"},
    "Toronto": {"budget": 1700, "segment": "Family"}, "San Francisco": {"budget": 1900, "segment": "Urban"},
    "Venice Beach": {"budget": 1300, "segment": "Beach"}, "Mumbai": {"budget": 1200, "segment": "Urban"},
    "Delhi": {"budget": 1100, "segment": "Urban"}, "Kuala Lumpur": {"budget": 1000, "segment": "Adventure"},
    "Phuket": {"budget": 1100, "segment": "Beach"}, "Oslo": {"budget": 1600, "segment": "Cultural"},
    "Reykjavik": {"budget": 2000, "segment": "Adventure"}, "Montreal": {"budget": 1500, "segment": "Family"},
    "Lima": {"budget": 1000, "segment": "Adventure"}, "Mexico City": {"budget": 1100, "segment": "Urban"},
    "Honolulu": {"budget": 2400, "segment": "Beach"}, "Jerusalem": {"budget": 1200, "segment": "Cultural"},
    "Bangkok Island": {"budget": 1000, "segment": "Adventure"}, "Santiago": {"budget": 1100, "segment": "Adventure"}
}

df["budget"] = df["destination"].map(lambda x: destination_info.get(x, {}).get("budget", 1500))
df["segment"] = df["destination"].map(lambda x: destination_info.get(x, {}).get("segment", "Adventure"))

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.title("🌍 Travel Destination Popularity Predictor")

# Multi-destination selection
selected_destinations = st.sidebar.multiselect(
    "Choose destinations", df["destination"].unique(), default=["Paris", "Bali"]
)

forecast_weeks = st.sidebar.selectbox(
    "Select forecast horizon (weeks)", [4, 8, 12, 24, 52], index=1
)

# Plan My Trip mode
st.sidebar.markdown("## ✈️ Plan My Trip")
user_budget = st.sidebar.number_input(
    "Enter your budget ($)", min_value=500, max_value=5000, step=100, value=1500
)
user_month = st.sidebar.selectbox("Preferred Travel Month", list(range(1, 13)))

if st.sidebar.button("Suggest Destinations"):
    affordable = df[df["budget"] <= user_budget]
    month_df = affordable[affordable["date"].dt.month == user_month]
    top_dest = month_df.groupby("destination")["popularity"].mean().sort_values(ascending=False).head(3)
    st.subheader(f"🌍 Top 3 Destinations for your budget (${user_budget}) in Month {user_month}")
    st.table(top_dest)

# Travel Segment mode
st.sidebar.markdown("## 🌐 Explore by Segment")
segments = df["segment"].unique().tolist()
selected_segment = st.sidebar.selectbox("Choose a segment", segments)

if st.sidebar.button("Show Segment Forecast"):
    seg_df = df[df["segment"] == selected_segment]
    seg_rank = seg_df.groupby("destination")["popularity"].mean().sort_values(ascending=False)
    st.subheader(f"📊 Top Destinations in {selected_segment} Segment")
    st.bar_chart(seg_rank)

# -----------------------------
# Multi-Destination Forecast (Same Chart)
# -----------------------------
st.title("📈 Multi-Destination Popularity Forecast")

if selected_destinations:
    plt.figure(figsize=(12, 6))
    for dest in selected_destinations:
        dest_df = df[df["destination"] == dest][["date", "popularity"]].rename(columns={"date": "ds", "popularity": "y"})
        
        model = Prophet(weekly_seasonality=True, yearly_seasonality=True)
        model.fit(dest_df)
        
        future = model.make_future_dataframe(periods=forecast_weeks * 7)
        forecast = model.predict(future)
        
        plt.plot(forecast["ds"], forecast["yhat"], label=dest)
    
    plt.xlabel("Date")
    plt.ylabel("Popularity")
    plt.title(f"Popularity Forecast for Selected Destinations ({forecast_weeks} weeks)")
    plt.legend()
    plt.grid(True)
    st.pyplot(plt)

# -----------------------------
# Interactive Ranking Bar Chart
# -----------------------------
st.subheader("🏆 Destination Popularity Ranking")
rank_df = df.groupby("destination")["popularity"].mean().reset_index().sort_values("popularity", ascending=False)
fig_rank = px.bar(rank_df, x="destination", y="popularity", title="Average Popularity", color="popularity")
st.plotly_chart(fig_rank)

# -----------------------------
# World Map Visualization
# -----------------------------
st.subheader("🗺️ World Map of Destinations")
coordinates = {
    "Paris": [48.8566, 2.3522], "Bali": [-8.3405, 115.0920], "Tokyo": [35.6762, 139.6503],
    "New York": [40.7128, -74.0060], "London": [51.5074, -0.1278], "Sydney": [-33.8688, 151.2093],
    "Rome": [41.9028, 12.4964], "Barcelona": [41.3851, 2.1734], "Dubai": [25.276987, 55.296249],
    "Bangkok": [13.7563, 100.5018], "Cape Town": [-33.9249, 18.4241], "Istanbul": [41.0082, 28.9784],
    "Singapore": [1.3521, 103.8198], "Hawaii": [21.3069, -157.8583], "Amsterdam": [52.3676, 4.9041],
    "Maldives": [3.2028, 73.2207], "Venice": [45.4408, 12.3155], "Los Angeles": [34.0522, -118.2437]
}

map_df = rank_df.copy()
map_df["lat"] = map_df["destination"].map(lambda x: coordinates.get(x, [0, 0])[0])
map_df["lon"] = map_df["destination"].map(lambda x: coordinates.get(x, [0, 0])[1])

fig_map = px.scatter_geo(
    map_df,
    lat="lat", lon="lon",
    hover_name="destination",
    size="popularity",
    projection="natural earth",
    title="World Map of Destination Popularity"
)
st.plotly_chart(fig_map)
