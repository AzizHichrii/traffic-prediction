"""Page 2 : analyse du trafic historique."""
import pandas as pd
import streamlit as st

from components import charts
from components.metrics import metric_row, number
from utils.data_loader import WEEKDAYS, load_history

st.title("Analyse du trafic")
history = load_history()

# Filtres : une seule ligne, appliquée à tous les graphiques de la page
dates, days, weathers = st.columns([1.4, 1, 1])
first, last = history["date_time"].min().date(), history["date_time"].max().date()
period = dates.date_input("Période", (first, last), min_value=first, max_value=last)
day_type = days.selectbox("Jours", ["Tous", "Semaine", "Week-end"])
weather = weathers.multiselect("Météo", sorted(history["weather_main"].unique()),
                               placeholder="Toutes")

if len(period) != 2:
    st.info("Choisis une date de début et une date de fin.")
    st.stop()

df = history[history["date_time"].between(pd.Timestamp(period[0]),
                                          pd.Timestamp(period[1]) + pd.Timedelta(days=1),
                                          inclusive="left")]
if day_type != "Tous":
    df = df[(df["weekday"] >= 5) == (day_type == "Week-end")]
if weather:
    df = df[df["weather_main"].isin(weather)]
if df.empty:
    st.warning("Aucune observation avec ces filtres.")
    st.stop()

by_hour = df.groupby("hour", as_index=False)["traffic_volume"].mean()
peak = by_hour.loc[by_hour["traffic_volume"].idxmax()]
metric_row([
    ("Heures sélectionnées", number(len(df))),
    ("Volume moyen", number(df["traffic_volume"].mean())),
    ("Heure la plus chargée", f"{int(peak['hour'])} h"),
    ("Volume à cette heure", number(peak["traffic_volume"])),
])

time_tab, hour_tab, weather_tab, data_tab = st.tabs(
    ["Dans le temps", "Heures et jours", "Météo", "Données"])

with time_tab:
    st.subheader("Trafic moyen par jour")
    daily = df.set_index("date_time")["traffic_volume"].resample("D").mean().reset_index()
    st.plotly_chart(charts.line(daily, "date_time", "traffic_volume"), width="stretch")
    st.subheader("Distribution des volumes")
    st.plotly_chart(charts.histogram(df, "traffic_volume"), width="stretch")

with hour_tab:
    left, right = st.columns(2)
    left.subheader("Par heure")
    left.plotly_chart(charts.bar(by_hour, "hour", "traffic_volume", "Heure"), width="stretch")
    by_day = df.groupby("weekday", as_index=False)["traffic_volume"].mean()
    by_day["day"] = by_day["weekday"].map(dict(enumerate(WEEKDAYS)))
    right.subheader("Par jour")
    right.plotly_chart(charts.bar(by_day, "day", "traffic_volume"), width="stretch")
    st.subheader("Par jour et par heure")
    table = df.pivot_table(index="weekday", columns="hour", values="traffic_volume")
    table.index = [WEEKDAYS[i] for i in table.index]
    st.plotly_chart(charts.heatmap(table), width="stretch")

with weather_tab:
    st.subheader("Trafic moyen selon la météo")
    by_weather = (df.groupby("weather_main")["traffic_volume"].agg(["mean", "count"])
                  .reset_index().sort_values("mean", ascending=False))
    # Les météos trop rares donnent des moyennes trompeuses
    common = by_weather[by_weather["count"] >= 30]
    if common.empty:
        st.info("Moins de 30 heures par météo : pas assez pour comparer.")
    else:
        st.plotly_chart(charts.bar(common, "weather_main", "mean", "", "Volume moyen",
                                   horizontal=True), width="stretch")
    st.caption("Seules les météos avec au moins 30 heures sont affichées. La météo dépend aussi "
               "de l'heure : le brouillard, par exemple, arrive surtout quand le trafic est faible.")

with data_tab:
    st.dataframe(df.drop(columns=["hour", "weekday"]), width="stretch", hide_index=True)
