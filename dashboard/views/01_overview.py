"""Page 1 : vue générale du trafic."""
import streamlit as st

from components import charts
from components.metrics import level_text, metric_row, number
from utils.data_loader import load_history, load_stream, load_test_predictions

st.title("Trafic de l'autoroute I-94")
st.caption("Données horaires UCI (ID 492), d'octobre 2012 à septembre 2018.")

history = load_history()
stream = load_stream()

metric_row([
    ("Heures observées", number(len(history))),
    ("Volume moyen", number(history["traffic_volume"].mean())),
    ("Volume maximal", number(history["traffic_volume"].max())),
])

# La situation actuelle vient du streaming, ou du test si rien n'est arrivé
ready = stream[stream["status"] == "ok"] if not stream.empty else stream
if not ready.empty:
    last = ready.iloc[-1]
    volume, predicted, level = last["traffic_volume"], last["predicted_volume"], last["level"]
    when, source = last["date_time"], "simulation en temps réel"
else:
    tests = load_test_predictions()
    last = tests.iloc[-1]
    when, source = last["date_time"], "dernière heure du jeu de test"
    volume = history.loc[history["date_time"] == when, "traffic_volume"].iloc[0]
    predicted, level = last["predicted"], last["level_pred"]

st.subheader(f"Situation le {when:%d/%m/%Y à %H:%M}")
st.caption(f"Source : {source}. La prédiction concerne l'heure suivante.")
metric_row([
    ("Dernier volume", number(volume)),
    ("Volume prédit", number(predicted), f"{predicted - volume:+.0f} véhicules"),
    ("Niveau de trafic prédit", level_text(level)),
])

st.subheader("Trafic moyen par mois")
monthly = (history.set_index("date_time")["traffic_volume"].resample("MS").mean().reset_index())
st.plotly_chart(charts.line(monthly, "date_time", "traffic_volume"), width="stretch")
st.caption("Le trou entre août 2014 et juin 2015 vient du dataset : aucune mesure sur cette période.")
