"""Page 3 : résultats du modèle de régression et prédiction à la demande."""
from datetime import datetime, time

import pandas as pd
import streamlit as st

from components import charts
from components.metrics import level_text, metric_row, number
from utils.data_loader import (
    load_history, load_regression_errors, load_regression_report, load_test_predictions,
)
from utils.predictor import build_features, next_hour, predict

NAMES = {"baseline": "Référence naïve", "linear": "Linear Regression",
         "random_forest": "Random Forest", "gbt": "GBT"}

st.title("Prédiction du volume de trafic")
report = load_regression_report()
errors = load_regression_errors()
scores = report["test"]

st.caption(f"Modèle choisi : {NAMES[report['best']]}. Scores sur le jeu de test, "
           "jamais utilisé pendant l'entraînement.")
metric_row([
    ("MAE (véhicules)", number(scores["mae"])),
    ("RMSE (véhicules)", number(scores["rmse"])),
    ("R²", f"{scores['r2']:.3f}".replace(".", ",")),
    ("MAE en heure de pointe", number(errors["rush_hours"]["mae"])),
])

result_tab, model_tab, form_tab = st.tabs(
    ["Réel et prédit", "Comparaison des modèles", "Nouvelle prédiction"])

with result_tab:
    tests = load_test_predictions()
    first, last = tests["predicted_for"].min().date(), tests["predicted_for"].max().date()
    start = st.date_input("Semaine à partir du", pd.Timestamp("2018-06-04").date(),
                          min_value=first, max_value=last)
    begin = pd.Timestamp(start)
    week = tests[tests["predicted_for"].between(begin, begin + pd.Timedelta(days=7),
                                                inclusive="left")]
    if week.empty:
        st.info("Aucune prédiction pour cette semaine.")
    else:
        # Les heures absentes restent vides au lieu d'être reliées par un trait
        hourly = week.set_index("predicted_for")[["real", "predicted"]].asfreq("h").reset_index()
        st.plotly_chart(charts.real_vs_predicted(hourly, "predicted_for", "real", "predicted"),
                        width="stretch")
        with st.expander("Voir les valeurs"):
            st.dataframe(week[["predicted_for", "real", "predicted"]], hide_index=True,
                         width="stretch")

with model_tab:
    table = pd.DataFrame(report["validation"]).T.rename(index=NAMES)
    table.columns = ["MAE", "RMSE", "R²"]
    st.subheader("RMSE sur la validation (plus petit = meilleur)")
    st.plotly_chart(charts.bar(table.reset_index(), "index", "RMSE", "", "RMSE", horizontal=True),
                    width="stretch")
    st.dataframe(table, width="stretch")

with form_tab:
    st.write("Décris la situation actuelle : le modèle prédit le trafic de l'heure suivante.")
    weather_names = sorted(load_history()["weather_main"].unique())
    with st.form("prediction"):
        left, middle, right = st.columns(3)
        day = left.date_input("Date", datetime(2018, 9, 12).date())
        hour = left.slider("Heure actuelle", 0, 23, 15)
        volume = left.number_input("Volume actuel", 0, 8000, 5600, 50)

        lag_1 = middle.number_input("Volume il y a 1 h", 0, 8000, 5100, 50)
        lag_2 = middle.number_input("Volume il y a 2 h", 0, 8000, 4900, 50)
        lag_3 = middle.number_input("Volume il y a 3 h", 0, 8000, 4800, 50)
        lag_24 = middle.number_input("Volume hier à la même heure", 0, 8000, 5600, 50)

        weather_main = right.selectbox("Météo", weather_names)
        celsius = right.number_input("Température (°C)", -40.0, 45.0, 20.0, 1.0)
        rain = right.number_input("Pluie (mm/h)", 0.0, 100.0, 0.0, 0.5)
        snow = right.number_input("Neige (mm/h)", 0.0, 10.0, 0.0, 0.1)
        clouds = right.slider("Nuages (%)", 0, 100, 40)
        sent = st.form_submit_button("Prédire", type="primary")

    if sent:
        when = datetime.combine(day, time(hour))
        weather = {"temp": celsius + 273.15, "rain_1h": rain, "snow_1h": snow,  # °C -> Kelvin
                   "clouds_all": clouds, "weather_main": weather_main}
        try:
            prediction, level = predict(
                build_features(when, volume, [lag_1, lag_2, lag_3, lag_24], weather, "None"))
        except Exception as error:
            st.error(f"La prédiction a échoué : {error}")
        else:
            st.subheader(f"Prévision pour {next_hour(when):%d/%m/%Y à %H:%M}")
            metric_row([
                ("Volume prédit", number(prediction), f"{prediction - volume:+.0f} véhicules"),
                ("Niveau de trafic", level_text(level)),
            ])
