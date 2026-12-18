"""Page 5 : suivi du streaming, rafraîchi automatiquement."""
import streamlit as st

from components import charts
from components.alerts import show_alerts
from components.metrics import level_text, metric_row, number
from src.config.settings import DASHBOARD_REFRESH_SECONDS
from utils.data_loader import load_stream

st.title("Suivi en temps réel")
st.caption(f"Mise à jour automatique toutes les {DASHBOARD_REFRESH_SECONDS} secondes.")


# Un fragment se relance seul : le reste de la page n'est pas rechargé
@st.fragment(run_every=DASHBOARD_REFRESH_SECONDS)
def monitor():
    df = load_stream()
    if df.empty:
        st.info("Aucune donnée reçue pour le moment.")
        st.code("python main.py stream                # terminal 1\n"
                "python main.py produce --limit 48    # terminal 2", language="powershell")
        return

    last = df.iloc[-1]
    known = last["status"] == "ok"
    st.subheader(f"Dernière observation : {last['date_time']:%d/%m/%Y à %H:%M}")
    metric_row([
        ("Volume observé", number(last["traffic_volume"])),
        ("Volume prédit (heure suivante)", number(last["predicted_volume"]) if known else "-",
         f"{last['change']:+.0f} véhicules" if known else None),
        ("Niveau prédit", level_text(last["level"])),
    ])
    st.caption(f"{number(len(df))} observations reçues. "
               f"Dernier traitement : {df['processed_at'].max():%d/%m/%Y à %H:%M:%S}.")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("Observé et prédit, 48 dernières heures")
        # Décalage d'une heure : on compare la prédiction au volume de l'heure visée
        series = df.set_index("date_time")["traffic_volume"].to_frame("real")
        series = series.join(df.set_index("predicted_for")["predicted_volume"], how="outer")
        series = series.tail(48).rename_axis("when").reset_index()
        st.plotly_chart(charts.real_vs_predicted(series, "when", "real", "predicted_volume"),
                        width="stretch")
    with right:
        st.subheader("Alertes")
        show_alerts(df, limit=3)

    st.subheader("Dernières observations")
    st.dataframe(
        df.tail(10).iloc[::-1][["date_time", "traffic_volume", "predicted_volume", "level",
                                "weather_main", "status", "processed_at"]],
        hide_index=True, width="stretch",
        column_config={"date_time": "Heure", "traffic_volume": "Volume observé",
                       "predicted_volume": "Volume prédit (h+1)", "level": "Niveau prédit",
                       "weather_main": "Météo", "status": "Statut", "processed_at": "Traité à"})


monitor()
