"""Affichage des alertes de trafic élevé."""
import streamlit as st

from components.metrics import number


def show_alerts(df, limit=5):
    """Affiche les dernières alertes, de la plus récente à la plus ancienne."""
    alerts = df[df["alert"]].sort_values("predicted_for", ascending=False)
    if alerts.empty:
        st.success("Aucune alerte de trafic élevé.", icon="✅")
        return

    st.caption(f"{len(alerts)} alerte(s) au total, les {min(limit, len(alerts))} dernières :")
    for row in alerts.head(limit).itertuples():
        trend = "en hausse" if row.change > 0 else "en baisse"
        st.error(
            f"**Heavy Traffic** prévu le {row.predicted_for:%d/%m/%Y à %H:%M} : "
            f"{number(row.predicted_volume)} véhicules ({trend} de {number(abs(row.change))}). "
            f"Détecté à {row.processed_at:%H:%M:%S}.", icon="🚨")
