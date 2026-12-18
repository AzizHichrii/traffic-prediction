"""Page 4 : niveaux de congestion."""
import pandas as pd
import streamlit as st

from components import charts
from components.alerts import show_alerts
from components.metrics import level_text, metric_row, number, percent
from src.config.settings import CLASSES
from utils.data_loader import load_congestion_report, load_stream, load_test_predictions

st.title("Niveaux de congestion")
report = load_congestion_report()
low, high = report["thresholds"]["low"], report["thresholds"]["high"]
st.caption(f"Low : jusqu'à {number(low)} véhicules par heure. Moderate : jusqu'à {number(high)}. "
           f"Heavy : au-dessus. Ces niveaux décrivent un volume, pas une vitesse mesurée.")

stream = load_stream()
tests = load_test_predictions()
sources = ["Jeu de test"] + ([] if stream.empty else ["Temps réel"])
source = st.segmented_control("Données", sources, default=sources[0], required=True)
if source == "Temps réel":
    ready = stream[stream["status"] == "ok"]
    df = pd.DataFrame({"when": ready["predicted_for"], "volume": ready["predicted_volume"],
                       "level": ready["level"]})
else:
    df = pd.DataFrame({"when": tests["predicted_for"], "volume": tests["predicted"],
                       "level": tests["level_pred"]})

if df.empty:
    st.info("Aucune prédiction disponible.")
    st.stop()

metric_row([
    ("Dernier niveau prédit", level_text(df["level"].iloc[-1])),
    ("Heures classées", number(len(df))),
    ("Part de Heavy", percent((df["level"] == "Heavy").mean())),
    ("Recall de Heavy (test)", percent(report["test_per_class"]["Heavy"]["recall"], 1)),
])

left, right = st.columns([1, 2])
left.subheader("Répartition")
left.plotly_chart(charts.level_counts(df["level"]), width="stretch")
right.subheader("Les 7 derniers jours")
recent = df[df["when"] > df["when"].max() - pd.Timedelta(days=7)]
right.plotly_chart(charts.level_timeline(recent, "when", "volume", "level"), width="stretch")

history_tab, quality_tab, alert_tab = st.tabs(
    ["Historique", "Qualité du modèle", "Alertes du temps réel"])
with history_tab:
    st.dataframe(df.sort_values("when", ascending=False), hide_index=True, width="stretch",
                 column_config={"when": "Heure prédite", "volume": "Volume prédit", "level": "Niveau"})
with quality_tab:
    left, right = st.columns(2)
    left.plotly_chart(charts.confusion(report["test_confusion_matrix"]), width="stretch")
    table = pd.DataFrame(report["test_per_class"]).T.reindex(CLASSES)
    table.columns = ["Precision", "Recall", "F1"]
    right.dataframe(table, width="stretch")
    right.caption("Recall : part des vrais cas trouvés. Precision : part des prédictions correctes.")
with alert_tab:
    if stream.empty:
        st.info("Aucune donnée en temps réel. Lance `python main.py stream`, "
                "puis `python main.py produce` dans un autre terminal.")
    else:
        show_alerts(stream, limit=10)
