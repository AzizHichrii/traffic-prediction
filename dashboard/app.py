"""
Dashboard du projet : navigation entre les cinq pages.

Le dashboard lit les résultats déjà produits (Parquet, JSON, CSV). Il
n'entraîne aucun modèle.

Lancement : python main.py dashboard
"""
import sys
from pathlib import Path

import streamlit as st

# Permet d'importer src/ depuis le dashboard
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.append(ROOT)

# Le dossier ne s'appelle pas "pages" : ce nom active le menu automatique de
# Streamlit, qui remplacerait le nôtre quand on ouvre directement une page.
st.set_page_config(page_title="Trafic I-94", page_icon="🚦", layout="wide")

pages = [
    st.Page("views/01_overview.py", title="Vue générale", icon="🏠", default=True),
    st.Page("views/02_traffic_analysis.py", title="Analyse du trafic", icon="📊"),
    st.Page("views/03_traffic_prediction.py", title="Prédiction du volume", icon="📈"),
    st.Page("views/04_congestion_detection.py", title="Niveaux de congestion", icon="🚦"),
    st.Page("views/05_realtime_monitoring.py", title="Temps réel", icon="📡"),
]
st.navigation(pages).run()
