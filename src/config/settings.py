"""
Réglages du projet : chemins, colonnes, Spark, streaming et dashboard.

Tous les modules lisent leurs réglages ici. Pour changer un chemin ou un
paramètre, il suffit donc de modifier ce fichier.
"""
import os

# --- Données ---
RAW = "data/raw/Metro_Interstate_Traffic_Volume.csv"
BRONZE = "data/bronze/traffic"
SILVER = "data/silver/traffic"
GOLD = "data/gold/traffic"

# --- Modèles et rapports ---
REGRESSION_MODEL = "models/regression/best"
CONGESTION_MODEL = "models/congestion/best"
FIGURES = "reports/figures"
RESULTS = "reports/results"
# Les seuils de congestion sont calculés pendant l'entraînement, puis lus ici
CONGESTION_REPORT = f"{RESULTS}/congestion.json"
REGRESSION_REPORT = f"{RESULTS}/regression.json"
TEST_PREDICTIONS = f"{RESULTS}/test_predictions.csv"
LOG_FILE = "logs/app.log"

# --- Spark ---
SPARK_APP_NAME = "TrafficPrediction"
SPARK_MASTER = "local[*]"       # tous les cœurs du PC
# Les tests demandent moins de mémoire, car ils lancent plusieurs Spark à la fois
SPARK_DRIVER_MEMORY = os.getenv("TRAFFIC_SPARK_MEMORY", "4g")
SPARK_SHUFFLE_PARTITIONS = "4"  # 200 par défaut, trop pour 48 000 lignes

# --- Machine Learning ---
TARGET = "target_traffic"
LABEL = "congestion_label"
CLASSES = ["Low", "Moderate", "Heavy"]  # position = numéro de la classe
SEED = 42                               # mêmes résultats à chaque lancement

# Variables d'entrée, toutes connues au moment de la prédiction.
# traffic_volume est le volume ACTUEL ; la cible est celui de l'heure SUIVANTE.
CATS = ["holiday", "weather_main"]
LAGS = ["traffic_lag_1", "traffic_lag_2", "traffic_lag_3", "traffic_lag_24"]
HISTORY = ["traffic_volume", *LAGS, "rolling_mean_3"]
CONTEXT = ["hour", "day_of_week", "month", "is_weekend", "is_rush_hour",
           "temp", "rain_1h", "snow_1h", "clouds_all"]
NUMS = HISTORY + CONTEXT

# --- Streaming ---
# La variable d'environnement sert aux tests : ils utilisent un autre dossier
STREAM_DIR = os.getenv("TRAFFIC_STREAM_DIR", "data/streaming")
STREAM_INPUT = f"{STREAM_DIR}/input"
STREAM_OUTPUT = f"{STREAM_DIR}/output"
STREAM_CHECKPOINT = f"{STREAM_DIR}/checkpoint"
STREAM_TRIGGER = "5 seconds"    # délai entre deux micro-batches
STREAM_MAX_FILES = 50           # fichiers lus au maximum par micro-batch
STREAM_START = "2018-02-26"     # début de la simulation (période de test)
DATE_FORMAT = "yyyy-MM-dd HH:mm:ss"

# --- Dashboard ---
DASHBOARD_REFRESH_SECONDS = 5
