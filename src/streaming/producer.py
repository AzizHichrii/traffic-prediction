"""
Étape 12 - Producteur : simule l'arrivée du trafic en temps réel.

Lit les observations de la couche Silver et écrit un fichier JSON par heure
de trafic dans data/streaming/input/. Spark lira ce dossier à l'étape 13.

Par défaut, la simulation commence le 26/02/2018 : les modèles n'ont jamais
vu ces données pendant l'entraînement.

Lancement : python -m src.streaming.producer --interval 1 --limit 48
Arrêt     : Ctrl + C (la simulation reprend où elle s'est arrêtée)
"""
import argparse
import json
import os
import time
from pathlib import Path

from pyspark.sql import functions as F

from src.config.settings import DATE_FORMAT, SILVER, STREAM_INPUT, STREAM_START
from src.config.spark_config import get_spark_session
from src.utils.files import require
from src.utils.logger import get_logger

logger = get_logger("producer")
INPUT_DIR = Path(STREAM_INPUT)
FIELDS = ["date_time", "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
          "weather_main", "weather_description", "traffic_volume"]


def load_events(start, limit):
    """Retourne les observations à envoyer, triées par date."""
    require(SILVER, "python main.py clean")
    spark = get_spark_session()
    df = spark.read.parquet(SILVER).filter(F.col("date_time") >= start).orderBy("date_time")
    if limit:
        df = df.limit(limit)

    # La date devient du texte, car le format JSON n'a pas de type date
    rows = (df.withColumn("date_time", F.date_format("date_time", DATE_FORMAT))
            .select(FIELDS).collect())
    spark.stop()  # Spark ne sert plus : l'envoi se fait en Python simple
    return [row.asDict() for row in rows]


def is_valid(event):
    """Une observation sans date ou avec un volume négatif est refusée."""
    volume = event["traffic_volume"]
    return event["date_time"] is not None and volume is not None and volume >= 0


def send(event):
    """
    Écrit l'événement dans un fichier JSON.

    Retourne False si cet événement a déjà été envoyé (doublon).
    """
    name = event["date_time"].replace("-", "").replace(":", "").replace(" ", "_")
    target = INPUT_DIR / f"{name}.json"
    if target.exists():
        return False

    # On écrit d'abord un fichier caché (ignoré par Spark), puis on le
    # renomme : Spark ne peut donc jamais lire un fichier incomplet
    temp = INPUT_DIR / f".{name}.tmp"
    temp.write_text(json.dumps(event), encoding="utf-8")
    os.replace(temp, target)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulateur de trafic")
    parser.add_argument("--interval", type=float, default=1.0, help="secondes entre deux envois")
    parser.add_argument("--limit", type=int, default=0, help="nombre d'observations (0 = toutes)")
    parser.add_argument("--start", default=STREAM_START, help="date de début (AAAA-MM-JJ)")
    args = parser.parse_args()

    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    events = load_events(args.start, args.limit)
    logger.info("%d observations à envoyer", len(events))

    count = {"sent": 0, "duplicate": 0, "invalid": 0, "error": 0}
    try:
        for event in events:
            if not is_valid(event):
                count["invalid"] += 1
                continue
            try:
                if not send(event):
                    count["duplicate"] += 1
                    continue
            except OSError as error:
                # Un problème d'écriture ne doit pas arrêter la simulation
                count["error"] += 1
                logger.error("Erreur d'envoi : %s", error)
                continue

            count["sent"] += 1
            print(f"Envoyé : {event['date_time']} | volume = {event['traffic_volume']}", flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        logger.info("Simulation arrêtée")

    logger.info("Bilan : %s", count)
