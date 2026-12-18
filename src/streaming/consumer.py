"""
Étapes 13 et 14 - Consommateur : prédit le trafic en continu.

Spark surveille data/streaming/input/. À chaque nouveau groupe de fichiers
(micro-batch), il nettoie les données, calcule les variables, applique les
deux modèles et enregistre les résultats dans data/streaming/output/.

Lancement : python -m src.streaming.consumer
Arrêt     : Ctrl + C
"""
import argparse
import time
from datetime import timedelta
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType, IntegerType, StringType, StructField, StructType, TimestampType,
)

from src.config.settings import (
    CONGESTION_MODEL, CONGESTION_REPORT, DATE_FORMAT, LAGS, REGRESSION_MODEL,
    SILVER, STREAM_CHECKPOINT, STREAM_INPUT, STREAM_MAX_FILES, STREAM_OUTPUT,
    STREAM_TRIGGER,
)
from src.config.spark_config import get_spark_session
from src.preprocessing.clean_data import clean
from src.preprocessing.features import add_features
from src.utils.files import read_json, require
from src.utils.logger import get_logger

logger = get_logger("consumer")
INPUT_DIR = Path(STREAM_INPUT)

# Schéma imposé : un flux ne doit pas dépendre d'une détection automatique.
# date_time et traffic_volume sont obligatoires (contrôlés dans valid_events).
SCHEMA = StructType([
    StructField("date_time", TimestampType()),
    StructField("holiday", StringType()),
    StructField("temp", DoubleType()),
    StructField("rain_1h", DoubleType()),
    StructField("snow_1h", DoubleType()),
    StructField("clouds_all", IntegerType()),
    StructField("weather_main", StringType()),
    StructField("weather_description", StringType()),
    StructField("traffic_volume", IntegerType()),
])
COLUMNS = SCHEMA.fieldNames()


def valid_events(df):
    """Retire les événements inutilisables et remplit les champs facultatifs."""
    return (df.filter("date_time IS NOT NULL AND traffic_volume >= 0")
            .fillna({"holiday": "None", "snow_1h": 0.0, "clouds_all": 0,
                     "weather_main": "Unknown", "weather_description": "unknown"}))


def load_history(spark, first_date):
    """
    Retourne les 24 heures qui précèdent le micro-batch.

    Elles servent à calculer les lags. Elles viennent des fichiers déjà reçus
    et, pour le début de la simulation, des archives (couche Silver).
    """
    start = first_date - timedelta(hours=24)
    in_window = (F.col("date_time") >= start) & (F.col("date_time") < first_date)
    archive = spark.read.parquet(SILVER).select(COLUMNS).filter(in_window)

    # Le nom d'un fichier contient sa date : on lit seulement les fichiers utiles
    low, high = (d.strftime("%Y%m%d_%H%M%S") for d in (start, first_date))
    files = sorted(p for p in INPUT_DIR.glob("*.json") if low <= p.stem < high)
    if not files:
        return archive

    received = valid_events(
        spark.read.schema(SCHEMA).json([str(p) for p in files], timestampFormat=DATE_FORMAT)
    )
    # Archives = seulement ce qui précède le premier événement reçu
    first_received = received.agg(F.min("date_time")).first()[0]
    if first_received is not None:
        archive = archive.filter(F.col("date_time") < first_received)
    return archive.unionByName(received)


def make_processor(volume_model, level_model, level_names):
    """Prépare la fonction que Spark appelle pour chaque micro-batch."""
    names = F.create_map(*[F.lit(x) for pair in level_names.items() for x in pair])

    def process_batch(batch, batch_id):
        spark = batch.sparkSession
        batch = batch.cache()
        received = batch.count()
        events = valid_events(batch)
        first_date = events.agg(F.min("date_time")).first()[0]

        if first_date is None:
            logger.warning("Batch %s : %s reçu(s), aucun valide", batch_id, received)
            batch.unpersist()
            return

        # Historique + nouveaux événements : mêmes règles qu'à l'entraînement
        data = add_features(clean(load_history(spark, first_date).unionByName(events)))
        data = data.filter(F.col("date_time") >= first_date).cache()

        # Sans lags complets (trou dans les données), pas de prédiction possible
        ready = data.dropna(subset=LAGS)
        volume = (volume_model.transform(ready)
                  .select("date_time", F.round("prediction").cast("int").alias("predicted_volume")))
        level = (level_model.transform(ready)
                 .select("date_time", names[F.col("prediction").cast("int").cast("string")].alias("level")))

        change = F.col("predicted_volume") - F.col("traffic_volume")
        result = (data.join(volume, "date_time", "left").join(level, "date_time", "left")
                  .select(
                      "date_time",
                      (F.col("date_time") + F.expr("INTERVAL 1 HOUR")).alias("predicted_for"),
                      "traffic_volume", "predicted_volume", "level",
                      change.alias("change"),
                      (F.col("level") == "Heavy").alias("alert"),
                      "holiday", "temp", "rain_1h", "snow_1h", "clouds_all", "weather_main",
                      F.when(F.col("level").isNull(), "missing_history").otherwise("ok").alias("status"),
                      F.current_timestamp().alias("processed_at"))
                  .fillna({"alert": False})
                  .orderBy("date_time").cache())

        # Un dossier par batch : si Spark rejoue un batch après une panne, il
        # le remplace au lieu de créer des doublons
        result.coalesce(1).write.mode("overwrite").parquet(f"{STREAM_OUTPUT}/batch_id={batch_id}")

        rows = result.collect()
        invalid = received - events.count()
        logger.info("Batch %s : %s reçu(s), %s traité(s), %s invalide(s)",
                    batch_id, received, len(rows), invalid)
        for row in rows:
            if row["alert"]:
                logger.warning(
                    f"ALERTE Heavy Traffic | prévu pour {row['predicted_for']:%d/%m/%Y %H:%M}"
                    f" | {row['predicted_volume']} véhicules ({row['change']:+d})")

        for df in (batch, data, result):
            df.unpersist()

    return process_batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prédiction du trafic en continu")
    parser.add_argument("--once", action="store_true",
                        help="traite les fichiers présents puis s'arrête")
    args = parser.parse_args()

    require(REGRESSION_MODEL, "python main.py train")
    require(CONGESTION_MODEL, "python main.py train")
    spark = get_spark_session()
    INPUT_DIR.mkdir(parents=True, exist_ok=True)

    level_names = read_json(CONGESTION_REPORT)["classes"]
    processor = make_processor(
        PipelineModel.load(REGRESSION_MODEL),
        PipelineModel.load(CONGESTION_MODEL),
        level_names,
    )

    stream = (spark.readStream.schema(SCHEMA)
              .option("timestampFormat", DATE_FORMAT)
              .option("maxFilesPerTrigger", STREAM_MAX_FILES)  # évite un batch géant au démarrage
              .json(str(INPUT_DIR)))
    logger.info("DataFrame streaming : %s", stream.isStreaming)

    # Le checkpoint retient les fichiers déjà traités : après un arrêt, Spark
    # reprend où il s'est arrêté
    trigger = {"availableNow": True} if args.once else {"processingTime": STREAM_TRIGGER}
    query = (stream.writeStream
             .foreachBatch(processor)
             .option("checkpointLocation", STREAM_CHECKPOINT)
             .trigger(**trigger)
             .start())
    logger.info("En attente de données... (Ctrl + C pour arrêter)")

    try:
        while query.isActive:
            time.sleep(1)
        # Flux terminé tout seul : fin normale (--once) ou erreur à afficher
        if query.exception():
            logger.error("Erreur du flux : %s", query.exception())
        spark.stop()
    except KeyboardInterrupt:
        logger.info("Consommateur arrêté")
        try:
            query.stop()
            spark.stop()
        except Exception:
            pass  # Ctrl + C a déjà fermé Spark : il n'y a plus rien à arrêter
