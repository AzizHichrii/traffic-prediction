"""
Étape 5 - Ingestion : CSV brut -> couche Bronze (Parquet).

La couche Bronze garde les données telles qu'elles sont dans le fichier
d'origine. On ajoute seulement la source et la date d'ingestion.

Lancement : python -m src.ingestion.load_data
"""
from pathlib import Path

from pyspark.sql import functions as F

from src.config.settings import BRONZE, DATE_FORMAT, RAW
from src.config.spark_config import get_spark_session

# Types imposés à la main : plus rapide et plus sûr que de laisser Spark
# deviner. temp est en Kelvin, rain_1h et snow_1h en mm, clouds_all en %.
SCHEMA = """holiday STRING, temp DOUBLE, rain_1h DOUBLE, snow_1h DOUBLE,
clouds_all INT, weather_main STRING, weather_description STRING,
date_time TIMESTAMP, traffic_volume INT"""


def load_raw(spark, path=RAW):
    """Lit le CSV brut et retourne un DataFrame Spark typé."""
    # Message clair si le fichier n'a pas été téléchargé
    if not Path(path).exists():
        raise FileNotFoundError(f"Fichier manquant : {path}")
    # enforceSchema=False : Spark vérifie que les noms de colonnes du CSV
    # correspondent au schéma, au lieu de les ignorer
    return spark.read.csv(
        Path(path).as_posix(), header=True, schema=SCHEMA, enforceSchema=False,
        timestampFormat=DATE_FORMAT,
    )


if __name__ == "__main__":
    spark = get_spark_session()
    df = load_raw(spark)

    # Contrôle : une date illisible devient NULL, on compte donc les NULL
    rows = df.count()
    bad_dates = df.filter(F.col("date_time").isNull()).count()
    print("Lignes :", rows, "| Dates invalides :", bad_dates)
    # On arrête tout si le fichier est vide ou si une date est invalide
    assert rows > 0 and bad_dates == 0, "Vérifie le CSV"

    # Ajout de la traçabilité, puis écriture en Parquet.
    # overwrite : relancer le script remplace l'ancienne version.
    (df.withColumn("source", F.lit("UCI_492"))
       .withColumn("ingested_at", F.current_timestamp())
       .write.mode("overwrite").parquet(BRONZE))

    df.show(5, truncate=False)
    df.printSchema()
    spark.stop()