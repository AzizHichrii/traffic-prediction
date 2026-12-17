from pathlib import Path
from pyspark.sql import functions as F
from src.config.spark_config import get_spark_session

RAW = "data/raw/Metro_Interstate_Traffic_Volume.csv"
BRONZE = "data/bronze/traffic"

SCHEMA = """holiday STRING, temp DOUBLE, rain_1h DOUBLE, snow_1h DOUBLE,
clouds_all INT, weather_main STRING, weather_description STRING,
date_time TIMESTAMP, traffic_volume INT"""


def load_raw(spark):
    if not Path(RAW).exists():
        raise FileNotFoundError(f"Fichier manquant : {RAW}")
    return spark.read.csv(
        RAW, header=True, schema=SCHEMA, enforceSchema=False,
        timestampFormat="yyyy-MM-dd HH:mm:ss",
    )


if __name__ == "__main__":
    spark = get_spark_session()
    df = load_raw(spark)

    rows = df.count()
    bad_dates = df.filter(F.col("date_time").isNull()).count()
    print("Lignes :", rows, "| Dates invalides :", bad_dates)
    assert rows > 0 and bad_dates == 0, "Vérifie le CSV"

    (df.withColumn("source", F.lit("UCI_492"))
       .withColumn("ingested_at", F.current_timestamp())
       .write.mode("overwrite").parquet(BRONZE))

    df.show(5, truncate=False)
    df.printSchema()
    spark.stop()