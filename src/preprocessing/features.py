from pyspark.sql import functions as F, Window
from src.config.spark_config import get_spark_session

SILVER = "data/silver/traffic"
GOLD = "data/gold/traffic"


def shift(df, hours, name):
    """Volume à (date_time + décalage) : négatif = passé, positif = futur."""
    other = df.select(
        (F.col("date_time") - F.expr(f"INTERVAL {hours} HOURS")).alias("date_time"),
        F.col("traffic_volume").alias(name),
    )
    return df.join(other, "date_time", "left")


def build_features(df):
    df = (df
          .withColumn("hour", F.hour("date_time"))
          .withColumn("day_of_week", F.weekday("date_time"))  # 0 = lundi
          .withColumn("day", F.dayofmonth("date_time"))
          .withColumn("month", F.month("date_time"))
          .withColumn("year", F.year("date_time"))
          .withColumn("is_weekend", (F.col("day_of_week") >= 5).cast("int"))
          .withColumn("is_rush_hour", (
              (F.col("is_weekend") == 0)
              & (F.col("hour").between(6, 8) | F.col("hour").between(15, 17))
          ).cast("int")))

    for h in (1, 2, 3, 24):
        df = shift(df, -h, f"traffic_lag_{h}")

    # Moyenne des 3 dernières heures, heure actuelle incluse
    last3 = Window.orderBy(F.col("date_time").cast("long")).rangeBetween(-2 * 3600, 0)
    df = df.withColumn("rolling_mean_3", F.avg("traffic_volume").over(last3))

    df = shift(df, 1, "target_traffic")

    needed = [f"traffic_lag_{h}" for h in (1, 2, 3, 24)] + ["target_traffic"]
    return df.dropna(subset=needed).orderBy("date_time")


if __name__ == "__main__":
    spark = get_spark_session()
    silver = spark.read.parquet(SILVER)
    gold = build_features(silver)
    gold.write.mode("overwrite").parquet(GOLD)

    result = spark.read.parquet(GOLD)
    print("Silver :", silver.count(), "| Gold :", result.count())
    result.orderBy("date_time").select(
        "date_time", "traffic_lag_1", "traffic_volume", "target_traffic"
    ).show(5)
    spark.stop()