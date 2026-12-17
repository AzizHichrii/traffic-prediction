from pyspark.sql import functions as F, Window
from src.config.spark_config import get_spark_session

BRONZE = "data/bronze/traffic"
SILVER = "data/silver/traffic"


def clean(df):
    df = df.dropDuplicates([c for c in df.columns if c not in ("source", "ingested_at")])
    df = df.dropna(subset=["date_time", "traffic_volume"])

    # Jour férié : noté seulement à minuit, on l'étend à toute la journée
    day = (Window.partitionBy(F.to_date("date_time")).orderBy("date_time")
           .rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing))
    holiday = F.when(F.col("holiday") != "None", F.col("holiday"))
    df = df.withColumn("holiday", F.coalesce(F.first(holiday, True).over(day), F.lit("None")))

    # Une seule ligne par heure
    hour = Window.partitionBy("date_time").orderBy("weather_main", "weather_description")
    df = df.withColumn("rn", F.row_number().over(hour)).filter("rn = 1").drop("rn")

    # Valeurs impossibles : remplacées par la dernière valeur valide
    past = Window.orderBy("date_time").rowsBetween(Window.unboundedPreceding, 0)
    for col, valid in [("temp", F.col("temp") > 200), ("rain_1h", F.col("rain_1h") < 500)]:
        df = df.withColumn(col, F.last(F.when(valid, F.col(col)), True).over(past))

    return df


if __name__ == "__main__":
    spark = get_spark_session()
    bronze = spark.read.parquet(BRONZE)
    silver = clean(bronze)

    silver.write.mode("overwrite").parquet(SILVER)

    result = spark.read.parquet(SILVER)
    print("Bronze :", bronze.count(), "| Silver :", result.count())
    result.select("temp", "rain_1h", "snow_1h", "traffic_volume").summary("min", "max").show()
    result.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in result.columns]).show(vertical=True)
    spark.stop()