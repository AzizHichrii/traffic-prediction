import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql import functions as F
from src.config.spark_config import get_spark_session

SILVER = "data/silver/traffic"
FIG = "reports/figures"


def save(name):
    plt.tight_layout()
    plt.savefig(f"{FIG}/{name}.png", dpi=120)
    plt.close()


def avg_by(df, col):
    return df.groupBy(col).agg(F.avg("traffic_volume").alias("avg")).orderBy(col).toPandas()


if __name__ == "__main__":
    spark = get_spark_session()
    df = (spark.read.parquet(SILVER)
          .withColumn("hour", F.hour("date_time"))
          .withColumn("weekday", F.weekday("date_time")))  # 0 = lundi

    df.select("traffic_volume", "temp", "rain_1h", "clouds_all").summary().show()

    pdf = df.select("traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all").toPandas()

    sns.histplot(pdf["traffic_volume"], bins=40)
    save("01_distribution")

    for i, col in enumerate(["hour", "weekday"], start=2):
        data = avg_by(df, col)
        sns.barplot(data=data, x=col, y="avg")
        save(f"0{i}_by_{col}")

    heat = df.groupBy("weekday").pivot("hour").avg("traffic_volume").orderBy("weekday")
    sns.heatmap(heat.toPandas().set_index("weekday"), cmap="YlOrRd")
    save("04_heatmap")

    sns.heatmap(pdf.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    save("05_correlation")

    weather = avg_by(df, "weather_main")
    sns.barplot(data=weather, x="avg", y="weather_main")
    save("06_weather")

    print(weather.to_string(index=False))
    print("Graphiques enregistrés dans", FIG)
    spark.stop()