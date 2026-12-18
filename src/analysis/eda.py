"""
Étape 7 - Analyse exploratoire (EDA) sur la couche Silver.

Spark calcule les agrégations, puis les petits résultats sont convertis en
Pandas pour tracer les graphiques dans reports/figures/.

Lancement : python -m src.analysis.eda
"""
from pathlib import Path

import matplotlib
# "Agg" : enregistre les images sans ouvrir de fenêtre.
# Cette ligne doit rester avant l'import de pyplot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pyspark.sql import functions as F

from src.config.settings import FIGURES, SILVER
from src.config.spark_config import get_spark_session
from src.utils.files import require


def save(name):
    """Enregistre le graphique en cours, puis le ferme."""
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/{name}.png", dpi=120)
    plt.close()


def avg_by(df, col):
    """Trafic moyen pour chaque valeur de la colonne col."""
    return df.groupBy(col).agg(F.avg("traffic_volume").alias("avg")).orderBy(col).toPandas()


if __name__ == "__main__":
    require(SILVER, "python main.py clean")
    Path(FIGURES).mkdir(parents=True, exist_ok=True)
    spark = get_spark_session()
    df = (spark.read.parquet(SILVER)
          .withColumn("hour", F.hour("date_time"))
          .withColumn("weekday", F.weekday("date_time")))  # 0 = lundi

    # Statistiques : moyenne, écart-type, min, quartiles, max
    df.select("traffic_volume", "temp", "rain_1h", "clouds_all").summary().show()

    # Colonnes numériques en Pandas, pour les figures 01 et 05
    pdf = df.select("traffic_volume", "temp", "rain_1h", "snow_1h", "clouds_all").toPandas()

    # Figure 01 : distribution du volume de trafic
    sns.histplot(pdf["traffic_volume"], bins=40)
    save("01_distribution")

    # Figures 02 et 03 : trafic moyen par heure, puis par jour (0 = lundi)
    for i, col in enumerate(["hour", "weekday"], start=2):
        data = avg_by(df, col)
        sns.barplot(data=data, x=col, y="avg")
        save(f"0{i}_by_{col}")

    # Figure 04 : trafic moyen par jour (lignes) et par heure (colonnes)
    heat = df.groupBy("weekday").pivot("hour").avg("traffic_volume").orderBy("weekday")
    sns.heatmap(heat.toPandas().set_index("weekday"), cmap="YlOrRd")
    save("04_heatmap")

    # Figure 05 : corrélation linéaire entre variables numériques (-1 à 1)
    sns.heatmap(pdf.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    save("05_correlation")

    # Figure 06 : trafic moyen selon la météo.
    # Attention : Smoke (2 lignes) et Squall (1 ligne) sont trop rares pour
    # être interprétés.
    weather = avg_by(df, "weather_main")
    sns.barplot(data=weather, x="avg", y="weather_main")
    save("06_weather")

    # Figure 08 : trafic moyen par jour sur toute la période.
    # asfreq("D") ajoute les jours absents : les trous restent visibles.
    daily = (df.groupBy(F.to_date("date_time").alias("date"))
             .agg(F.avg("traffic_volume").alias("avg")).orderBy("date").toPandas())
    daily["date"] = pd.to_datetime(daily["date"])
    plt.figure(figsize=(12, 4))
    daily.set_index("date")["avg"].asfreq("D").plot(linewidth=0.7)
    plt.ylabel("avg")
    save("08_evolution")

    # Figure 09 : dispersion du trafic pour chaque mois (médiane, quartiles)
    monthly = df.select(F.month("date_time").alias("month"), "traffic_volume").toPandas()
    sns.boxplot(data=monthly, x="month", y="traffic_volume")
    save("09_boxplot_by_month")
    print(monthly.groupby("month")["traffic_volume"].median().to_string())

    print(weather.to_string(index=False))
    print("Graphiques enregistrés dans", FIGURES)
    spark.stop()