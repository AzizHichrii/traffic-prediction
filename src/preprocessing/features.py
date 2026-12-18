"""
Étape 8 - Feature engineering : couche Silver -> couche Gold.

Crée les variables d'entrée des modèles (calendrier, historique du trafic)
et la cible target_traffic, c'est-à-dire le volume de l'heure suivante.

Lancement : python -m src.preprocessing.features
"""
from pyspark.sql import functions as F, Window

from src.config.settings import GOLD, LAGS, SILVER, TARGET
from src.config.spark_config import get_spark_session
from src.utils.files import require


def shift(df, hours, name):
    """
    Ajoute le volume observé à (date_time + hours).

    hours négatif = passé (lag), hours positif = futur (cible).

    On fait une jointure sur l'heure exacte au lieu d'utiliser F.lag(), car
    il manque des heures dans le dataset : F.lag() prendrait la ligne
    précédente même si elle date de plusieurs heures. Ici, si l'heure
    cherchée n'existe pas, la valeur est NULL.
    """
    # Copie du trafic dont la date est décalée, pour tomber sur la bonne heure
    other = df.select(
        (F.col("date_time") - F.expr(f"INTERVAL {hours} HOURS")).alias("date_time"),
        F.col("traffic_volume").alias(name),
    )
    return df.join(other, "date_time", "left")


def add_features(df):
    """
    Crée les variables d'entrée des modèles.

    Utilisée pour l'entraînement ET pour le streaming : le calcul est donc
    exactement le même dans les deux cas.
    """
    # Variables calendaires, extraites de date_time
    df = (df
          .withColumn("hour", F.hour("date_time"))
          .withColumn("day_of_week", F.weekday("date_time"))  # 0 = lundi
          .withColumn("day", F.dayofmonth("date_time"))
          .withColumn("month", F.month("date_time"))
          .withColumn("year", F.year("date_time"))
          .withColumn("is_weekend", (F.col("day_of_week") >= 5).cast("int"))
          # Heures de pointe observées dans l'EDA, hors week-end (bornes incluses)
          .withColumn("is_rush_hour", (
              (F.col("is_weekend") == 0)
              & (F.col("hour").between(6, 8) | F.col("hour").between(15, 17))
          ).cast("int")))

    # Trafic 1 h, 2 h, 3 h et 24 h avant (24 h = même heure la veille)
    for h in (1, 2, 3, 24):
        df = shift(df, -h, f"traffic_lag_{h}")

    # Moyenne des 3 dernières heures, heure actuelle incluse.
    # rangeBetween compte en secondes : de -2 h jusqu'à maintenant. Le volume
    # actuel est connu au moment de la prédiction, ce n'est pas une fuite.
    last3 = Window.orderBy(F.col("date_time").cast("long")).rangeBetween(-2 * 3600, 0)
    return df.withColumn("rolling_mean_3", F.avg("traffic_volume").over(last3))


def build_features(df):
    """Ajoute les variables et la cible, et retourne le DataFrame Gold."""
    df = add_features(df)

    # Cible à prédire : le volume de trafic une heure plus tard
    df = shift(df, 1, TARGET)

    # On retire les lignes dont un lag ou la cible manque (trous du dataset) :
    # 40 575 lignes -> 34 319 lignes
    return df.dropna(subset=LAGS + [TARGET]).orderBy("date_time")


if __name__ == "__main__":
    require(SILVER, "python main.py clean")
    spark = get_spark_session()
    silver = spark.read.parquet(SILVER)
    gold = build_features(silver)
    gold.write.mode("overwrite").parquet(GOLD)

    result = spark.read.parquet(GOLD)
    print("Silver :", silver.count(), "| Gold :", result.count())
    # Contrôle visuel : target_traffic doit être égal au traffic_volume de
    # la ligne suivante quand les heures se suivent
    result.orderBy("date_time").select(
        "date_time", "traffic_lag_1", "traffic_volume", "target_traffic"
    ).show(5)
    spark.stop()