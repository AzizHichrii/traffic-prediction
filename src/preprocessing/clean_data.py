"""
Étape 6 - Nettoyage : couche Bronze -> couche Silver.

Résultat : une seule ligne par heure, sans valeur manquante et sans
valeur physiquement impossible (48 204 lignes -> 40 575 lignes).

Lancement : python -m src.preprocessing.clean_data
"""
from pyspark.sql import functions as F, Window

from src.config.settings import BRONZE, SILVER
from src.config.spark_config import get_spark_session
from src.utils.files import require


def clean(df):
    """Nettoie les données Bronze et retourne le DataFrame Silver."""
    # Supprime les lignes identiques. On ignore source et ingested_at, qui
    # viennent de l'ingestion et non du dataset d'origine.
    df = df.dropDuplicates([c for c in df.columns if c not in ("source", "ingested_at")])
    # Sans date ou sans volume de trafic, la ligne est inutilisable
    df = df.dropna(subset=["date_time", "traffic_volume"])

    # Jour férié : noté seulement à minuit, on l'étend à toute la journée.
    # La fenêtre "day" regroupe toutes les lignes d'une même date.
    day = (Window.partitionBy(F.to_date("date_time")).orderBy("date_time")
           .rowsBetween(Window.unboundedPreceding, Window.unboundedFollowing))
    # Le texte "None" devient NULL, pour que first(..., True) l'ignore et
    # trouve le vrai nom du jour férié. Sans jour férié, on remet "None".
    holiday = F.when(F.col("holiday") != "None", F.col("holiday"))
    df = df.withColumn("holiday", F.coalesce(F.first(holiday, True).over(day), F.lit("None")))

    # Une seule ligne par heure : le dataset répète une heure quand plusieurs
    # météos sont notées (le volume de trafic reste le même). On garde la
    # première météo par ordre alphabétique : le choix est arbitraire, mais
    # il donne toujours le même résultat.
    hour = Window.partitionBy("date_time").orderBy("weather_main", "weather_description")
    df = df.withColumn("rn", F.row_number().over(hour)).filter("rn = 1").drop("rn")

    # Valeurs impossibles : remplacées par la dernière valeur valide.
    # - temp <= 200 K (-73 °C) : le dataset contient des températures à 0 K
    # - rain_1h >= 500 mm : le dataset contient une pluie de 9831 mm en 1 h
    # La fenêtre "past" va du début jusqu'à la ligne actuelle : on n'utilise
    # jamais une valeur du futur.
    past = Window.orderBy("date_time").rowsBetween(Window.unboundedPreceding, 0)
    for col, valid in [("temp", F.col("temp") > 200), ("rain_1h", F.col("rain_1h") < 500)]:
        # when() sans otherwise() donne NULL si la valeur est invalide, puis
        # last(..., True) prend la dernière valeur non nulle
        df = df.withColumn(col, F.last(F.when(valid, F.col(col)), True).over(past))

    return df


if __name__ == "__main__":
    require(BRONZE, "python main.py ingest")
    spark = get_spark_session()
    bronze = spark.read.parquet(BRONZE)
    silver = clean(bronze)

    silver.write.mode("overwrite").parquet(SILVER)

    # Contrôles : nombre de lignes, valeurs min/max et nombre de NULL par colonne
    result = spark.read.parquet(SILVER)
    print("Bronze :", bronze.count(), "| Silver :", result.count())
    result.select("temp", "rain_1h", "snow_1h", "traffic_volume").summary("min", "max").show()
    result.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in result.columns]).show(vertical=True)
    spark.stop()