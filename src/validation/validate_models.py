"""
Étape 11 - Validation : vérifier que les deux modèles fonctionnent ensemble.

- Scénarios : mesure les deux modèles dans quatre situations du test.
- Cohérence : le volume prédit et la classe prédite disent-ils la même chose ?

Aucun modèle n'est réentraîné ici.

Lancement : python -m src.validation.validate_models
"""
import json
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from src.config.spark_config import get_spark_session

GOLD = "data/gold/traffic"


def to_class(col, low, high):
    """Convertit un volume en classe (0, 1 ou 2) avec les seuils enregistrés."""
    return F.when(F.col(col) <= low, 0).when(F.col(col) <= high, 1).otherwise(2)


def summarize(df):
    """Résume les résultats des deux modèles sur un groupe de lignes."""
    row = df.agg(
        F.count("*").alias("rows"),
        F.avg("target_traffic").alias("real"),
        F.avg("volume_pred").alias("pred"),
        F.avg(F.abs(F.col("target_traffic") - F.col("volume_pred"))).alias("mae"),
        F.avg((F.col("class_real") == F.col("class_pred")).cast("int")).alias("accuracy"),
        F.avg((F.col("class_from_volume") == F.col("class_pred")).cast("int")).alias("agreement"),
    ).first()

    return {
        "rows": row["rows"],
        "real_volume_avg": round(row["real"]),
        "predicted_volume_avg": round(row["pred"]),
        "mae": round(row["mae"], 1),
        "class_accuracy": round(row["accuracy"], 3),
        "models_agreement": round(row["agreement"], 3),
    }


if __name__ == "__main__":
    spark = get_spark_session()

    # Mêmes seuils que pendant l'entraînement
    thresholds = json.loads(Path("reports/results/congestion.json").read_text())["thresholds"]
    low, high = thresholds["low"], thresholds["high"]

    # Même jeu de test que pour l'entraînement : les 15 % les plus récents
    df = spark.read.parquet(GOLD)
    cut = df.select(F.col("date_time").cast("long").alias("ts")).approxQuantile("ts", [0.85], 0.0)[0]
    test = df.filter(F.col("date_time").cast("long") > cut)

    # Chaque modèle prédit séparément, puis on réunit les résultats par heure
    volume = (PipelineModel.load("models/regression/best").transform(test)
              .select("date_time", F.col("prediction").alias("volume_pred")))
    level = (PipelineModel.load("models/congestion/best").transform(test)
             .select("date_time", F.col("prediction").cast("int").alias("class_pred")))

    pred = (test.join(volume, "date_time").join(level, "date_time")
            .withColumn("class_real", to_class("target_traffic", low, high))
            .withColumn("class_from_volume", to_class("volume_pred", low, high))
            .cache())

    # Les quatre scénarios du cahier des charges, sur des observations réelles
    scenarios = {
        "1_low_traffic_night": F.col("hour").between(0, 3),
        "2_rush_hour": F.col("is_rush_hour") == 1,
        "3_bad_weather": F.col("weather_main").isin("Rain", "Snow", "Thunderstorm"),
        "4_unusual_holiday": F.col("holiday") != "None",
    }

    report = {"all_test": summarize(pred)}
    for name, condition in scenarios.items():
        report[name] = summarize(pred.filter(condition))

    for name, scores in report.items():
        print(f"\n{name}")
        print("  ", scores)

    # Désaccords : quelle est la différence entre les deux modèles ?
    disagree = pred.filter("class_from_volume != class_pred")
    gaps = {
        "neighbor_classes": disagree.filter("abs(class_from_volume - class_pred) = 1").count(),
        "low_vs_heavy": disagree.filter("abs(class_from_volume - class_pred) = 2").count(),
    }
    # Distance moyenne entre le volume prédit et le seuil le plus proche
    distance = disagree.agg(F.avg(F.least(
        F.abs(F.col("volume_pred") - low), F.abs(F.col("volume_pred") - high)
    ))).first()[0]
    gaps["avg_distance_to_threshold"] = round(distance, 1) if distance is not None else None

    print("\nDisagreements:", gaps)

    Path("reports/results/validation.json").write_text(json.dumps({
        "scenarios": report, "disagreements": gaps,
    }, indent=2))
    print("\nRapport enregistré : reports/results/validation.json")
    spark.stop()