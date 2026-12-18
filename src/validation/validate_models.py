"""
Étape 11 - Validation : vérifier que les deux modèles fonctionnent ensemble.

- Scénarios : mesure les deux modèles dans quatre situations du test.
- Cohérence : le volume prédit et la classe prédite disent-ils la même chose ?

Aucun modèle n'est réentraîné ici.

Lancement : python -m src.validation.validate_models
"""
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from src.config.settings import (
    CONGESTION_MODEL, CONGESTION_REPORT, DATE_FORMAT, GOLD, REGRESSION_MODEL,
    RESULTS, TARGET, TEST_PREDICTIONS,
)
from src.config.spark_config import get_spark_session
from src.utils.files import read_json, require, write_json
from src.utils.ml import chronological_split, to_class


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
    require(REGRESSION_MODEL, "python main.py train")
    require(CONGESTION_MODEL, "python main.py train")
    spark = get_spark_session()

    # Mêmes seuils et même jeu de test que pendant l'entraînement
    thresholds = read_json(CONGESTION_REPORT)["thresholds"]
    low, high = thresholds["low"], thresholds["high"]
    _, _, test = chronological_split(spark.read.parquet(GOLD))

    # Chaque modèle prédit séparément, puis on réunit les résultats par heure
    volume = (PipelineModel.load(REGRESSION_MODEL).transform(test)
              .select("date_time", F.col("prediction").alias("volume_pred")))
    level = (PipelineModel.load(CONGESTION_MODEL).transform(test)
             .select("date_time", F.col("prediction").cast("int").alias("class_pred")))

    pred = (test.join(volume, "date_time").join(level, "date_time")
            .withColumn("class_real", to_class(TARGET, low, high))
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

    # Prédictions du test, réutilisées par les graphiques et le dashboard
    (pred.select(F.date_format("date_time", DATE_FORMAT).alias("date_time"), "hour",
                 "day_of_week", "is_rush_hour", "weather_main",
                 F.col(TARGET).alias("real"), F.round("volume_pred").cast("int").alias("predicted"),
                 F.col("class_real").cast("int").alias("class_real"), "class_pred")
     .orderBy("date_time").toPandas().to_csv(TEST_PREDICTIONS, index=False))

    write_json(f"{RESULTS}/validation.json", {"scenarios": report, "disagreements": gaps})
    print("\nRapport enregistré : reports/results/validation.json")
    spark.stop()
