"""
Étape 10 - Classification : prédire le niveau de trafic de l'heure suivante.

Trois classes : 0 = Low, 1 = Moderate, 2 = Heavy. Elles décrivent un niveau
de volume, pas une mesure directe de la vitesse ou de la densité.

GBTClassifier n'est pas utilisé : dans Spark ML, il ne gère que deux
classes. Il est remplacé par DecisionTreeClassifier.

Lancement : python -m src.congestion.train_classification
"""
import json
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier,
    DecisionTreeClassifier,
)
from pyspark.sql import functions as F

from src.config.spark_config import get_spark_session


GOLD = "data/gold/traffic"
TARGET = "target_traffic"
LABEL = "congestion_label"

# Variables d'entrée : les mêmes que pour la régression.
# traffic_volume est le volume ACTUEL, alors que la classe est calculée à
# partir du volume de l'heure SUIVANTE : ce n'est donc pas une fuite.
CATS = ["holiday", "weather_main"]

NUMS = [
    "traffic_volume", "traffic_lag_1", "traffic_lag_2",
    "traffic_lag_3", "traffic_lag_24", "rolling_mean_3",
    "hour", "day_of_week", "month", "is_weekend",
    "is_rush_hour", "temp", "rain_1h", "snow_1h",
    "clouds_all",
]


def evaluate(pred):
    """
    Calcule les métriques de classification.

    f1, weightedPrecision et weightedRecall sont des moyennes sur les trois
    classes, pondérées par le nombre de lignes de chaque classe.
    """
    return {
        m: round(
            MulticlassClassificationEvaluator(
                labelCol=LABEL,
                predictionCol="prediction",
                metricName=m,
            ).evaluate(pred),
            3,
        )
        for m in ("accuracy", "f1", "weightedPrecision", "weightedRecall")
    }


def make_pipeline(model):
    """Construit le pipeline complet : préparation des variables + modèle."""
    # 1. StringIndexer : texte -> numéro. "keep" évite une erreur si une
    #    catégorie absente de l'entraînement apparaît plus tard.
    stages = [
        StringIndexer(
            inputCol=c,
            outputCol=f"{c}_idx",
            handleInvalid="keep",
        )
        for c in CATS
    ]

    # 2. OneHotEncoder : numéro -> vecteur de 0 et 1, pour ne pas créer un
    #    faux ordre entre les catégories
    stages.append(
        OneHotEncoder(
            inputCols=[f"{c}_idx" for c in CATS],
            outputCols=[f"{c}_vec" for c in CATS],
        )
    )

    # 3. VectorAssembler : regroupe toutes les variables dans "features"
    #    ("skip" ignore une ligne qui contient une valeur nulle)
    stages.append(
        VectorAssembler(
            inputCols=NUMS + [f"{c}_vec" for c in CATS],
            outputCol="features",
            handleInvalid="skip",
        )
    )

    return Pipeline(stages=stages + [model])


def add_congestion_label(df, low_threshold, high_threshold):
    """
    Crée la classe à prédire à partir du volume de l'heure suivante.

    volume <= seuil bas  -> 0 (Low)
    volume <= seuil haut -> 1 (Moderate)
    sinon                -> 2 (Heavy)
    """
    return df.withColumn(
        LABEL,
        F.when(F.col(TARGET) <= low_threshold, 0.0)
        .when(F.col(TARGET) <= high_threshold, 1.0)
        .otherwise(2.0),
    )


if __name__ == "__main__":
    spark = get_spark_session()

    df = spark.read.parquet(GOLD).withColumn(
        "ts", F.col("date_time").cast("long")
    )

    # Découpage chronologique 70 / 15 / 15.
    # On ne mélange pas les dates : le modèle apprend sur le passé et il est
    # évalué sur des données plus récentes, comme en situation réelle.
    # t1 et t2 sont les dates de coupure (0.0 = calcul exact).
    t1, t2 = df.approxQuantile("ts", [0.70, 0.85], 0.0)

    train_raw = df.filter(F.col("ts") <= t1).cache()
    val_raw = df.filter(
        (F.col("ts") > t1) & (F.col("ts") <= t2)
    ).cache()
    test_raw = df.filter(F.col("ts") > t2).cache()

    print(
        "Train/Val/Test:",
        train_raw.count(),
        val_raw.count(),
        test_raw.count(),
    )

    # Seuils calculés sur l'entraînement seulement, pour ne pas utiliser
    # d'information de la validation ou du test. Couper à 1/3 et 2/3 donne
    # trois classes de taille presque égale.
    low_threshold, high_threshold = train_raw.approxQuantile(
        TARGET, [1 / 3, 2 / 3], 0.0
    )

    print("Low threshold:", low_threshold)
    print("High threshold:", high_threshold)

    # Les mêmes seuils sont appliqués aux trois jeux de données
    train = add_congestion_label(
        train_raw, low_threshold, high_threshold
    ).cache()

    val = add_congestion_label(
        val_raw, low_threshold, high_threshold
    ).cache()

    test = add_congestion_label(
        test_raw, low_threshold, high_threshold
    ).cache()

    print("Training class distribution:")
    train.groupBy(LABEL).count().orderBy(LABEL).show()

    # seed=42 : donne les mêmes résultats à chaque lancement
    models = {
        "logistic_regression": LogisticRegression(
            labelCol=LABEL,
            featuresCol="features",
            maxIter=50,
            regParam=0.1,
        ),

        "random_forest": RandomForestClassifier(
            labelCol=LABEL,
            featuresCol="features",
            numTrees=60,
            maxDepth=10,
            seed=42,
        ),

        "decision_tree": DecisionTreeClassifier(
            labelCol=LABEL,
            featuresCol="features",
            maxDepth=10,
            seed=42,
        ),
    }

    # Baseline : toujours prédire la classe la plus fréquente de l'entraînement.
    # Un modèle n'est utile que s'il fait mieux que cette règle simple.
    majority_class = (
        train.groupBy(LABEL)
        .count()
        .orderBy(F.desc("count"))
        .first()[LABEL]
    )

    results = {
        "baseline": evaluate(
            val.withColumn(
                "prediction",
                F.lit(float(majority_class)),
            )
        )
    }

    print("baseline:", results["baseline"])

    # Entraînement sur train, comparaison sur validation
    fitted = {}

    for name, model in models.items():
        fitted[name] = make_pipeline(model).fit(train)

        results[name] = evaluate(
            fitted[name].transform(val)
        )

        print(name, results[name])

    # Meilleur modèle = plus grand F1 sur la validation. Le test ne sert pas
    # à choisir : il mesure seulement la performance finale.
    best = max(
        fitted,
        key=lambda n: results[n]["f1"],
    )

    test_scores = evaluate(fitted[best].transform(test))

    baseline_test = evaluate(
        test.withColumn(
            "prediction",
            F.lit(float(majority_class)),
        )
    )

    print("Baseline test:", baseline_test)
    print("Best:", best, "| Test:", test_scores)

    # Sauvegarde du pipeline complet (préparation + modèle)
    fitted[best].write().overwrite().save(
        "models/congestion/best"
    )

    # Sauvegarde des seuils et des métriques
    Path("reports/results").mkdir(
        parents=True,
        exist_ok=True,
    )

    Path("reports/results/congestion.json").write_text(
        json.dumps(
            {
                "thresholds": {
                    "low": low_threshold,
                    "high": high_threshold,
                },
                "classes": {
                    "0": "Low",
                    "1": "Moderate",
                    "2": "Heavy",
                },
                "validation": results,
                "best": best,
                "test": test_scores,
                "baseline_test": baseline_test,
            },
            indent=2,
        )
    )

    spark.stop()
