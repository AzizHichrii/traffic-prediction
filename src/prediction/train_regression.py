"""
Étape 9 - Régression : prédire le volume de trafic de l'heure suivante.

Compare trois modèles (Linear Regression, Random Forest, GBT) à une
référence naïve, choisit le meilleur sur la validation, puis l'évalue une
seule fois sur le test.

Lancement : python -m src.prediction.train_regression
"""
import json
from pathlib import Path
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor, GBTRegressor
from pyspark.sql import functions as F
from src.config.spark_config import get_spark_session

GOLD = "data/gold/traffic"
TARGET = "target_traffic"
# Variables d'entrée : CATS = texte (à encoder), NUMS = numériques.
# Toutes sont connues au moment de la prédiction.
CATS = ["holiday", "weather_main"]
NUMS = ["traffic_volume", "traffic_lag_1", "traffic_lag_2", "traffic_lag_3",
        "traffic_lag_24", "rolling_mean_3", "hour", "day_of_week", "month",
        "is_weekend", "is_rush_hour", "temp", "rain_1h", "snow_1h", "clouds_all"]


def evaluate(pred, col="prediction"):
    """
    Calcule les trois métriques d'erreur.

    - mae  : erreur absolue moyenne, en véhicules
    - rmse : pénalise davantage les grosses erreurs, en véhicules
    - r2   : part de la variation du trafic expliquée (1 = parfait)
    """
    # L'évaluateur attend un nombre décimal. La référence naïve utilise
    # traffic_volume, qui est un entier : d'où la conversion en double.
    pred = pred.withColumn("_p", F.col(col).cast("double"))
    return {m: round(RegressionEvaluator(labelCol=TARGET, predictionCol="_p",
                                         metricName=m).evaluate(pred), 3)
            for m in ("mae", "rmse", "r2")}


def make_pipeline(model):
    """
    Construit le pipeline complet : préparation des variables + modèle.

    Le pipeline apprend ses transformations sur l'entraînement seulement et
    les réapplique à l'identique ensuite : pas de fuite de données.
    """
    # 1. StringIndexer : texte -> numéro. "keep" évite une erreur si une
    #    catégorie absente de l'entraînement apparaît plus tard.
    stages = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in CATS]
    # 2. OneHotEncoder : numéro -> vecteur de 0 et 1, pour ne pas créer un
    #    faux ordre entre les catégories
    stages.append(OneHotEncoder(inputCols=[f"{c}_idx" for c in CATS],
                                outputCols=[f"{c}_vec" for c in CATS]))
    # 3. VectorAssembler : regroupe toutes les variables dans "features"
    #    ("skip" ignore une ligne qui contient une valeur nulle)
    stages.append(VectorAssembler(inputCols=NUMS + [f"{c}_vec" for c in CATS],
                                  outputCol="features", handleInvalid="skip"))
    return Pipeline(stages=stages + [model])


if __name__ == "__main__":
    spark = get_spark_session()
    df = spark.read.parquet(GOLD).withColumn("ts", F.col("date_time").cast("long"))

    # Découpage chronologique 70 / 15 / 15.
    # On ne mélange pas les dates : le modèle apprend sur le passé et il est
    # évalué sur des données plus récentes, comme en situation réelle.
    # t1 et t2 sont les dates de coupure (0.0 = calcul exact).
    t1, t2 = df.approxQuantile("ts", [0.70, 0.85], 0.0)
    train = df.filter(F.col("ts") <= t1).cache()
    val = df.filter((F.col("ts") > t1) & (F.col("ts") <= t2)).cache()
    test = df.filter(F.col("ts") > t2).cache()
    print("Train/Val/Test:", train.count(), val.count(), test.count())

    # seed=42 : donne les mêmes résultats à chaque lancement
    models = {
        "linear": LinearRegression(labelCol=TARGET, regParam=0.1),
        "random_forest": RandomForestRegressor(labelCol=TARGET, numTrees=60, maxDepth=10, seed=42),
        "gbt": GBTRegressor(labelCol=TARGET, maxIter=50, maxDepth=5, seed=42),
    }

    # Baseline : heure suivante = heure actuelle.
    # Un modèle n'est utile que s'il fait mieux que cette règle simple.
    results = {"baseline": evaluate(val, "traffic_volume")}
    print("baseline", results["baseline"])

    # Entraînement sur train, comparaison sur validation
    fitted = {}
    for name, model in models.items():
        fitted[name] = make_pipeline(model).fit(train)
        results[name] = evaluate(fitted[name].transform(val))
        print(name, results[name])

    # Meilleur modèle = plus petit RMSE sur la validation. Le test ne sert pas
    # à choisir : il mesure seulement la performance finale.
    best = min(fitted, key=lambda n: results[n]["rmse"])
    test_scores = evaluate(fitted[best].transform(test))
    baseline_test = evaluate(test, "traffic_volume")
    print("Baseline test:", baseline_test)
    print("Best:", best, "| Test:", test_scores)

    # Sauvegarde du pipeline complet (préparation + modèle) et des métriques
    fitted[best].write().overwrite().save("models/regression/best")
    Path("reports/results").mkdir(parents=True, exist_ok=True)
    Path("reports/results/regression.json").write_text(json.dumps({
        "validation": results, "best": best,
        "test": test_scores, "baseline_test": baseline_test,
    }, indent=2))
    spark.stop()