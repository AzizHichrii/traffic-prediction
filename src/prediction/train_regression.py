"""
Étape 9 - Régression : prédire le volume de trafic de l'heure suivante.

Compare trois modèles (Linear Regression, Random Forest, GBT) à une
référence naïve, choisit le meilleur sur la validation, puis l'évalue une
seule fois sur le test.

Lancement : python -m src.prediction.train_regression
"""
from datetime import datetime

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import functions as F

from src.config.settings import (
    CATS, GOLD, NUMS, REGRESSION_MODEL, REGRESSION_REPORT, SEED, TARGET,
)
from src.config.spark_config import get_spark_session
from src.utils.files import require, write_json
from src.utils.ml import chronological_split, make_pipeline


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


def tune(model, grid, train, val):
    """
    Entraîne le modèle avec chaque réglage et garde le plus petit RMSE.

    On compare sur la validation chronologique. CrossValidator n'est pas
    utilisé : il mélange les dates, et le modèle verrait alors le futur.

    Retourne le pipeline entraîné, ses scores et le détail de chaque essai.
    """
    best_model, best_scores = None, None
    trials = []

    for params in grid:
        fitted_model = make_pipeline(model.copy(params)).fit(train)
        scores = evaluate(fitted_model.transform(val))
        settings = {param.name: value for param, value in params.items()}

        trials.append({**settings, **scores})
        print("  ", settings, scores, flush=True)

        if best_scores is None or scores["rmse"] < best_scores["rmse"]:
            best_model, best_scores = fitted_model, scores

    return best_model, best_scores, trials


if __name__ == "__main__":
    require(GOLD, "python main.py features")
    spark = get_spark_session()
    train, val, test = (part.cache() for part in chronological_split(spark.read.parquet(GOLD)))
    print("Train/Val/Test:", train.count(), val.count(), test.count())

    lr = LinearRegression(labelCol=TARGET)
    rf = RandomForestRegressor(labelCol=TARGET, seed=SEED)
    gbt = GBTRegressor(labelCol=TARGET, seed=SEED)

    # Réglages à tester pour chaque modèle
    # regParam : régularisation (limite la taille des coefficients)
    # maxDepth : profondeur des arbres ; numTrees / maxIter : nombre d'arbres
    candidates = {
        "linear": (lr, ParamGridBuilder()
                   .addGrid(lr.regParam, [0.01, 0.1, 1.0])
                   .build()),
        "random_forest": (rf, ParamGridBuilder()
                          .addGrid(rf.maxDepth, [10, 12, 14])
                          .addGrid(rf.numTrees, [60, 100])
                          .build()),
        "gbt": (gbt, ParamGridBuilder()
                .addGrid(gbt.maxDepth, [5, 7])
                .addGrid(gbt.maxIter, [50, 100])
                .build()),
    }

    # Baseline : heure suivante = heure actuelle.
    # Un modèle n'est utile que s'il fait mieux que cette règle simple.
    results = {"baseline": evaluate(val, "traffic_volume")}
    print("baseline", results["baseline"])

    # Entraînement sur train, comparaison sur validation
    fitted, tuning = {}, {}
    for name, (model, grid) in candidates.items():
        print(name, "tuning:")
        fitted[name], results[name], tuning[name] = tune(model, grid, train, val)
        print(name, "best:", results[name])

    # Meilleur modèle = plus petit RMSE sur la validation. Le test ne sert pas
    # à choisir : il mesure seulement la performance finale.
    best = min(fitted, key=lambda n: results[n]["rmse"])
    test_scores = evaluate(fitted[best].transform(test))
    baseline_test = evaluate(test, "traffic_volume")
    print("Baseline test:", baseline_test)
    print("Best:", best, "| Test:", test_scores)

    # Sauvegarde du pipeline complet (préparation + modèle) et des métriques
    fitted[best].write().overwrite().save(REGRESSION_MODEL)
    first, last = train.agg(F.min("date_time"), F.max("date_time")).first()
    write_json(REGRESSION_REPORT, {
        "validation": results, "tuning": tuning, "best": best,
        "best_params": min(tuning[best], key=lambda t: t["rmse"]),
        "test": test_scores, "baseline_test": baseline_test,
        "features": NUMS + CATS,
        "training_period": [str(first), str(last)],
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })
    spark.stop()
