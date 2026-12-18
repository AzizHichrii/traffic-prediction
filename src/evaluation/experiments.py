"""
Étape 18.5 - Expérimentations E1 à E4.

E1 : régression sans / avec l'historique du trafic
E2 : comparaison des modèles de régression (résultats de l'entraînement)
E3 : classification sans / avec l'historique du trafic
E4 : comparaison des modèles de classification (résultats de l'entraînement)
E5 et E6 (streaming et temps de traitement) sont dans performance.py.

Les modèles entraînés ici servent seulement à comparer : ils ne sont pas
sauvegardés.

Lancement : python -m src.evaluation.experiments
"""
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.regression import RandomForestRegressor

from src.config.settings import (
    CONGESTION_REPORT, CONTEXT, GOLD, LABEL, NUMS, REGRESSION_REPORT, RESULTS, SEED, TARGET,
)
from src.config.spark_config import get_spark_session
from src.congestion.train_classification import class_metrics, confusion_matrix
from src.congestion.train_classification import evaluate as evaluate_classes
from src.prediction.train_regression import evaluate as evaluate_volume
from src.utils.files import read_json, require, write_json
from src.utils.ml import add_congestion_label, chronological_split, make_pipeline

# CONTEXT = calendrier et météo seulement ; NUMS = CONTEXT + historique du trafic
FEATURE_SETS = {"without_history": CONTEXT, "with_history": NUMS}

if __name__ == "__main__":
    require(REGRESSION_REPORT, "python main.py train")
    require(CONGESTION_REPORT, "python main.py train")
    regression, congestion = read_json(REGRESSION_REPORT), read_json(CONGESTION_REPORT)
    thresholds = congestion["thresholds"]

    spark = get_spark_session()
    train, _, test = chronological_split(spark.read.parquet(GOLD))
    train, test = (add_congestion_label(df, thresholds["low"], thresholds["high"]).cache()
                   for df in (train, test))

    # Même Random Forest dans les deux cas : seules les variables changent
    best = min(regression["tuning"]["random_forest"], key=lambda t: t["rmse"])
    regressor = RandomForestRegressor(labelCol=TARGET, maxDepth=best["maxDepth"],
                                      numTrees=best["numTrees"], seed=SEED)
    best = max(congestion["random_forest_tuning"], key=lambda t: t["f1"])
    classifier = RandomForestClassifier(labelCol=LABEL, maxDepth=best["maxDepth"],
                                        numTrees=best["numTrees"], seed=SEED)

    e1, e3 = {}, {}
    for name, columns in FEATURE_SETS.items():
        e1[name] = evaluate_volume(make_pipeline(regressor, columns).fit(train).transform(test))
        print("E1", name, e1[name], flush=True)

        pred = make_pipeline(classifier, columns).fit(train).transform(test).cache()
        e3[name] = {**evaluate_classes(pred),
                    "heavy_recall": class_metrics(confusion_matrix(pred))["Heavy"]["recall"]}
        print("E3", name, e3[name], flush=True)

    write_json(f"{RESULTS}/experiments.json", {
        "E1_regression_history": e1,
        "E2_regression_models": regression["validation"],
        "E3_classification_history": e3,
        "E4_classification_models": congestion["validation"],
    })
    spark.stop()
