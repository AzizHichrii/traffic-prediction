"""
Étape 10 - Classification : prédire le niveau de trafic de l'heure suivante.

Trois classes : 0 = Low, 1 = Moderate, 2 = Heavy. Elles décrivent un niveau
de volume, pas une mesure directe de la vitesse ou de la densité.

GBTClassifier n'est pas utilisé : dans Spark ML, il ne gère que deux
classes. Il est remplacé par DecisionTreeClassifier.

Lancement : python -m src.congestion.train_classification
"""
from datetime import datetime
from pathlib import Path

import matplotlib
# "Agg" : enregistre les images sans ouvrir de fenêtre
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.tuning import ParamGridBuilder
from pyspark.sql import functions as F

from src.config.settings import (
    CATS, CLASSES, CONGESTION_MODEL, CONGESTION_REPORT, FIGURES, GOLD, LABEL,
    NUMS, SEED, TARGET,
)
from src.config.spark_config import get_spark_session
from src.utils.files import require, write_json
from src.utils.ml import add_congestion_label, chronological_split, make_pipeline

FIGURE = f"{FIGURES}/07_confusion_matrix.png"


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


def confusion_matrix(pred):
    """
    Compte les prédictions pour chaque couple (classe réelle, classe prédite).

    Lignes = classes réelles, colonnes = classes prédites. La diagonale
    contient les prédictions correctes.
    """
    matrix = [[0, 0, 0] for _ in CLASSES]

    for row in pred.groupBy(LABEL, "prediction").count().collect():
        matrix[int(row[LABEL])][int(row["prediction"])] = row["count"]

    return matrix


def class_metrics(matrix):
    """
    Calcule precision, recall et F1 pour chaque classe.

    - recall    : part des vrais cas de la classe que le modèle a trouvés
    - precision : part des prédictions de la classe qui sont correctes
    """
    metrics = {}

    for i, name in enumerate(CLASSES):
        correct = matrix[i][i]
        actual = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)

        # "if ... else 0.0" évite une division par zéro
        recall = correct / actual if actual else 0.0
        precision = correct / predicted if predicted else 0.0
        total = precision + recall
        f1 = 2 * precision * recall / total if total else 0.0

        metrics[name] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
        }

    return metrics


def save_confusion_figure(matrix):
    """Enregistre la matrice de confusion sous forme d'image."""
    Path(FIGURE).parent.mkdir(parents=True, exist_ok=True)

    sns.heatmap(
        matrix, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASSES, yticklabels=CLASSES,
    )
    plt.xlabel("Classe prédite")
    plt.ylabel("Classe réelle")
    plt.title("Matrice de confusion (test)")
    plt.tight_layout()
    plt.savefig(FIGURE, dpi=120)
    plt.close()


def tune_random_forest(train, val):
    """
    Teste plusieurs réglages du Random Forest et garde le meilleur F1.

    On compare sur la validation chronologique. CrossValidator n'est pas
    utilisé : il mélange les dates, et le modèle verrait alors le futur.

    Retourne le pipeline entraîné, ses scores et le détail de chaque essai.
    """
    rf = RandomForestClassifier(labelCol=LABEL, featuresCol="features", seed=SEED)

    # maxDepth : profondeur des arbres (trop grande = apprend par cœur)
    # numTrees : nombre d'arbres qui votent (plus stable, mais plus lent)
    grid = (
        ParamGridBuilder()
        .addGrid(rf.maxDepth, [8, 10, 12, 14])
        .addGrid(rf.numTrees, [60, 100])
        .build()
    )

    best_model, best_scores = None, None
    trials = []

    for params in grid:
        model = make_pipeline(rf.copy(params)).fit(train)
        scores = evaluate(model.transform(val))
        settings = {param.name: value for param, value in params.items()}

        trials.append({**settings, **scores})
        print("  RF", settings, "| F1:", scores["f1"])

        # ">" strict : à score égal, on garde le premier réglage essayé,
        # qui est le plus simple
        if best_scores is None or scores["f1"] > best_scores["f1"]:
            best_model, best_scores = model, scores

    return best_model, best_scores, trials


if __name__ == "__main__":
    require(GOLD, "python main.py features")
    spark = get_spark_session()
    train_raw, val_raw, test_raw = (
        part.cache() for part in chronological_split(spark.read.parquet(GOLD))
    )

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

    # seed fixe : donne les mêmes résultats à chaque lancement
    models = {
        "logistic_regression": LogisticRegression(
            labelCol=LABEL,
            featuresCol="features",
            maxIter=50,
            regParam=0.1,
        ),

        "decision_tree": DecisionTreeClassifier(
            labelCol=LABEL,
            featuresCol="features",
            maxDepth=10,
            seed=SEED,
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

    # Random Forest : on teste plusieurs réglages et on garde le meilleur
    print("Random Forest tuning:")
    fitted["random_forest"], results["random_forest"], trials = (
        tune_random_forest(train, val)
    )
    print("random_forest", results["random_forest"])

    # Meilleur modèle = plus grand F1 sur la validation. Le test ne sert pas
    # à choisir : il mesure seulement la performance finale.
    best = max(
        fitted,
        key=lambda n: results[n]["f1"],
    )

    test_pred = fitted[best].transform(test).cache()
    test_scores = evaluate(test_pred)

    # Détail par classe : une bonne moyenne peut cacher une classe faible.
    # Le recall de Heavy est le plus important (détecter le trafic élevé).
    matrix = confusion_matrix(test_pred)
    per_class = class_metrics(matrix)
    save_confusion_figure(matrix)

    baseline_test = evaluate(
        test.withColumn(
            "prediction",
            F.lit(float(majority_class)),
        )
    )

    print("Baseline test:", baseline_test)
    print("Best:", best, "| Test:", test_scores)

    print("\nConfusion matrix (rows = actual, columns = predicted):")
    print(f"{'':10}" + "".join(f"{name:>10}" for name in CLASSES))
    for name, row in zip(CLASSES, matrix):
        print(f"{name:10}" + "".join(f"{n:>10}" for n in row))

    print("\nMetrics per class:")
    for name, scores in per_class.items():
        print(f"{name:10}", scores)

    # Sauvegarde du pipeline complet (préparation + modèle)
    fitted[best].write().overwrite().save(CONGESTION_MODEL)

    # Sauvegarde des seuils, des métriques et des informations d'entraînement
    first, last = train.agg(F.min("date_time"), F.max("date_time")).first()
    write_json(CONGESTION_REPORT, {
        "thresholds": {"low": low_threshold, "high": high_threshold},
        "classes": {str(i): name for i, name in enumerate(CLASSES)},
        "validation": results,
        "random_forest_tuning": trials,
        "best": best,
        "test": test_scores,
        "test_per_class": per_class,
        "test_confusion_matrix": matrix,
        "baseline_test": baseline_test,
        "features": NUMS + CATS,
        "training_period": [str(first), str(last)],
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    })

    spark.stop()
