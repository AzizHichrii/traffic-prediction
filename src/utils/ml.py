"""Fonctions communes aux deux modèles (régression et classification)."""
from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.sql import functions as F

from src.config.settings import CATS, LABEL, NUMS, TARGET


def chronological_split(df):
    """
    Découpe les données en entraînement / validation / test (70 / 15 / 15).

    On ne mélange pas les dates : le modèle apprend sur le passé et il est
    évalué sur des données plus récentes, comme en situation réelle.
    """
    df = df.withColumn("ts", F.col("date_time").cast("long"))
    # t1 et t2 sont les dates de coupure (0.0 = calcul exact)
    t1, t2 = df.approxQuantile("ts", [0.70, 0.85], 0.0)
    return (df.filter(F.col("ts") <= t1),
            df.filter((F.col("ts") > t1) & (F.col("ts") <= t2)),
            df.filter(F.col("ts") > t2))


def make_pipeline(model, nums=NUMS):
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
    stages.append(VectorAssembler(inputCols=list(nums) + [f"{c}_vec" for c in CATS],
                                  outputCol="features", handleInvalid="skip"))
    return Pipeline(stages=stages + [model])


def to_class(col, low, high):
    """Convertit un volume en classe : 0 (Low), 1 (Moderate) ou 2 (Heavy)."""
    return (F.when(F.col(col) <= low, 0.0)
            .when(F.col(col) <= high, 1.0)
            .otherwise(2.0))


def add_congestion_label(df, low, high):
    """Crée la classe à prédire à partir du volume de l'heure suivante."""
    return df.withColumn(LABEL, to_class(TARGET, low, high))


def feature_importance(pipeline):
    """
    Associe chaque score d'importance au nom de sa variable.

    Le modèle ne connaît que des positions dans un vecteur : on retrouve les
    noms à partir des étapes de préparation. Fonctionne avec les modèles à
    base d'arbres (Random Forest, GBT, Decision Tree).
    """
    stages = {type(stage).__name__: stage for stage in pipeline.stages}
    labels = {s.getOutputCol(): s.labels for s in pipeline.stages
              if type(s).__name__ == "StringIndexerModel"}
    encoder = stages["OneHotEncoderModel"]
    encoded = dict(zip(encoder.getOutputCols(), encoder.getInputCols()))

    names = []
    for col in stages["VectorAssembler"].getInputCols():
        if col in encoded:  # variable encodée : une position par catégorie
            source = encoded[col]
            names += [f"{source.removesuffix('_idx')}={label}" for label in labels[source]]
        else:               # variable numérique : une seule position
            names.append(col)

    scores = pipeline.stages[-1].featureImportances.toArray()
    if len(names) != len(scores):  # sécurité : autant de noms que de scores
        raise ValueError(f"{len(names)} noms pour {len(scores)} scores")

    ranking = [{"feature": n, "importance": round(float(s), 6)} for n, s in zip(names, scores)]
    return sorted(ranking, key=lambda item: item["importance"], reverse=True)
