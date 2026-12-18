"""
Importance des variables du modèle de congestion.

Recharge le pipeline sauvegardé et associe chaque score d'importance au nom
de sa variable. La somme des scores vaut 1 : plus un score est grand, plus
la variable a servi dans les décisions du modèle.

Fonctionne avec un modèle à base d'arbres (Random Forest, Decision Tree) :
LogisticRegression n'a pas d'attribut featureImportances.

Lancement (après l'entraînement) :
python -m src.interpretability.feature_importance
"""
import json
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.ml.feature import StringIndexerModel, OneHotEncoderModel

from src.config.spark_config import get_spark_session


MODEL_PATH = "models/congestion/best"
OUTPUT_PATH = "reports/results/feature_importance.json"


if __name__ == "__main__":
    spark = get_spark_session()

    try:
        # Charge le pipeline entraîné (Random Forest)
        pipeline = PipelineModel.load(MODEL_PATH)

        # Le modèle est la dernière étape du pipeline
        rf_model = pipeline.stages[-1]
        importances = rf_model.featureImportances.toArray()

        # Le modèle ne connaît que des positions dans un vecteur, pas des noms.
        # On retrouve donc les noms à partir des étapes de préparation.
        # StringIndexer : contient la liste des catégories de chaque colonne
        indexers = {
            stage.getOutputCol(): stage
            for stage in pipeline.stages
            if isinstance(stage, StringIndexerModel)
        }

        # OneHotEncoder : contient le nombre de catégories de chaque colonne
        encoders = [
            stage for stage in pipeline.stages
            if isinstance(stage, OneHotEncoderModel)
        ]

        # Pour chaque vecteur : colonne d'origine et taille. La taille est
        # "size - 1" car OneHotEncoder retire la dernière catégorie (ici,
        # celle réservée aux valeurs inconnues par handleInvalid="keep").
        encoder_inputs = {}

        for encoder in encoders:
            for input_col, output_col, size in zip(
                encoder.getInputCols(),
                encoder.getOutputCols(),
                encoder.categorySizes,
            ):
                encoder_inputs[output_col] = (
                    input_col,
                    size - 1,
                )

        # VectorAssembler : donne l'ordre exact des variables
        assembler = next(
            stage for stage in pipeline.stages
            if stage.__class__.__name__ == "VectorAssembler"
        )

        # Reconstruit les noms dans le même ordre que le modèle
        feature_names = []

        for col in assembler.getInputCols():

            # Variable encodée : une position par catégorie (ex. holiday=None)
            if col in encoder_inputs:
                input_col, vector_size = encoder_inputs[col]

                # input_col est déjà la colonne de sortie du StringIndexer
                indexer = indexers[input_col]

                labels = indexer.labels[:vector_size]

                original_col = input_col.removesuffix("_idx")

                feature_names.extend(
                    [
                        f"{original_col}={label}"
                        for label in labels
                    ]
                )

            # Variable numérique : une seule position
            else:
                feature_names.append(col)

        # Sécurité : il faut autant de noms que de scores
        if len(feature_names) != len(importances):
            raise ValueError(
                f"Feature mismatch: {len(feature_names)} names "
                f"but {len(importances)} importance scores."
            )

        # Associe nom et score, puis trie du plus important au moins important
        results = [
            {
                "feature": name,
                "importance": round(float(score), 6),
            }
            for name, score in zip(feature_names, importances)
        ]

        results.sort(
            key=lambda x: x["importance"],
            reverse=True,
        )

        # Sauvegarde du résultat en JSON
        Path("reports/results").mkdir(
            parents=True,
            exist_ok=True,
        )

        Path(OUTPUT_PATH).write_text(
            json.dumps(results, indent=2),
            encoding="utf-8",
        )

        print("\nTop 10 Important Features:")

        for item in results[:10]:
            print(
                f"{item['feature']}: {item['importance']:.6f}"
            )

        print(
            "\nFeature importance report saved:",
            OUTPUT_PATH,
        )

    # Ferme Spark même si une erreur se produit
    finally:
        spark.stop()
