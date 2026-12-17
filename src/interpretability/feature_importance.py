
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
        # Load the trained Random Forest pipeline
        pipeline = PipelineModel.load(MODEL_PATH)

        # Extract Random Forest model
        rf_model = pipeline.stages[-1]
        importances = rf_model.featureImportances.toArray()

        # Retrieve fitted StringIndexer models
        indexers = {
            stage.getOutputCol(): stage
            for stage in pipeline.stages
            if isinstance(stage, StringIndexerModel)
        }

        # Retrieve fitted OneHotEncoder models
        encoders = [
            stage for stage in pipeline.stages
            if isinstance(stage, OneHotEncoderModel)
        ]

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

        # Retrieve VectorAssembler
        assembler = next(
            stage for stage in pipeline.stages
            if stage.__class__.__name__ == "VectorAssembler"
        )

        # Reconstruct feature names in the exact model order
        feature_names = []

        for col in assembler.getInputCols():

            if col in encoder_inputs:
                input_col, vector_size = encoder_inputs[col]

                # input_col is already the indexer's output column
                indexer = indexers[input_col]

                labels = indexer.labels[:vector_size]

                original_col = input_col.removesuffix("_idx")

                feature_names.extend(
                    [
                        f"{original_col}={label}"
                        for label in labels
                    ]
                )

            else:
                feature_names.append(col)

        # Validate feature dimensions
        if len(feature_names) != len(importances):
            raise ValueError(
                f"Feature mismatch: {len(feature_names)} names "
                f"but {len(importances)} importance scores."
            )

        # Build and sort importance results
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

        # Save JSON report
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

    finally:
        spark.stop()
