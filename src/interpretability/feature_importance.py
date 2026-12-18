"""
Importance des variables des deux modèles.

La somme des scores vaut 1 : plus un score est grand, plus la variable a
servi dans les décisions du modèle.

Lancement (après l'entraînement) :
python -m src.interpretability.feature_importance
"""
from pyspark.ml import PipelineModel

from src.config.settings import CONGESTION_MODEL, REGRESSION_MODEL, RESULTS
from src.config.spark_config import get_spark_session
from src.utils.files import require, write_json
from src.utils.ml import feature_importance

REPORTS = {
    CONGESTION_MODEL: f"{RESULTS}/feature_importance.json",
    REGRESSION_MODEL: f"{RESULTS}/feature_importance_regression.json",
}

if __name__ == "__main__":
    for model_path in REPORTS:
        require(model_path, "python main.py train")
    spark = get_spark_session()

    for model_path, report in REPORTS.items():
        ranking = feature_importance(PipelineModel.load(model_path))
        write_json(report, ranking)

        print(f"\nTop 10 des variables : {model_path}")
        for item in ranking[:10]:
            print(f"  {item['feature']}: {item['importance']:.6f}")

    spark.stop()
