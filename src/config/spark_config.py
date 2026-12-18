"""
Configuration centrale de Spark.

Tous les modules du projet appellent get_spark_session() : les réglages
de Spark sont donc définis à un seul endroit (src/config/settings.py).

Test rapide de l'installation : python -m src.config.spark_config
"""
from pyspark.sql import SparkSession

from src.config import settings


def get_spark_session():
    """Crée la SparkSession, ou récupère celle qui existe déjà."""
    spark = (
        SparkSession.builder
        .appName(settings.SPARK_APP_NAME)
        .master(settings.SPARK_MASTER)
        .config("spark.sql.shuffle.partitions", settings.SPARK_SHUFFLE_PARTITIONS)
        .config("spark.driver.memory", settings.SPARK_DRIVER_MEMORY)
        # Accélère la conversion Spark -> Pandas (toPandas)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        # Masque les barres de progression, qui se mélangent aux messages
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )

    # Affiche seulement les erreurs, pas les avertissements internes de Spark
    spark.sparkContext.setLogLevel("ERROR")

    return spark


# Ce bloc s'exécute seulement si on lance ce fichier directement.
# Il vérifie que Spark démarre, crée un DataFrame et écrit du Parquet.
if __name__ == "__main__":
    spark = get_spark_session()

    data = [
        (1, "Tunis", 120),
        (2, "Sfax", 85),
        (3, "Sousse", 95)
    ]

    df = spark.createDataFrame(
        data,
        ["id", "city", "traffic"]
    )

    df.show()

    df.write.mode("overwrite").parquet("data/test_parquet")

    print("Spark version:", spark.version)
    print("Spark works successfully!")

    spark.stop()
