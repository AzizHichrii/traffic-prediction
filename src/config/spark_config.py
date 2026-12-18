"""
Configuration centrale de Spark.

Tous les modules du projet appellent get_spark_session() : les réglages
de Spark sont donc définis à un seul endroit.

Test rapide de l'installation : python -m src.config.spark_config
"""
from pyspark.sql import SparkSession


def get_spark_session():
    """
    Crée la SparkSession, ou récupère celle qui existe déjà.

    Réglages utilisés :
    - local[*] : Spark tourne sur ce PC, avec tous les cœurs disponibles.
    - shuffle.partitions = 4 : la valeur par défaut (200) est faite pour un
      cluster ; avec environ 48 000 lignes, 4 partitions suffisent.
    - driver.memory = 4g : mémoire maximale du processus principal.
    - arrow.enabled : accélère la conversion Spark -> Pandas (toPandas).
    """

    spark = (
        SparkSession.builder
        .appName("TrafficPrediction")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )

    # Affiche seulement les avertissements et les erreurs, pas les messages INFO
    spark.sparkContext.setLogLevel("WARN")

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

