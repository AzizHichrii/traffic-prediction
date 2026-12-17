
from pyspark.sql import SparkSession


def get_spark_session():
    """
    Create or retrieve the SparkSession.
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

    spark.sparkContext.setLogLevel("WARN")

    return spark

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

