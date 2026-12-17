
import json
from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier,
    DecisionTreeClassifier,
)
from pyspark.sql import functions as F

from src.config.spark_config import get_spark_session


GOLD = "data/gold/traffic"
TARGET = "target_traffic"
LABEL = "congestion_label"

CATS = ["holiday", "weather_main"]

NUMS = [
    "traffic_volume", "traffic_lag_1", "traffic_lag_2",
    "traffic_lag_3", "traffic_lag_24", "rolling_mean_3",
    "hour", "day_of_week", "month", "is_weekend",
    "is_rush_hour", "temp", "rain_1h", "snow_1h",
    "clouds_all",
]


def evaluate(pred):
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


def make_pipeline(model):
    stages = [
        StringIndexer(
            inputCol=c,
            outputCol=f"{c}_idx",
            handleInvalid="keep",
        )
        for c in CATS
    ]

    stages.append(
        OneHotEncoder(
            inputCols=[f"{c}_idx" for c in CATS],
            outputCols=[f"{c}_vec" for c in CATS],
        )
    )

    stages.append(
        VectorAssembler(
            inputCols=NUMS + [f"{c}_vec" for c in CATS],
            outputCol="features",
            handleInvalid="skip",
        )
    )

    return Pipeline(stages=stages + [model])


def add_congestion_label(df, low_threshold, high_threshold):
    return df.withColumn(
        LABEL,
        F.when(F.col(TARGET) <= low_threshold, 0.0)
        .when(F.col(TARGET) <= high_threshold, 1.0)
        .otherwise(2.0),
    )


if __name__ == "__main__":
    spark = get_spark_session()

    df = spark.read.parquet(GOLD).withColumn(
        "ts", F.col("date_time").cast("long")
    )

    # Chronological split: 70 / 15 / 15
    t1, t2 = df.approxQuantile("ts", [0.70, 0.85], 0.0)

    train_raw = df.filter(F.col("ts") <= t1).cache()
    val_raw = df.filter(
        (F.col("ts") > t1) & (F.col("ts") <= t2)
    ).cache()
    test_raw = df.filter(F.col("ts") > t2).cache()

    print(
        "Train/Val/Test:",
        train_raw.count(),
        val_raw.count(),
        test_raw.count(),
    )

    # Calculate congestion thresholds using training data only
    low_threshold, high_threshold = train_raw.approxQuantile(
        TARGET, [1 / 3, 2 / 3], 0.0
    )

    print("Low threshold:", low_threshold)
    print("High threshold:", high_threshold)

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

    models = {
        "logistic_regression": LogisticRegression(
            labelCol=LABEL,
            featuresCol="features",
            maxIter=50,
            regParam=0.1,
        ),

        "random_forest": RandomForestClassifier(
            labelCol=LABEL,
            featuresCol="features",
            numTrees=60,
            maxDepth=10,
            seed=42,
        ),

        "decision_tree": DecisionTreeClassifier(
            labelCol=LABEL,
            featuresCol="features",
            maxDepth=10,
            seed=42,
        ),
    }

    # Baseline: always predict the majority training class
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

    fitted = {}

    for name, model in models.items():
        fitted[name] = make_pipeline(model).fit(train)

        results[name] = evaluate(
            fitted[name].transform(val)
        )

        print(name, results[name])

    # Select the best model using validation F1
    best = max(
        fitted,
        key=lambda n: results[n]["f1"],
    )

    test_scores = evaluate(fitted[best].transform(test))

    baseline_test = evaluate(
        test.withColumn(
            "prediction",
            F.lit(float(majority_class)),
        )
    )

    print("Baseline test:", baseline_test)
    print("Best:", best, "| Test:", test_scores)

    # Save best model
    fitted[best].write().overwrite().save(
        "models/congestion/best"
    )

    # Save evaluation report
    Path("reports/results").mkdir(
        parents=True,
        exist_ok=True,
    )

    Path("reports/results/congestion.json").write_text(
        json.dumps(
            {
                "thresholds": {
                    "low": low_threshold,
                    "high": high_threshold,
                },
                "classes": {
                    "0": "Low",
                    "1": "Moderate",
                    "2": "Heavy",
                },
                "validation": results,
                "best": best,
                "test": test_scores,
                "baseline_test": baseline_test,
            },
            indent=2,
        )
    )

    spark.stop()
