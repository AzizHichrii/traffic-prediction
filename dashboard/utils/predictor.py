"""Prédiction à la demande, avec les modèles déjà entraînés."""
from datetime import timedelta

import streamlit as st

from src.config.settings import (
    CATS, CLASSES, CONGESTION_MODEL, NUMS, REGRESSION_MODEL,
)


@st.cache_resource(show_spinner="Démarrage de Spark et chargement des modèles...")
def load_models():
    """Charge Spark et les deux modèles une seule fois, à la première demande."""
    from pyspark.ml import PipelineModel

    from src.config.spark_config import get_spark_session

    spark = get_spark_session()
    return (spark, PipelineModel.load(REGRESSION_MODEL), PipelineModel.load(CONGESTION_MODEL))


def build_features(when, volume, lags, weather, holiday):
    """Calcule les variables du modèle, avec les mêmes règles qu'à l'entraînement."""
    weekend = when.weekday() >= 5
    rush = not weekend and (6 <= when.hour <= 8 or 15 <= when.hour <= 17)
    return {
        "traffic_volume": int(volume),
        "traffic_lag_1": int(lags[0]), "traffic_lag_2": int(lags[1]),
        "traffic_lag_3": int(lags[2]), "traffic_lag_24": int(lags[3]),
        "rolling_mean_3": (volume + lags[0] + lags[1]) / 3,
        "hour": when.hour, "day_of_week": when.weekday(), "month": when.month,
        "is_weekend": int(weekend), "is_rush_hour": int(rush),
        "holiday": holiday, **weather,
    }


def predict(features):
    """Retourne le volume prédit et le niveau de trafic de l'heure suivante."""
    spark, volume_model, level_model = load_models()
    row = spark.createDataFrame([tuple(features[c] for c in NUMS + CATS)], NUMS + CATS)
    volume = volume_model.transform(row).first()["prediction"]
    level = level_model.transform(row).first()["prediction"]
    return round(volume), CLASSES[int(level)]


def next_hour(when):
    return when + timedelta(hours=1)
