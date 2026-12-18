"""Données et session Spark partagées par tous les tests."""
import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest

# À définir avant de lire les réglages du projet
os.environ.setdefault("TRAFFIC_SPARK_MEMORY", "1500m")

from src.config.settings import CONGESTION_MODEL, REGRESSION_MODEL, SILVER
from src.config.spark_config import get_spark_session

COLUMNS = ["holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
           "weather_main", "weather_description", "date_time", "traffic_volume"]


@pytest.fixture(scope="session")
def spark():
    """Une seule session Spark pour tous les tests."""
    session = get_spark_session()
    yield session
    session.stop()


@pytest.fixture
def make_traffic(spark):
    """Crée un petit DataFrame de trafic : une liste de changements par heure."""
    def build(hours, changes=None, start=datetime(2018, 3, 5)):
        rows = []
        for i in range(hours):
            row = {"holiday": "None", "temp": 280.0, "rain_1h": 0.0, "snow_1h": 0.0,
                   "clouds_all": 10, "weather_main": "Clear", "weather_description": "sky is clear",
                   "date_time": start + timedelta(hours=i), "traffic_volume": 1000 + 10 * i}
            row.update((changes or {}).get(i, {}))
            rows.append(tuple(row[c] for c in COLUMNS))
        schema = ("holiday string, temp double, rain_1h double, snow_1h double, clouds_all int, "
                  "weather_main string, weather_description string, date_time timestamp, "
                  "traffic_volume int")
        return spark.createDataFrame(rows, schema)
    return build


@pytest.fixture
def trained_project():
    """Passe le test si les données ou les modèles n'ont pas encore été créés."""
    for path in (SILVER, REGRESSION_MODEL, CONGESTION_MODEL):
        if not Path(path).exists():
            pytest.skip(f"{path} manquant : lance d'abord python main.py history")
