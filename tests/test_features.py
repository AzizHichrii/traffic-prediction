"""17.3 - Tests du feature engineering."""
from datetime import datetime

from src.preprocessing.features import add_features, build_features
from src.utils.ml import add_congestion_label, chronological_split


def test_calendar_features(make_traffic):
    # 10/03/2018 = samedi, 12/03/2018 = lundi
    saturday = add_features(make_traffic(9, start=datetime(2018, 3, 10)))
    monday = add_features(make_traffic(10, start=datetime(2018, 3, 12)))

    row = saturday.filter("hour = 8").first()
    assert (row["day_of_week"], row["is_weekend"], row["is_rush_hour"]) == (5, 1, 0)
    row = monday.filter("hour = 8").first()
    assert (row["day_of_week"], row["month"], row["is_rush_hour"]) == (0, 3, 1)
    assert monday.filter("hour = 9").first()["is_rush_hour"] == 0


def test_history_and_target(make_traffic):
    rows = build_features(make_traffic(30)).orderBy("date_time").collect()
    # Il faut 24 h d'historique avant, et 1 h après pour la cible
    assert len(rows) == 5
    first = rows[0]  # heure 24 : volume = 1000 + 10 x 24
    assert first["traffic_volume"] == 1240
    assert [first[f"traffic_lag_{h}"] for h in (1, 2, 3, 24)] == [1230, 1220, 1210, 1000]
    assert first["target_traffic"] == 1250
    assert first["rolling_mean_3"] == (1240 + 1230 + 1220) / 3


def test_lag_is_empty_after_a_gap(make_traffic):
    """Deux lignes qui se suivent avec un trou ne sont pas deux heures consécutives."""
    df = make_traffic(6).filter("hour(date_time) != 3")
    row = add_features(df).filter("hour = 4").first()
    assert row["traffic_lag_1"] is None
    assert row["traffic_lag_2"] == 1020


def test_features_do_not_use_the_future(make_traffic):
    """Changer le futur ne doit changer aucune variable d'entrée du présent."""
    normal = add_features(make_traffic(30)).filter("traffic_volume = 1250").first()
    changed = add_features(make_traffic(30, {i: {"traffic_volume": 9999} for i in range(26, 30)}))
    assert changed.filter("traffic_volume = 1250").first() == normal


def test_split_respects_time(make_traffic):
    parts = chronological_split(make_traffic(100))
    limits = [(min(d), max(d)) for d in
              ([r["date_time"] for r in p.collect()] for p in parts)]
    assert limits[0][1] < limits[1][0] and limits[1][1] < limits[2][0]
    assert [p.count() for p in parts] == [70, 15, 15]


def test_congestion_label(spark):
    df = spark.createDataFrame([(100,), (200,), (201,), (500,), (501,)], ["target_traffic"])
    labels = [r["congestion_label"] for r in add_congestion_label(df, 200, 500).collect()]
    assert labels == [0.0, 0.0, 1.0, 1.0, 2.0]
