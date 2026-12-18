"""17.2 - Tests du nettoyage."""
from src.preprocessing.clean_data import clean


def test_exact_duplicates_are_removed(make_traffic):
    df = make_traffic(3)
    assert clean(df.union(df)).count() == 3


def test_one_row_per_hour(make_traffic):
    df = make_traffic(2)
    other_weather = make_traffic(2, {0: {"weather_main": "Rain"}, 1: {"weather_main": "Rain"}})
    result = clean(df.union(other_weather))
    assert result.count() == 2
    assert result.select("date_time").distinct().count() == 2


def test_impossible_values_use_last_valid_value(make_traffic):
    df = make_traffic(3, {0: {"temp": 270.0, "rain_1h": 1.5}, 1: {"temp": 0.0, "rain_1h": 9831.3}})
    row = clean(df).orderBy("date_time").collect()[1]
    assert row["temp"] == 270.0
    assert row["rain_1h"] == 1.5


def test_rows_without_volume_or_date_are_removed(make_traffic):
    df = make_traffic(4, {1: {"traffic_volume": None}, 2: {"date_time": None}})
    assert clean(df).count() == 2


def test_holiday_covers_the_whole_day_only(make_traffic):
    df = make_traffic(30, {0: {"holiday": "Labor Day"}})
    rows = clean(df).orderBy("date_time").collect()
    assert all(r["holiday"] == "Labor Day" for r in rows[:24])
    assert all(r["holiday"] == "None" for r in rows[24:])
