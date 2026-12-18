"""17.1 - Tests de l'ingestion."""
import pytest

from src.ingestion.load_data import load_raw

HEADER = ("holiday,temp,rain_1h,snow_1h,clouds_all,weather_main,"
          "weather_description,date_time,traffic_volume\n")


def test_csv_is_read_with_correct_types(spark, tmp_path):
    path = tmp_path / "traffic.csv"
    path.write_text(HEADER + "None,288.28,0.0,0.0,40,Clouds,scattered clouds,2012-10-02 09:00:00,5545\n"
                             "None,289.36,0.0,0.0,75,Clouds,broken clouds,2012-10-02 10:00:00,4516\n")
    df = load_raw(spark, path)

    assert df.count() == 2
    assert df.columns == HEADER.strip().split(",")
    types = dict(df.dtypes)
    assert types["date_time"] == "timestamp"
    assert types["traffic_volume"] == "int"
    assert df.first()["traffic_volume"] == 5545


def test_missing_file_gives_clear_error(spark, tmp_path):
    with pytest.raises(FileNotFoundError, match="absent.csv"):
        load_raw(spark, tmp_path / "absent.csv")


def test_wrong_columns_are_refused(spark, tmp_path):
    path = tmp_path / "wrong.csv"
    path.write_text(HEADER.replace("temp", "temperature")
                    + "None,288.28,0.0,0.0,40,Clouds,clouds,2012-10-02 09:00:00,5545\n")
    with pytest.raises(Exception):
        load_raw(spark, path).collect()
