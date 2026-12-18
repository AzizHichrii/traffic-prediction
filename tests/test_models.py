"""17.4 - Tests des modèles, entraînés sur un très petit jeu de données."""
import pytest
from pyspark.ml import PipelineModel
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.regression import RandomForestRegressor

from src.congestion.train_classification import class_metrics, confusion_matrix
from src.config.settings import CONGESTION_MODEL, LABEL, REGRESSION_MODEL, TARGET
from src.prediction.train_regression import evaluate
from src.preprocessing.features import build_features
from src.utils.ml import add_congestion_label, feature_importance, make_pipeline


@pytest.fixture
def small_gold(make_traffic):
    return build_features(make_traffic(120)).cache()


def test_regression_train_save_reload(small_gold, tmp_path):
    model = make_pipeline(RandomForestRegressor(labelCol=TARGET, numTrees=5, seed=1)).fit(small_gold)
    path = (tmp_path / "regression").as_posix()
    model.write().overwrite().save(path)

    before = [r["prediction"] for r in model.transform(small_gold).collect()]
    after = [r["prediction"] for r in PipelineModel.load(path).transform(small_gold).collect()]
    assert before == after and len(after) == small_gold.count()

    scores = evaluate(model.transform(small_gold))
    assert set(scores) == {"mae", "rmse", "r2"}
    assert scores["r2"] > 0.8  # la relation est très simple : le modèle doit l'apprendre


def test_classification_train_save_reload(small_gold, tmp_path):
    df = add_congestion_label(small_gold, 1500, 1850)
    model = make_pipeline(RandomForestClassifier(labelCol=LABEL, numTrees=5, seed=1)).fit(df)
    path = (tmp_path / "congestion").as_posix()
    model.write().overwrite().save(path)

    pred = PipelineModel.load(path).transform(df)
    assert {r["prediction"] for r in pred.collect()} <= {0.0, 1.0, 2.0}
    assert sum(map(sum, confusion_matrix(pred))) == df.count()

    ranking = feature_importance(model)
    assert sum(item["importance"] for item in ranking) == pytest.approx(1, abs=0.001)


def test_unknown_category_does_not_crash(small_gold, make_traffic):
    model = make_pipeline(RandomForestRegressor(labelCol=TARGET, numTrees=2, seed=1)).fit(small_gold)
    new = build_features(make_traffic(30, {i: {"weather_main": "Tornado"} for i in range(30)}))
    assert model.transform(new).count() == new.count()


def test_class_metrics_values():
    scores = class_metrics([[8, 2, 0], [0, 10, 0], [0, 5, 5]])
    assert scores["Low"]["recall"] == 0.8
    assert scores["Low"]["precision"] == 1.0
    assert scores["Heavy"]["recall"] == 0.5


def test_saved_models_can_be_loaded(spark, trained_project):
    for path in (REGRESSION_MODEL, CONGESTION_MODEL):
        assert len(PipelineModel.load(path).stages) == 5
