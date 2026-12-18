"""17.6 - Tests du dashboard : chaque page s'affiche sans erreur."""
import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["01_overview", "02_traffic_analysis", "03_traffic_prediction",
         "04_congestion_detection", "05_realtime_monitoring"]


def open_page(name):
    app = AppTest.from_file("../dashboard/app.py", default_timeout=120).run()
    return app.switch_page(f"views/{name}.py").run()


@pytest.mark.parametrize("name", PAGES)
def test_page_is_displayed(trained_project, name):
    app = open_page(name)
    assert not app.exception
    assert app.title


def test_filters_change_the_result(trained_project):
    app = open_page("02_traffic_analysis")
    before = app.metric[0].value
    app.selectbox[0].set_value("Week-end").run()
    assert not app.exception
    assert app.metric[0].value != before


def test_prediction_form(trained_project):
    app = open_page("03_traffic_prediction")
    before = len(app.metric)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(app.metric) == before + 2  # volume prédit et niveau de trafic
