"""Lecture des résultats produits par les modules de traitement."""
from pathlib import Path

import pandas as pd
import streamlit as st
from dateutil.tz import tzlocal

from src.config.settings import (
    CLASSES, CONGESTION_REPORT, REGRESSION_REPORT, RESULTS, SILVER,
    STREAM_OUTPUT, TEST_PREDICTIONS,
)
from src.utils.files import read_json

WEEKDAYS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]


def to_local(dates):
    """
    Remet les dates d'un fichier Parquet à l'heure locale.

    Spark enregistre les dates en UTC, et Pandas les lit sans les convertir :
    sans cette fonction, toutes les heures seraient décalées.
    """
    return dates.dt.tz_localize("UTC").dt.tz_convert(tzlocal()).dt.tz_localize(None)


def stop_if_missing(path, command):
    """Affiche un message clair et arrête la page si un fichier manque."""
    if not Path(path).exists():
        st.error(f"Le fichier `{path}` n'existe pas encore. Lance `{command}`.")
        st.stop()


@st.cache_data(show_spinner="Chargement de l'historique...")
def _read_history(version):
    df = pd.read_parquet(SILVER).drop(columns=["source", "ingested_at"])
    df["date_time"] = to_local(df["date_time"])
    df["hour"] = df["date_time"].dt.hour
    df["weekday"] = df["date_time"].dt.dayofweek
    return df.sort_values("date_time", ignore_index=True)


def load_history():
    """Trafic historique nettoyé (couche Silver)."""
    stop_if_missing(SILVER, "python main.py history")
    # La date du dossier change après un nouveau nettoyage : le cache est alors refait
    return _read_history(Path(SILVER).stat().st_mtime)


def load_test_predictions():
    """Prédictions des deux modèles sur le jeu de test."""
    stop_if_missing(TEST_PREDICTIONS, "python main.py validate")
    df = pd.read_csv(TEST_PREDICTIONS, parse_dates=["date_time"])
    df["predicted_for"] = df["date_time"] + pd.Timedelta(hours=1)
    for kind in ("real", "pred"):
        df[f"level_{kind}"] = df[f"class_{kind}"].map(dict(enumerate(CLASSES)))
    return df


def load_regression_report():
    stop_if_missing(REGRESSION_REPORT, "python main.py train")
    return read_json(REGRESSION_REPORT)


def load_congestion_report():
    stop_if_missing(CONGESTION_REPORT, "python main.py train")
    return read_json(CONGESTION_REPORT)


def load_regression_errors():
    path = f"{RESULTS}/regression_errors.json"
    stop_if_missing(path, "python main.py validate")
    return read_json(path)


def load_stream():
    """
    Résultats du streaming, ou un tableau vide si rien n'est encore arrivé.

    On lit seulement les micro-batches terminés (fichier _SUCCESS présent).
    """
    parts = [pd.read_parquet(file)
             for done in sorted(Path(STREAM_OUTPUT).glob("batch_id=*/_SUCCESS"))
             for file in done.parent.glob("*.parquet")]
    if not parts:
        return pd.DataFrame()

    df = pd.concat(parts, ignore_index=True)
    for col in ("date_time", "predicted_for", "processed_at"):
        df[col] = to_local(df[col])
    return df.sort_values("date_time", ignore_index=True)
