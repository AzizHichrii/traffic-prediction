"""17.5 - Test du streaming complet, dans un dossier temporaire."""
import os
import subprocess
import sys

import pandas as pd


def run(module, folder, *options):
    """Lance un module du projet avec son propre dossier de streaming."""
    env = {**os.environ, "TRAFFIC_STREAM_DIR": folder.as_posix(), "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, "-m", module, *options], env=env,
                            capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stderr


def read_output(folder):
    return pd.concat([pd.read_parquet(f) for f in (folder / "output").glob("*/*.parquet")])


def test_full_streaming_path(trained_project, tmp_path):
    # 1. Cinq observations et un événement invalide
    run("src.streaming.producer", tmp_path, "--interval", "0", "--limit", "5")
    bad = tmp_path / "input" / "99990101_000000.json"
    bad.write_text('{"date_time": "pas une date", "traffic_volume": 5}')
    log = run("src.streaming.consumer", tmp_path, "--once")

    first = read_output(tmp_path)
    assert len(first) == 5
    assert "1 invalide(s)" in log
    assert set(first["status"]) == {"ok"}
    assert first["predicted_volume"].notna().all()
    assert set(first["level"]) <= {"Low", "Moderate", "Heavy"}
    assert (first["alert"] == (first["level"] == "Heavy")).all()

    # 2. Le producteur n'envoie rien deux fois, et le checkpoint évite de
    #    retraiter les cinq premières observations
    log = run("src.streaming.producer", tmp_path, "--interval", "0", "--limit", "8")
    assert "'sent': 3, 'duplicate': 5" in log
    run("src.streaming.consumer", tmp_path, "--once")
    second = read_output(tmp_path)
    assert len(second) == 8
    assert second["date_time"].is_unique
