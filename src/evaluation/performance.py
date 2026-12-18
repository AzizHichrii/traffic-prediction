"""
Étapes 18.1, 18.3, 18.4, et expérimentations E5 et E6.

Mesure les temps de traitement, le streaming et le démarrage du dashboard.
Tout est écrit dans un dossier temporaire : les vraies données du projet ne
sont pas modifiées. Les résultats dépendent de l'ordinateur utilisé.

Lancement : python -m src.evaluation.performance
"""
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd
import psutil

from src.config.settings import BRONZE, GOLD, RESULTS, SILVER
from src.config.spark_config import get_spark_session
from src.ingestion.load_data import load_raw
from src.preprocessing.clean_data import clean
from src.preprocessing.features import build_features
from src.utils.files import require, write_json

# (nom, secondes entre deux envois, nombre d'observations)
STREAM_RUNS = [("interval_0.2s", 0.2, 60), ("interval_1s", 1, 60),
               ("interval_2s", 2, 30), ("long_run", 0, 1000)]
STREAM_MEMORY = "2g"  # producteur et consommateur tournent en même temps
PORT = 8599


def timed(action):
    """Retourne la durée d'une action en secondes."""
    start = time.perf_counter()
    action()
    return round(time.perf_counter() - start, 2)


def folder_size_mb(path):
    return round(sum(f.stat().st_size for f in Path(path).rglob("*.parquet")) / 1e6, 2)


def measure_batch(folder):
    """E6 : temps de chaque étape du traitement historique."""
    spark = get_spark_session()
    paths = {name: f"{folder}/{name}" for name in ("bronze", "silver", "gold")}

    def save(df, name):
        df.write.mode("overwrite").parquet(paths[name])

    # Spark attend une écriture pour calculer : chaque durée comprend donc la
    # lecture, le traitement et l'écriture de l'étape
    times = {
        "load_csv_count": timed(lambda: load_raw(spark).count()),
        "ingest_to_bronze": timed(lambda: save(load_raw(spark), "bronze")),
        "clean_to_silver": timed(lambda: save(clean(spark.read.parquet(paths["bronze"])), "silver")),
        "features_to_gold": timed(
            lambda: save(build_features(spark.read.parquet(paths["silver"])), "gold")),
    }
    silver = spark.read.parquet(paths["silver"]).cache()
    silver.count()  # met les données en mémoire, pour mesurer l'écriture seule
    times["save_silver_only"] = timed(
        lambda: silver.write.parquet(f"{folder}/silver_copy"))
    spark.stop()
    return times


def family_of(process):
    """Un programme et tous ceux qu'il a lancés."""
    try:
        return [*process.children(recursive=True), process]
    except psutil.NoSuchProcess:
        return []


def memory_mb(process):
    """Mémoire utilisée par un programme et par ceux qu'il a lancés (dont Java)."""
    total = 0
    for p in family_of(process):
        try:
            total += p.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total / 1e6


def stop(process):
    """Arrête un programme et ceux qu'il a lancés."""
    family = family_of(process)
    for p in family:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(family, timeout=15)


def measure_stream(folder, interval, events):
    """E5 : lance le producteur et le consommateur, puis mesure la latence."""
    folder = Path(folder)
    env = {**os.environ, "TRAFFIC_STREAM_DIR": folder.as_posix(), "PYTHONIOENCODING": "utf-8",
           "TRAFFIC_SPARK_MEMORY": STREAM_MEMORY}
    log = folder / "consumer.txt"
    folder.mkdir(parents=True)
    with log.open("w", encoding="utf-8") as output:
        consumer = psutil.Popen([sys.executable, "-m", "src.streaming.consumer"],
                                env=env, stdout=output, stderr=output)
    try:
        start = time.perf_counter()
        while "En attente" not in log.read_text(encoding="utf-8", errors="replace"):
            if consumer.poll() is not None or time.perf_counter() - start > 180:
                raise RuntimeError(f"Le consommateur n'a pas démarré, voir {log}")
            time.sleep(0.5)
        startup = time.perf_counter() - start

        producer = subprocess.Popen(
            [sys.executable, "-m", "src.streaming.producer", "--interval", str(interval),
             "--limit", str(events)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        peak, deadline = 0, time.perf_counter() + 600
        while True:
            done = [p.parent for p in folder.glob("output/*/_SUCCESS")]
            rows = sum(len(pd.read_parquet(f)) for d in done for f in d.glob("*.parquet"))
            peak = max(peak, memory_mb(consumer))
            if rows >= events:
                break
            if consumer.poll() is not None or time.perf_counter() > deadline:
                raise RuntimeError(f"Streaming incomplet : {rows}/{events}, voir {log}")
            time.sleep(1)
        producer.wait()
    finally:
        stop(consumer)

    # Réception = création du fichier JSON ; fin = écriture du résultat
    finished = []
    for batch in folder.glob("output/*/_SUCCESS"):
        rows = sum(len(pd.read_parquet(f)) for f in batch.parent.glob("*.parquet"))
        finished += [batch.stat().st_mtime] * rows
    finished.sort()  # les observations sont envoyées et traitées dans le même ordre
    sent = [f.stat().st_mtime for f in sorted((folder / "input").glob("*.json"))]
    latencies = pd.Series([end - begin for begin, end in zip(sent, finished)])

    text = log.read_text(encoding="utf-8", errors="replace")
    duration = max(finished) - min(sent)
    return {
        "events": events,
        "interval_s": interval,
        "batches": len(list(folder.glob("output/*/_SUCCESS"))),
        "latency_mean_s": round(float(latencies.mean()), 2),
        "latency_max_s": round(float(latencies.max()), 2),
        "throughput_events_per_s": round(events / duration, 2),
        "invalid_events": sum(map(int, re.findall(r"(\d+) invalide\(s\)", text))),
        "errors": text.count("| ERROR |"),
        "consumer_startup_s": round(startup, 1),
        "peak_memory_mb": round(peak),
    }


def measure_dashboard():
    """Temps avant que le dashboard réponde."""
    server = psutil.Popen([sys.executable, "-m", "streamlit", "run", "dashboard/app.py",
                           "--server.headless", "true", "--server.port", str(PORT)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    start = time.perf_counter()
    try:
        while time.perf_counter() - start < 60:
            try:
                with urllib.request.urlopen(f"http://localhost:{PORT}/_stcore/health", timeout=1):
                    return round(time.perf_counter() - start, 1)
            except OSError:
                time.sleep(0.2)
        return None
    finally:
        stop(server)


if __name__ == "__main__":
    require(SILVER, "python main.py history")
    report = {
        "machine": {"system": f"{platform.system()} {platform.release()}",
                    "cores": os.cpu_count(),
                    "memory_gb": round(psutil.virtual_memory().total / 1e9, 1)},
        "parquet_size_mb": {p.split("/")[1]: folder_size_mb(p) for p in (BRONZE, SILVER, GOLD)},
    }
    # ignore_cleanup_errors : Windows garde parfois un fichier ouvert un instant
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
        temp = Path(temp_dir).as_posix()
        report["streaming"] = {}
        for name, interval, events in STREAM_RUNS:
            report["streaming"][name] = measure_stream(f"{temp}/{name}", interval, events)
            print(name, report["streaming"][name], flush=True)

        # En dernier : Java reste en mémoire après cette mesure
        report["batch_times_s"] = measure_batch(temp)
        print("Temps de traitement :", report["batch_times_s"], flush=True)

    report["dashboard_startup_s"] = measure_dashboard()
    print("Démarrage du dashboard :", report["dashboard_startup_s"], "s")
    write_json(f"{RESULTS}/performance.json", report)
