"""
Étape 18 - Rapport d'évaluation : reports/evaluation.md et deux figures.

Rassemble les résultats déjà enregistrés en JSON. Rien n'est recalculé.

Lancement (après experiments et performance) : python -m src.evaluation.report
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config.settings import CLASSES, CONGESTION_REPORT, FIGURES, REGRESSION_REPORT, RESULTS
from src.utils.files import read_json, require

BLUE, GRAY = "#257de0", "#9aa5b1"
NAMES = {"baseline": "Référence naïve", "linear": "Linear Regression", "random_forest": "Random Forest",
         "gbt": "GBT", "logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree",
         "without_history": "Sans historique", "with_history": "Avec historique",
         "load_csv_count": "Lire le CSV", "ingest_to_bronze": "CSV vers Bronze",
         "clean_to_silver": "Nettoyage vers Silver", "features_to_gold": "Variables vers Gold",
         "save_silver_only": "Écriture de Silver seule",
         "interval_0.2s": "1 envoi toutes les 0,2 s", "interval_1s": "1 envoi par seconde",
         "interval_2s": "1 envoi toutes les 2 s", "long_run": "1000 envois d'un coup",
         "all_test": "Tout le test", "rush_hours": "Heures de pointe", "other_hours": "Autres heures",
         "1_low_traffic_night": "Nuit (0 h à 3 h)", "2_rush_hour": "Heures de pointe",
         "3_bad_weather": "Pluie, neige, orage", "4_unusual_holiday": "Jours fériés"}


def table(rows, columns, first=""):
    """Tableau Markdown. rows : {nom: valeurs} ; columns : {clé: titre}."""
    lines = ["| " + " | ".join([first, *columns.values()]) + " |", "|---" * (len(columns) + 1) + "|"]
    for name, values in rows.items():
        cells = [str(values.get(key, "-")).replace(".", ",") for key in columns]
        lines.append("| " + " | ".join([NAMES.get(name, name), *cells]) + " |")
    return "\n".join(lines)


def history_figure(experiments):
    """E1 et E3 : effet de l'historique sur les deux modèles."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for axis, key, metric, title in (
            (axes[0], "E1_regression_history", "mae", "E1 : erreur moyenne (véhicules)"),
            (axes[1], "E3_classification_history", "accuracy", "E3 : part de classes correctes")):
        values = [experiments[key][name][metric] for name in ("without_history", "with_history")]
        bars = axis.bar(["Sans historique", "Avec historique"], values, color=[GRAY, BLUE], width=0.55)
        axis.bar_label(bars, fmt="%.0f" if metric == "mae" else "%.3f", padding=3)
        axis.set_title(title)
        axis.margins(y=0.15)
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(f"{FIGURES}/15_experiments_history.png", dpi=120)
    plt.close(figure)


def latency_figure(streaming):
    """E5 : latence selon la vitesse d'envoi."""
    names = [n for n in streaming if n.startswith("interval")]
    figure, axis = plt.subplots(figsize=(7, 3.8))
    bars = axis.bar([NAMES[n] for n in names], [streaming[n]["latency_mean_s"] for n in names],
                    color=BLUE, width=0.55)
    axis.bar_label(bars, fmt="%.1f s", padding=3)
    axis.set_title("E5 : latence moyenne entre la réception et le résultat")
    axis.set_ylabel("Secondes")
    axis.margins(y=0.15)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(f"{FIGURES}/16_streaming_latency.png", dpi=120)
    plt.close(figure)


if __name__ == "__main__":
    require(f"{RESULTS}/experiments.json", "python -m src.evaluation.experiments")
    require(f"{RESULTS}/performance.json", "python -m src.evaluation.performance")
    experiments = read_json(f"{RESULTS}/experiments.json")
    performance = read_json(f"{RESULTS}/performance.json")
    regression, congestion = read_json(REGRESSION_REPORT), read_json(CONGESTION_REPORT)
    errors = read_json(f"{RESULTS}/regression_errors.json")
    validation = read_json(f"{RESULTS}/validation.json")

    history_figure(experiments)
    latency_figure(performance["streaming"])

    e1, e3 = experiments["E1_regression_history"], experiments["E3_classification_history"]
    gain = 1 - e1["with_history"]["mae"] / e1["without_history"]["mae"]
    machine = performance["machine"]
    matrix = congestion["test_confusion_matrix"]
    confusion = {f"Réel {CLASSES[i]}": dict(enumerate(row)) for i, row in enumerate(matrix)}
    volume_metrics = {"mae": "MAE", "rmse": "RMSE", "r2": "R²"}
    class_metrics = {"accuracy": "Accuracy", "weightedPrecision": "Precision",
                     "weightedRecall": "Recall", "f1": "F1"}

    text = f"""# Rapport d'évaluation (étapes 11 et 18)

Fichier généré par `python main.py evaluate`.

## 1. Modèles retenus

### Régression : {NAMES[regression["best"]]}

{table({"Référence naïve (test)": regression["baseline_test"], "Modèle retenu (test)": regression["test"]}, volume_metrics)}

La référence naïve suppose que l'heure suivante sera identique à l'heure actuelle.

{table({k: errors[k] for k in ("all_test", "rush_hours", "other_hours")},
       {"rows": "Heures", "mae": "MAE", "mae_percent": "MAE en % du volume", "bias": "Biais"})}

Un biais positif veut dire que le modèle prédit un peu trop bas en moyenne.

### Classification : {NAMES[congestion["best"]]}

{table({"Classe majoritaire (test)": congestion["baseline_test"], "Modèle retenu (test)": congestion["test"]}, class_metrics)}

{table(congestion["test_per_class"], {"precision": "Precision", "recall": "Recall", "f1": "F1"}, "Classe")}

{table(confusion, {i: f"Prédit {name}" for i, name in enumerate(CLASSES)})}

## 2. Validation des deux modèles ensemble

{table(validation["scenarios"], {"rows": "Heures", "mae": "MAE", "class_accuracy": "Classes correctes",
                                 "models_agreement": "Modèles d'accord"}, "Scénario")}

Les modèles se contredisent dans {validation["disagreements"]["neighbor_classes"]} cas entre classes voisines,
et dans {validation["disagreements"]["low_vs_heavy"]} cas entre Low et Heavy.

## 3. Expérimentations

### E1 - Régression sans et avec l'historique (test)

{table(e1, volume_metrics)}

L'historique du trafic réduit l'erreur moyenne de {gain:.0%}.

### E2 - Modèles de régression (validation)

{table(experiments["E2_regression_models"], volume_metrics, "Modèle")}

### E3 - Classification sans et avec l'historique (test)

{table(e3, {**class_metrics, "heavy_recall": "Recall Heavy"})}

![Effet de l'historique](figures/15_experiments_history.png)

### E4 - Modèles de classification (validation)

{table(experiments["E4_classification_models"], class_metrics, "Modèle")}

`GBTClassifier` de Spark ne gère que deux classes : il est remplacé par Decision Tree.

### E5 - Streaming selon la vitesse d'envoi

{table(performance["streaming"], {"events": "Événements", "batches": "Micro-batches",
                                  "latency_mean_s": "Latence moyenne (s)", "latency_max_s": "Latence max (s)",
                                  "throughput_events_per_s": "Débit (événements/s)",
                                  "peak_memory_mb": "Mémoire max (Mo)", "invalid_events": "Invalides",
                                  "errors": "Erreurs"})}

![Latence](figures/16_streaming_latency.png)

Le premier micro-batch est le plus lent, car Spark se met en route : c'est lui qui
explique la latence maximale. Ensuite, la latence vient du délai de 5 secondes entre
deux micro-batches et du temps de calcul. Pour les envois espacés, le débit est limité
par le producteur, pas par Spark.

La mémoire est une valeur approximative : quand Java lance un petit programme, il peut
être compté deux fois pendant un instant.

### E6 - Temps de traitement

{table({k: {"s": v} for k, v in performance["batch_times_s"].items()}, {"s": "Secondes"}, "Étape")}

{table({k: {"mb": v} for k, v in performance["parquet_size_mb"].items()}, {"mb": "Taille Parquet (Mo)"}, "Couche")}

Démarrage du dashboard : {str(performance["dashboard_startup_s"]).replace(".", ",")} s.
La première mesure (« Lire le CSV ») comprend aussi la mise en route de Spark.

## 4. Conditions de mesure

Temps mesurés sur : {machine["system"]}, {machine["cores"]} cœurs, {str(machine["memory_gb"]).replace(".", ",")} Go de mémoire.
Les temps changent d'un ordinateur à l'autre ; les scores des modèles, non.

## 5. Limites

- Une seule route et un seul capteur : le modèle ne s'applique pas à une autre route.
- Le dataset a un trou de 307 jours (2014-2015) et d'autres interruptions plus courtes.
- Le « temps réel » est une simulation à partir de données historiques.
- Les niveaux de congestion viennent du volume, pas de la vitesse des véhicules.
- Après une interruption des données, il faut 24 heures avant de prédire à nouveau.
"""
    Path("reports/evaluation.md").write_text(text, encoding="utf-8")
    print("Rapport enregistré : reports/evaluation.md")
