"""
Étape 6 - Rapport de qualité des données.

Compare Bronze (avant nettoyage) et Silver (après nettoyage), puis écrit
reports/data_quality.md et une figure avec les boxplots.

Lancement (après le nettoyage) : python -m src.analysis.data_quality
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config.settings import BRONZE, FIGURES, SILVER
from src.config.spark_config import get_spark_session
from src.utils.files import require

NUMERIC = ["temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"]


def stats_table(pdf):
    """Minimum, quartiles, maximum et valeurs hors de 1,5 x l'écart interquartile."""
    lines = ["| Variable | Min | Q1 | Médiane | Q3 | Max | Hors 1,5 x IQR |",
             "|---|---|---|---|---|---|---|"]
    for col in NUMERIC:
        low, q1, median, q3, high = pdf[col].quantile([0, 0.25, 0.5, 0.75, 1])
        margin = 1.5 * (q3 - q1)
        outliers = ((pdf[col] < q1 - margin) | (pdf[col] > q3 + margin)).sum()
        lines.append(f"| `{col}` | {low:g} | {q1:g} | {median:g} | {q3:g} | {high:g} | {outliers} |")
    return "\n".join(lines)


if __name__ == "__main__":
    require(SILVER, "python main.py clean")
    spark = get_spark_session()
    bronze = spark.read.parquet(BRONZE).drop("source", "ingested_at").toPandas()
    silver = spark.read.parquet(SILVER).drop("source", "ingested_at").toPandas()
    spark.stop()

    gaps = silver["date_time"].sort_values().diff().dt.total_seconds().div(3600)
    expected = int((silver["date_time"].max() - silver["date_time"].min()).total_seconds() / 3600) + 1
    longest = gaps.idxmax()

    Path(FIGURES).mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(NUMERIC), figsize=(14, 4))
    for axis, col in zip(axes, NUMERIC):
        axis.boxplot(silver[col], widths=0.5)
        axis.set_title(col)
        axis.set_xticks([])
    figure.suptitle("Variables numériques après nettoyage (couche Silver)")
    figure.tight_layout()
    figure.savefig(f"{FIGURES}/00_boxplots_quality.png", dpi=120)

    report = f"""# Rapport de qualité des données

Fichier généré par `python -m src.analysis.data_quality`.

## Résumé

| Contrôle | Bronze | Silver |
|---|---|---|
| Lignes | {len(bronze)} | {len(silver)} |
| Lignes entièrement dupliquées | {bronze.duplicated().sum()} | {silver.duplicated().sum()} |
| Heures répétées | {bronze["date_time"].duplicated().sum()} | {silver["date_time"].duplicated().sum()} |
| Valeurs nulles | {bronze.isna().sum().sum()} | {silver.isna().sum().sum()} |
| Températures à 0 K | {(bronze["temp"] <= 200).sum()} | {(silver["temp"] <= 200).sum()} |
| Pluie de 500 mm/h ou plus | {(bronze["rain_1h"] >= 500).sum()} | {(silver["rain_1h"] >= 500).sum()} |

## Décisions de nettoyage

| Problème | Décision | Raison |
|---|---|---|
| Lignes identiques | Supprimées | Elles n'apportent aucune information |
| Même heure répétée | Une seule ligne gardée | Seule la météo change, le volume est le même |
| Température à 0 K | Remplacée par la dernière valeur valide | Physiquement impossible |
| Pluie de 9831 mm/h | Remplacée par la dernière valeur valide | Physiquement impossible |
| Jour férié noté seulement à minuit | Étendu à toute la journée | L'information concerne la journée entière |
| Valeurs extrêmes mais possibles | Gardées | Elles peuvent correspondre à des événements réels |

Limite : quand une heure a plusieurs météos, on garde la première par ordre
alphabétique. Les météos comme Snow ou Thunderstorm sont donc moins
représentées dans Silver que dans Bronze.

## Valeurs numériques avant nettoyage (Bronze)

{stats_table(bronze)}

## Valeurs numériques après nettoyage (Silver)

{stats_table(silver)}

Pour `rain_1h` et `snow_1h`, presque toutes les valeurs sont à 0 : chaque
heure de pluie ou de neige sort donc de l'intervalle, sans être une erreur.

![Boxplots](figures/00_boxplots_quality.png)

## Cohérence temporelle

- Période : du {silver["date_time"].min()} au {silver["date_time"].max()}.
- Heures attendues : {expected}. Heures présentes : {len(silver)} ({len(silver) / expected:.1%}).
- Interruptions de plus d'une heure : {(gaps > 1).sum()}.
- Plus longue interruption : {gaps.max() / 24:.0f} jours, jusqu'au {silver.loc[longest, "date_time"]}.

Ces trous sont pris en compte : les variables historiques sont calculées sur
l'heure exacte, et une ligne sans historique complet est retirée de Gold.
"""
    Path("reports/data_quality.md").write_text(report, encoding="utf-8")
    print(report)
