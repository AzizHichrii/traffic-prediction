"""
Étape 9.10 - Analyse des erreurs du modèle de régression.

Utilise les prédictions du test déjà enregistrées par la validation : aucun
modèle n'est rechargé ici.

Lancement (après la validation) : python -m src.prediction.analyze_regression
"""
import matplotlib
# "Agg" : enregistre les images sans ouvrir de fenêtre
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config.settings import FIGURES, REGRESSION_REPORT, RESULTS, TEST_PREDICTIONS
from src.utils.files import read_json, require, write_json

BLUE, ORANGE = "#257de0", "#f47230"


def save(name):
    """Enregistre le graphique en cours, puis le ferme."""
    plt.tight_layout()
    plt.savefig(f"{FIGURES}/{name}.png", dpi=120)
    plt.close()


def error_summary(df):
    """MAE, RMSE, biais et erreur relative d'un groupe de lignes."""
    error = df["real"] - df["predicted"]
    return {
        "rows": len(df),
        "mae": round(float(error.abs().mean()), 1),
        "rmse": round(float((error ** 2).mean() ** 0.5), 1),
        # Biais positif = le modèle prédit trop bas en moyenne
        "bias": round(float(error.mean()), 1),
        "mae_percent": round(float(error.abs().mean() / df["real"].mean() * 100), 1),
    }


if __name__ == "__main__":
    require(TEST_PREDICTIONS, "python main.py validate")
    df = pd.read_csv(TEST_PREDICTIONS, parse_dates=["date_time"])
    df["error"] = df["real"] - df["predicted"]

    # Figure 10 : deux semaines du test, réel et prédit.
    # La date affichée est celle de l'heure prédite (une heure après).
    df["predicted_for"] = df["date_time"] + pd.Timedelta(hours=1)
    part = df[(df["predicted_for"] >= "2018-06-04") & (df["predicted_for"] < "2018-06-18")]
    part = part.set_index("predicted_for").asfreq("h")  # les trous restent visibles
    plt.figure(figsize=(12, 4))
    plt.plot(part.index, part["real"], color=BLUE, linewidth=2, label="Réel")
    plt.plot(part.index, part["predicted"], color=ORANGE, linewidth=1.2, label="Prédit")
    plt.ylabel("Véhicules par heure")
    plt.title("Trafic réel et prédit, du 4 au 17 juin 2018")
    plt.legend()
    save("10_regression_real_vs_predicted")

    # Figure 11 : distribution des erreurs (résidus)
    sns.histplot(df["error"], bins=60, color=BLUE)
    plt.axvline(0, color="#666666", linewidth=1)
    plt.xlabel("Erreur = réel - prédit (véhicules)")
    plt.ylabel("Nombre d'heures")
    plt.title("Distribution des erreurs sur le test")
    save("11_regression_residuals")

    # Figure 12 : erreur moyenne selon l'heure prédite
    hourly = df.assign(hour=df["predicted_for"].dt.hour, abs_error=df["error"].abs())
    hourly = hourly.groupby("hour", as_index=False)["abs_error"].mean()
    plt.figure(figsize=(9, 4))
    sns.barplot(data=hourly, x="hour", y="abs_error", color=BLUE)
    plt.xlabel("Heure prédite")
    plt.ylabel("Erreur absolue moyenne")
    plt.title("Erreur moyenne selon l'heure")
    save("12_regression_error_by_hour")

    # Figure 13 : comparaison des modèles sur la validation
    scores = read_json(REGRESSION_REPORT)["validation"]
    names = {"baseline": "Référence naïve", "linear": "Linear Regression",
             "random_forest": "Random Forest", "gbt": "GBT"}
    table = pd.DataFrame([{"model": names[k], "rmse": v["rmse"]} for k, v in scores.items()])
    plt.figure(figsize=(8, 3.5))
    axis = sns.barplot(data=table, x="rmse", y="model", color=BLUE)
    axis.bar_label(axis.containers[0], fmt="%.0f", padding=4)
    plt.xlabel("RMSE sur la validation (plus petit = meilleur)")
    plt.ylabel("")
    save("13_regression_model_comparison")

    # Figure 14 : variables les plus importantes
    path = f"{RESULTS}/feature_importance_regression.json"
    require(path, "python main.py importance")
    top = pd.DataFrame(read_json(path)[:10])
    plt.figure(figsize=(8, 4))
    sns.barplot(data=top, x="importance", y="feature", color=BLUE)
    plt.xlabel("Importance (somme de toutes les variables = 1)")
    plt.ylabel("")
    save("14_regression_importance")

    # Erreurs pendant et hors des heures de pointe
    rush = df["is_rush_hour"] == 1
    report = {
        "all_test": error_summary(df),
        "rush_hours": error_summary(df[rush]),
        "other_hours": error_summary(df[~rush]),
        "worst_hours": [
            {"predicted_for": str(r.predicted_for), "real": int(r.real), "predicted": int(r.predicted)}
            for r in df.loc[df["error"].abs().nlargest(5).index].itertuples()
        ],
    }
    write_json(f"{RESULTS}/regression_errors.json", report)
    for name, scores in report.items():
        print(name, scores)
