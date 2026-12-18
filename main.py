"""
Point d'entrée du projet : une commande par traitement.

Exemples :
    python main.py history              tout le mode historique, dans l'ordre
    python main.py train                entraîne seulement les modèles
    python main.py stream               démarre le consommateur Spark
    python main.py produce --limit 48   envoie 48 observations
    python main.py dashboard            ouvre le dashboard

Chaque étape est lancée dans son propre processus : une session Spark neuve
à chaque fois, et rien n'est réentraîné sans le demander.
"""
import argparse
import subprocess
import sys

from src.utils.logger import get_logger

logger = get_logger("main")

# Commande -> modules Python à lancer, dans l'ordre
STEPS = {
    "ingest": ["src.ingestion.load_data"],
    "clean": ["src.preprocessing.clean_data", "src.analysis.data_quality"],
    "features": ["src.preprocessing.features"],
    "eda": ["src.analysis.eda"],
    "train": ["src.prediction.train_regression", "src.congestion.train_classification"],
    "importance": ["src.interpretability.feature_importance"],
    "validate": ["src.validation.validate_models", "src.prediction.analyze_regression"],
    "evaluate": ["src.evaluation.experiments", "src.evaluation.performance",
                 "src.evaluation.report"],
    "produce": ["src.streaming.producer"],
    "stream": ["src.streaming.consumer"],
}
HISTORY = ["ingest", "clean", "features", "eda", "train", "importance", "validate"]


def run(command):
    """Lance une commande et s'arrête si elle échoue."""
    logger.info("Lancement : %s", " ".join(command[1:]))
    try:
        code = subprocess.run(command).returncode
    except KeyboardInterrupt:
        sys.exit(0)  # Ctrl + C : arrêt demandé par l'utilisateur
    if code != 0:
        logger.error("Échec (code %s) : %s", code, " ".join(command[1:]))
        sys.exit(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prédiction du trafic et détection de la congestion")
    parser.add_argument("command", choices=["history", *STEPS, "dashboard", "test"])
    # Les autres options (--limit, --interval, --once...) vont au module lancé
    args, options = parser.parse_known_args()

    if args.command == "dashboard":
        run([sys.executable, "-m", "streamlit", "run", "dashboard/app.py", *options])
    elif args.command == "test":
        run([sys.executable, "-m", "pytest", *options])
    else:
        names = HISTORY if args.command == "history" else [args.command]
        for name in names:
            for module in STEPS[name]:
                run([sys.executable, "-m", module, *options])
