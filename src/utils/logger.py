"""Journal de l'application : messages à l'écran et dans logs/app.log."""
import logging
from pathlib import Path

from src.config.settings import LOG_FILE


def get_logger(name):
    """Retourne un logger qui écrit à l'écran et dans le fichier de log."""
    logger = logging.getLogger(name)
    if logger.handlers:  # déjà configuré : évite d'écrire chaque ligne deux fois
        return logger

    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                                  "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(), logging.FileHandler(LOG_FILE, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
