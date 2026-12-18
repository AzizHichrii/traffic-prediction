"""Lecture et écriture des rapports JSON, avec des erreurs claires."""
import json
from pathlib import Path


def require(path, hint):
    """Arrête le programme avec un message utile si un fichier manque."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} est introuvable. Lance d'abord : {hint}")


def read_json(path):
    """Lit un fichier JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    """Écrit un fichier JSON lisible et crée le dossier si besoin."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
