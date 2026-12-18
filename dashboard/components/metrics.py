"""Indicateurs chiffrés affichés en haut des pages."""
import streamlit as st

ICONS = {"Low": "🟢", "Moderate": "🟠", "Heavy": "🔴"}


def number(value):
    """1234567 -> '1 234 567'."""
    return f"{value:,.0f}".replace(",", " ")


def percent(value, digits=0):
    """0.947 -> '94,7 %'."""
    return f"{value * 100:.{digits}f} %".replace(".", ",")


def level_text(level):
    """Niveau de trafic avec son icône, lisible sans la couleur."""
    return f"{ICONS[level]} {level}" if level in ICONS else "Inconnu"


def metric_row(items):
    """Affiche une ligne d'indicateurs : (titre, valeur) ou (titre, valeur, écart)."""
    for column, item in zip(st.columns(len(items)), items):
        column.metric(item[0], item[1], item[2] if len(item) > 2 else None,
                      delta_color="off", border=True, height="stretch")
