"""Graphiques Plotly réutilisés par les différentes pages."""
import plotly.express as px
import plotly.graph_objects as go

from src.config.settings import CLASSES

BLUE, ORANGE = "#338ced", "#e76624"
LEVEL_COLORS = {"Low": "#00a888", "Moderate": "#d28e05", "Heavy": "#eb6263"}
VOLUME = "Véhicules par heure"


def _style(figure, x="", y="", height=360):
    """Même présentation pour tous les graphiques."""
    figure.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        separators=", ",
    )
    figure.update_xaxes(title=x, showgrid=False)
    figure.update_yaxes(title=y)
    return figure


def line(df, x, y):
    """Courbe simple d'une série dans le temps."""
    figure = px.line(df, x=x, y=y, color_discrete_sequence=[BLUE])
    figure.update_traces(line_width=2, hovertemplate="%{x}<br>%{y:,.0f} véhicules<extra></extra>")
    return _style(figure, y=VOLUME)


def real_vs_predicted(df, x, real, predicted):
    """Deux courbes : volume réel et volume prédit."""
    figure = go.Figure()
    for column, name, color in ((real, "Réel", BLUE), (predicted, "Prédit", ORANGE)):
        figure.add_scatter(x=df[x], y=df[column], name=name, mode="lines",
                           line=dict(color=color, width=2),
                           hovertemplate="%{y:,.0f} véhicules")
    figure.update_layout(hovermode="x unified")
    return _style(figure, y=VOLUME)


def bar(df, x, y, x_title="", y_title=VOLUME, horizontal=False):
    """Barres d'une seule série."""
    if horizontal:
        figure = px.bar(df, x=y, y=x, orientation="h", color_discrete_sequence=[BLUE])
        figure.update_traces(hovertemplate="%{y} : %{x:,.4~g}<extra></extra>")
        figure.update_yaxes(autorange="reversed")
        return _style(figure, x=y_title, y=x_title)
    figure = px.bar(df, x=x, y=y, color_discrete_sequence=[BLUE])
    figure.update_traces(hovertemplate="%{x} : %{y:,.0f}<extra></extra>")
    return _style(figure, x=x_title, y=y_title)


def histogram(df, column):
    """Distribution du volume de trafic."""
    figure = px.histogram(df, x=column, nbins=40, color_discrete_sequence=[BLUE])
    figure.update_traces(marker_line_width=1, marker_line_color="white",
                         hovertemplate="%{x} véhicules : %{y} heures<extra></extra>")
    return _style(figure, x=VOLUME, y="Nombre d'heures")


def heatmap(table):
    """Trafic moyen par jour (lignes) et par heure (colonnes)."""
    figure = px.imshow(table, aspect="auto", color_continuous_scale="Blues",
                       labels=dict(x="Heure", y="", color="Véhicules"))
    figure.update_traces(hovertemplate="%{y}, %{x} h : %{z:,.0f} véhicules<extra></extra>")
    return _style(figure, x="Heure")


def confusion(matrix):
    """Matrice de confusion : lignes = réel, colonnes = prédit."""
    figure = px.imshow(matrix, x=CLASSES, y=CLASSES, text_auto=True,
                       color_continuous_scale="Blues")
    figure.update_coloraxes(showscale=False)
    figure.update_traces(hovertemplate="Réel %{y}, prédit %{x} : %{z} heures<extra></extra>")
    return _style(figure, x="Classe prédite", y="Classe réelle")


def level_counts(levels):
    """Nombre d'observations par niveau de trafic."""
    counts = levels.value_counts().reindex(CLASSES, fill_value=0)
    figure = go.Figure(go.Bar(
        x=counts.index, y=counts.values, marker_color=[LEVEL_COLORS[c] for c in CLASSES],
        text=counts.values, textposition="outside", cliponaxis=False,
        hovertemplate="%{x} : %{y} heures<extra></extra>"))
    return _style(figure, y="Nombre d'heures")


def level_timeline(df, x, volume, level):
    """Volume dans le temps, avec une couleur par niveau de trafic."""
    figure = px.bar(df, x=x, y=volume, color=level, color_discrete_map=LEVEL_COLORS,
                    category_orders={level: CLASSES})
    figure.update_traces(hovertemplate="%{x}<br>%{y:,.0f} véhicules", marker_line_width=0)
    return _style(figure, y=VOLUME)
