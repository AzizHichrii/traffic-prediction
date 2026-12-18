# Dictionnaire des données (étape 8)

## Couche Gold : variables utilisées par les modèles

| Variable | Type | Description | Régression | Classification |
|---|---|---|---|---|
| `traffic_volume` | entier | Volume de l'heure actuelle | oui | oui |
| `traffic_lag_1`, `_2`, `_3` | entier | Volume 1, 2 et 3 heures avant | oui | oui |
| `traffic_lag_24` | entier | Volume de la même heure la veille | oui | oui |
| `rolling_mean_3` | décimal | Moyenne des 3 dernières heures, actuelle comprise | oui | oui |
| `hour` | entier | Heure, de 0 à 23 | oui | oui |
| `day_of_week` | entier | Jour, 0 = lundi et 6 = dimanche | oui | oui |
| `month` | entier | Mois, de 1 à 12 | oui | oui |
| `is_weekend` | 0 ou 1 | Samedi ou dimanche | oui | oui |
| `is_rush_hour` | 0 ou 1 | De 6 h à 8 h ou de 15 h à 17 h, en semaine | oui | oui |
| `temp` | décimal | Température en Kelvin | oui | oui |
| `rain_1h`, `snow_1h` | décimal | Pluie et neige de l'heure, en mm | oui | oui |
| `clouds_all` | entier | Couverture nuageuse, en % | oui | oui |
| `holiday` | texte | Nom du jour férié, ou `None` | encodé | encodé |
| `weather_main` | texte | Météo principale | encodé | encodé |

## Cibles

| Variable | Description |
|---|---|
| `target_traffic` | Volume de l'heure suivante (régression) |
| `congestion_label` | 0 = Low, 1 = Moderate, 2 = Heavy, calculé à partir de `target_traffic`. Créé pendant l'entraînement, avec des seuils calculés sur l'entraînement seulement |

Il n'y a donc qu'une table Gold pour les deux modèles : seule la cible change.

## Colonnes gardées mais non utilisées

| Colonne | Raison |
|---|---|
| `weather_description` | Version détaillée de `weather_main`, redondante |
| `day`, `year` | Pas d'effet régulier utile pour prévoir l'heure suivante |
| `source`, `ingested_at` | Traçabilité |

## Règles de transformation

1. Les lags sont cherchés à **l'heure exacte**. Si l'heure manque, la valeur est vide.
2. Une ligne sans lag complet ou sans cible est retirée de Gold (40 575 lignes deviennent 34 319).
3. Les variables texte sont encodées avec `StringIndexer` puis `OneHotEncoder`.
4. Une catégorie inconnue est acceptée : elle ne bloque pas la prédiction.
