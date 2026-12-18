# Spécifications fonctionnelles (étape 1)

## Problème

Les embouteillages font perdre du temps et du carburant. Le projet utilise
les données horaires de l'autoroute I-94 (Minneapolis - Saint Paul) pour
prévoir le trafic une heure à l'avance et signaler les périodes chargées.

## Objectifs

| Objectif | Réponse du projet |
|---|---|
| Analyser l'historique du trafic | Analyse exploratoire et page « Analyse du trafic » |
| Nettoyer et transformer les données | Couches Bronze, Silver et Gold avec PySpark |
| Prédire le volume de l'heure suivante | Modèle de régression Spark ML |
| Classer le niveau de trafic | Modèle de classification : Low, Moderate, Heavy |
| Traiter les nouvelles observations | Spark Structured Streaming |
| Montrer les résultats | Dashboard Streamlit |
| Mesurer la fiabilité | Métriques, scénarios, tests et expérimentations |

## Acteurs

- **Utilisateur** : consulte les statistiques, les prédictions et les alertes.
- **Simulateur** : joue le rôle d'un capteur et envoie une observation par heure de trafic.
- **Système** : nettoie, prédit, classe et génère les alertes.

## Cas d'utilisation

| N° | Cas | Où |
|---|---|---|
| 1 | Consulter les statistiques générales | Page « Vue générale » |
| 2 | Analyser le trafic par heure et par jour | Page « Analyse du trafic » |
| 3 | Demander une prédiction du volume | Page « Prédiction du volume », onglet « Nouvelle prédiction » |
| 4 | Consulter le niveau de congestion prévu | Page « Niveaux de congestion » |
| 5 | Recevoir une nouvelle observation | `src/streaming/producer.py` |
| 6 | Traiter l'observation et mettre à jour les résultats | `src/streaming/consumer.py` et page « Temps réel » |
| 7 | Générer une alerte si le trafic prévu est élevé | Consommateur et page « Temps réel » |

## Règles importantes

- La prédiction porte toujours sur **l'heure qui suit** l'observation.
- Les niveaux décrivent un **volume** de véhicules, pas une vitesse ni une densité mesurée.
- Une alerte est créée quand la classe prédite est `Heavy`.
- Sans les volumes des dernières 24 heures, le système ne prédit pas : il note `missing_history`.

## Hors du projet

Vrais capteurs routiers, autres routes, prévisions à plusieurs heures, Kafka.
