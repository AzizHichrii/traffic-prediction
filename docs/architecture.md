# Architecture technique (étape 2)

## Schéma global

```mermaid
flowchart TD
    CSV["Dataset UCI (CSV)"] --> B["Bronze : données brutes"]
    B -->|"clean_data.py"| S["Silver : données propres"]
    S -->|"features.py"| G["Gold : variables et cible"]
    S --> EDA["Analyse exploratoire"]
    G --> R["Régression : volume"]
    G --> C["Classification : niveau"]
    R --> M[("Modèles sauvegardés")]
    C --> M
    S --> P["Producteur (simulation)"]
    P -->|"fichiers JSON"| SS["Structured Streaming"]
    M --> SS
    S -->|"24 h d'historique"| SS
    SS --> O["Prédictions et alertes (Parquet)"]
    EDA --> D["Dashboard Streamlit"]
    R --> D
    C --> D
    O --> D
```

GitHub affiche ce schéma directement. Dans VS Code, il faut une extension Mermaid.

## Couches

| Couche | Rôle | Code |
|---|---|---|
| Ingestion | Lire le CSV et vérifier le schéma | `src/ingestion/` |
| Stockage | Bronze, Silver, Gold en Parquet | `data/` |
| Traitement | Nettoyer et créer les variables | `src/preprocessing/` |
| Analyse | Statistiques, graphiques, qualité | `src/analysis/` |
| Machine Learning | Entraîner, comparer, valider | `src/prediction/`, `src/congestion/`, `src/validation/` |
| Streaming | Simuler, prédire, alerter | `src/streaming/` |
| Présentation | Afficher les résultats | `dashboard/` |
| Évaluation | Expérimentations et temps | `src/evaluation/` |
| Commun | Réglages, logs, pipelines | `src/config/`, `src/utils/` |

## Choix techniques

| Technologie | Pourquoi |
|---|---|
| PySpark / Spark SQL | Demandé par le projet ; le même code fonctionne sur un cluster |
| Parquet | Plus petit que le CSV, garde les types, lecture par colonne |
| Spark ML | Pipelines complets, réutilisables tels quels dans le streaming |
| Structured Streaming | Même API que Spark SQL, avec reprise après une panne |
| Fichiers JSON | Suffisants pour la simulation ; Kafka ajouterait un serveur à gérer |
| Streamlit et Plotly | Dashboard interactif écrit seulement en Python |
| pytest | Tests automatisés simples |

## Décisions importantes

- **Même code pour l'entraînement et le streaming.** `clean()` et `add_features()`
  servent dans les deux cas : les variables sont calculées de la même façon.
- **Historique du streaming.** À chaque micro-batch, le consommateur relit les
  24 heures précédentes pour calculer les lags.
- **Reprise après un arrêt.** Le checkpoint retient les fichiers traités, et
  chaque micro-batch écrit dans son propre dossier : rien n'est perdu ni doublé.
- **Découpage chronologique.** Entraînement sur les 70 % les plus anciens, puis
  15 % pour la validation et 15 % pour le test.
- **GBT non utilisé en classification.** `GBTClassifier` de Spark ne gère que
  deux classes ; il est remplacé par `DecisionTreeClassifier`.

## Modes d'exécution

| Mode | Commande |
|---|---|
| Historique complet | `python main.py history` |
| Streaming, terminal 1 | `python main.py stream` |
| Streaming, terminal 2 | `python main.py produce --limit 48` |
| Dashboard | `python main.py dashboard` |
| Tests | `python main.py test` |
| Expérimentations et temps | `python main.py evaluate` |
