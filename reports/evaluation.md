# Rapport d'évaluation (étapes 11 et 18)

Fichier généré par `python main.py evaluate`.

## 1. Modèles retenus

### Régression : Random Forest

|  | MAE | RMSE | R² |
|---|---|---|---|
| Référence naïve (test) | 591,251 | 817,13 | 0,83 |
| Modèle retenu (test) | 149,65 | 224,65 | 0,987 |

La référence naïve suppose que l'heure suivante sera identique à l'heure actuelle.

|  | Heures | MAE | MAE en % du volume | Biais |
|---|---|---|---|---|
| Tout le test | 5147 | 149,6 | 4,4 | 2,2 |
| Heures de pointe | 923 | 209,6 | 3,7 | 28,8 |
| Autres heures | 4224 | 136,5 | 4,7 | -3,7 |

Un biais positif veut dire que le modèle prédit un peu trop bas en moyenne.

### Classification : Random Forest

|  | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Classe majoritaire (test) | 0,314 | 0,098 | 0,314 | 0,15 |
| Modèle retenu (test) | 0,943 | 0,943 | 0,943 | 0,943 |

| Classe | Precision | Recall | F1 |
|---|---|---|---|
| Low | 0,97 | 0,969 | 0,969 |
| Moderate | 0,906 | 0,913 | 0,91 |
| Heavy | 0,951 | 0,947 | 0,949 |

|  | Prédit Low | Prédit Moderate | Prédit Heavy |
|---|---|---|---|
| Réel Low | 1554 | 49 | 1 |
| Réel Moderate | 48 | 1473 | 93 |
| Réel Heavy | 0 | 103 | 1826 |

## 2. Validation des deux modèles ensemble

| Scénario | Heures | MAE | Classes correctes | Modèles d'accord |
|---|---|---|---|---|
| Tout le test | 5147 | 149,6 | 0,943 | 0,983 |
| Nuit (0 h à 3 h) | 835 | 40,2 | 1,0 | 1,0 |
| Heures de pointe | 923 | 209,6 | 0,949 | 0,984 |
| Pluie, neige, orage | 688 | 147,9 | 0,958 | 0,978 |
| Jours fériés | 91 | 166,2 | 0,956 | 0,967 |

Les modèles se contredisent dans 86 cas entre classes voisines,
et dans 0 cas entre Low et Heavy.

## 3. Expérimentations

### E1 - Régression sans et avec l'historique (test)

|  | MAE | RMSE | R² |
|---|---|---|---|
| Sans historique | 262,469 | 386,73 | 0,962 |
| Avec historique | 149,65 | 224,65 | 0,987 |

L'historique du trafic réduit l'erreur moyenne de 43%.

### E2 - Modèles de régression (validation)

| Modèle | MAE | RMSE | R² |
|---|---|---|---|
| Référence naïve | 589,755 | 817,018 | 0,83 |
| Linear Regression | 395,594 | 542,903 | 0,925 |
| Random Forest | 163,249 | 250,024 | 0,984 |
| GBT | 172,547 | 265,2 | 0,982 |

### E3 - Classification sans et avec l'historique (test)

|  | Accuracy | Precision | Recall | F1 | Recall Heavy |
|---|---|---|---|---|---|
| Sans historique | 0,888 | 0,89 | 0,888 | 0,889 | 0,905 |
| Avec historique | 0,943 | 0,943 | 0,943 | 0,943 | 0,947 |

![Effet de l'historique](figures/15_experiments_history.png)

### E4 - Modèles de classification (validation)

| Modèle | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Référence naïve | 0,318 | 0,101 | 0,318 | 0,154 |
| Logistic Regression | 0,813 | 0,812 | 0,813 | 0,812 |
| Decision Tree | 0,93 | 0,929 | 0,93 | 0,93 |
| Random Forest | 0,94 | 0,94 | 0,94 | 0,94 |

`GBTClassifier` de Spark ne gère que deux classes : il est remplacé par Decision Tree.

### E5 - Streaming selon la vitesse d'envoi

|  | Événements | Micro-batches | Latence moyenne (s) | Latence max (s) | Débit (événements/s) | Mémoire max (Mo) | Invalides | Erreurs |
|---|---|---|---|---|---|---|---|---|
| 1 envoi toutes les 0,2 s | 60 | 2 | 17,23 | 22,66 | 2,27 | 2522 | 0 | 0 |
| 1 envoi par seconde | 60 | 8 | 12,65 | 19,46 | 0,83 | 2915 | 0 | 0 |
| 1 envoi toutes les 2 s | 30 | 7 | 14,31 | 20,69 | 0,42 | 2911 | 0 | 0 |
| 1000 envois d'un coup | 1000 | 20 | 105,36 | 193,33 | 5,17 | 5081 | 0 | 0 |

![Latence](figures/16_streaming_latency.png)

Le premier micro-batch est le plus lent, car Spark se met en route : c'est lui qui
explique la latence maximale. Ensuite, la latence vient du délai de 5 secondes entre
deux micro-batches et du temps de calcul. Pour les envois espacés, le débit est limité
par le producteur, pas par Spark.

La mémoire est une valeur approximative : quand Java lance un petit programme, il peut
être compté deux fois pendant un instant.

### E6 - Temps de traitement

| Étape | Secondes |
|---|---|
| Lire le CSV | 2,62 |
| CSV vers Bronze | 1,46 |
| Nettoyage vers Silver | 3,87 |
| Variables vers Gold | 4,51 |
| Écriture de Silver seule | 0,25 |

| Couche | Taille Parquet (Mo) |
|---|---|
| bronze | 0,55 |
| silver | 0,49 |
| gold | 0,97 |

Démarrage du dashboard : 0,8 s.
La première mesure (« Lire le CSV ») comprend aussi la mise en route de Spark.

## 4. Conditions de mesure

Temps mesurés sur : Linux 6.18.44-fc-v2836, 2 cœurs, 8,4 Go de mémoire.
Les temps changent d'un ordinateur à l'autre ; les scores des modèles, non.

## 5. Limites

- Une seule route et un seul capteur : le modèle ne s'applique pas à une autre route.
- Le dataset a un trou de 307 jours (2014-2015) et d'autres interruptions plus courtes.
- Le « temps réel » est une simulation à partir de données historiques.
- Les niveaux de congestion viennent du volume, pas de la vitesse des véhicules.
- Après une interruption des données, il faut 24 heures avant de prédire à nouveau.
