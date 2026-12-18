# Rapport de qualité des données

Fichier généré par `python -m src.analysis.data_quality`.

## Résumé

| Contrôle | Bronze | Silver |
|---|---|---|
| Lignes | 48204 | 40575 |
| Lignes entièrement dupliquées | 17 | 0 |
| Heures répétées | 7629 | 0 |
| Valeurs nulles | 0 | 0 |
| Températures à 0 K | 10 | 0 |
| Pluie de 500 mm/h ou plus | 1 | 0 |

## Décisions de nettoyage

| Problème | Décision | Raison |
|---|---|---|
| Lignes identiques | Supprimées | Elles n'apportent aucune information |
| Même heure répétée | Une seule ligne gardée | Seule la météo change, le volume est le même |
| Température à 0 K | Remplacée par la dernière valeur valide | Physiquement impossible |
| Pluie de 9831 mm/h | Remplacée par la dernière valeur valide | Physiquement impossible |
| Jour férié noté seulement à minuit | Étendu à toute la journée | L'information concerne la journée entière |
| Valeurs extrêmes mais possibles | Gardées | Elles peuvent correspondre à des événements réels |

Limite : quand une heure a plusieurs météos, on garde la première par ordre
alphabétique. Les météos comme Snow ou Thunderstorm sont donc moins
représentées dans Silver que dans Bronze.

## Valeurs numériques avant nettoyage (Bronze)

| Variable | Min | Q1 | Médiane | Q3 | Max | Hors 1,5 x IQR |
|---|---|---|---|---|---|---|
| `temp` | 0 | 272.16 | 282.45 | 291.806 | 310.07 | 10 |
| `rain_1h` | 0 | 0 | 0 | 0 | 9831.3 | 3467 |
| `snow_1h` | 0 | 0 | 0 | 0 | 0.51 | 63 |
| `clouds_all` | 0 | 1 | 64 | 90 | 100 | 0 |
| `traffic_volume` | 0 | 1193 | 3380 | 4933 | 7280 | 0 |

## Valeurs numériques après nettoyage (Silver)

| Variable | Min | Q1 | Médiane | Q3 | Max | Hors 1,5 x IQR |
|---|---|---|---|---|---|---|
| `temp` | 243.39 | 271.84 | 282.86 | 292.28 | 310.07 | 0 |
| `rain_1h` | 0 | 0 | 0 | 0 | 55.63 | 2053 |
| `snow_1h` | 0 | 0 | 0 | 0 | 0.51 | 31 |
| `clouds_all` | 0 | 1 | 40 | 90 | 100 | 0 |
| `traffic_volume` | 0 | 1248.5 | 3427 | 4952 | 7280 | 0 |

Pour `rain_1h` et `snow_1h`, presque toutes les valeurs sont à 0 : chaque
heure de pluie ou de neige sort donc de l'intervalle, sans être une erreur.

![Boxplots](figures/00_boxplots_quality.png)

## Cohérence temporelle

- Période : du 2012-10-02 09:00:00 au 2018-09-30 23:00:00.
- Heures attendues : 52551. Heures présentes : 40575 (77.2%).
- Interruptions de plus d'une heure : 2588.
- Plus longue interruption : 308 jours, jusqu'au 2015-06-11 20:00:00.

Ces trous sont pris en compte : les variables historiques sont calculées sur
l'heure exacte, et une ligne sans historique complet est retirée de Gold.
