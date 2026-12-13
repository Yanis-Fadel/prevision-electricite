# Données

Par défaut, le projet utilise le fichier **PJME_hourly.csv** du dataset Kaggle
*Hourly Energy Consumption* : consommation horaire (en MW) du réseau PJM Est (États-Unis), de 2002 à 2018.

## Télécharger

1. https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption puis **Download**
2. Dézippez et copiez uniquement `PJME_hourly.csv` dans ce dossier : `data/PJME_hourly.csv`
3. `PYTHONPATH=src python -m electricite.train`

## Utiliser un autre fichier

N'importe quel CSV horaire avec une colonne date et une colonne consommation fonctionne :

```bash
PYTHONPATH=src python -m electricite.train --data data/mon_fichier.csv --date-col date --value-col conso
```

Autres sources possibles : ENTSO-E Transparency Platform (Europe, dont l'Espagne et la France),
Open Power System Data, ou les données d'un gestionnaire de réseau national.

Sans fichier, le script génère 3 ans de données **synthétiques** réalistes (saisonnalités et effet de la
température), uniquement pour tester le pipeline.
