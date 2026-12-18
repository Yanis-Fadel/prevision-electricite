# ⚡ Prévision de la consommation électrique (J+1)

[![Tests](https://github.com/Yanis-Fadel/prevision-electricite/actions/workflows/ci.yml/badge.svg)](https://github.com/Yanis-Fadel/prevision-electricite/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/python-3.13-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-app-red) ![Licence](https://img.shields.io/badge/licence-MIT-green)

Modèle qui prévoit, **heure par heure, la consommation électrique du lendemain**, avec un tableau de bord
web (Streamlit) qui affiche la prévision, la performance du modèle et accepte vos propres données.

![Prévision vs réel](reports/figures/prevision_semaine.png)

## Pourquoi ce projet ?

Un gestionnaire de réseau doit équilibrer à chaque instant production et consommation. Une meilleure
prévision évite de démarrer des centrales thermiques de secours (coûteuses et polluantes) et facilite
l'intégration du solaire et de l'éolien.

## Méthode

1. **Préparation** : série horaire régulière (doublons du changement d'heure supprimés, trous comblés).
2. **Variables** :
   - calendrier : heure, jour de la semaine, mois, jour de l'année, week-end ;
   - historique : consommation 24 h, 48 h, 72 h, 1 semaine et 2 semaines avant ;
   - moyennes et maximum glissants.

   Tous les décalages font **au moins 24 h**, ce qui rend la prévision du lendemain réellement possible
   (pas de fuite d'information du futur, vérifiée par un test automatique).
3. **Modèles comparés** : une référence naïve (même heure la semaine précédente), une régression Ridge
   et du Gradient Boosting (`HistGradientBoostingRegressor`).
4. **Validation temporelle** : `TimeSeriesSplit` pour choisir le modèle, puis évaluation sur les
   **90 derniers jours**, jamais vus.

## Résultats (jeu de test : 90 derniers jours, mai à août 2018)

Entraînement sur les **données réelles PJM Est** (145 000 heures, 2002-2018).

| Modèle | MAE (MW) | MAPE |
|---|---|---|
| Référence naïve (même heure, semaine précédente) | 4 187 | 12,08 % |
| Régression Ridge | 2 513 | 7,59 % |
| **Gradient Boosting** | **2 374** | **7,15 %** |

Le modèle réduit l'erreur de **43 %** par rapport à la référence naïve. La période de test est un été :
les vagues de chaleur (climatisation) créent l'essentiel de l'erreur restante. Ajouter la température
prévue est l'amélioration la plus prometteuse.

## Structure

```
├── app.py                        # Tableau de bord Streamlit
├── src/electricite/
│   ├── data.py                   # Chargement, nettoyage, variables, données synthétiques
│   ├── train.py                  # Entraînement, validation temporelle, figures
│   └── predict.py                # Prévision des 24 prochaines heures
├── tests/                        # Tests (dont absence de fuite du futur)
├── models/model.joblib
└── reports/                      # Métriques, figures, historique récent pour l'app
```

## Installation et utilisation

```bash
git clone https://github.com/Yanis-Fadel/prevision-electricite.git
cd prevision-electricite
python -m venv .venv && source .venv/bin/activate     # Windows : .venv\Scripts\activate
pip install -r requirements.txt
PYTHONPATH=src python -m electricite.train            # Windows PowerShell : $env:PYTHONPATH="src"; python -m electricite.train
python -m pytest -q
streamlit run app.py
```

## Déploiement

Sur [Streamlit Community Cloud](https://streamlit.io/cloud) : **New app**, ce dépôt, `main`, `app.py`.
L'application n'a pas besoin du gros CSV : elle utilise `reports/recent_history.csv` (120 derniers jours).

## Pistes d'amélioration

Ajouter la température prévue (API météo Open-Meteo), les jours fériés, ou tester des modèles
probabilistes (intervalles de prévision par régression quantile).

## Technologies

Python · pandas · NumPy · scikit-learn · matplotlib · Streamlit · pytest · GitHub Actions

## Auteur

**Yanis Fadel** · [GitHub](https://github.com/Yanis-Fadel)

## Licence

MIT. Données PJM Interconnection via Kaggle (R. Mulla).
