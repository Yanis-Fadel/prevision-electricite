"""Entraînement et évaluation des modèles de prévision de la consommation (J+1, horaire).

Usage :
    python -m electricite.train
    python -m electricite.train --data data/AEP_hourly.csv --value-col AEP_MW
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, load_data, make_features

SEED = 42
TEST_DAYS = 90
MODELS_DIR, REPORTS_DIR = Path("models"), Path("reports")


def mape(y, p) -> float:
    return float(np.mean(np.abs((y - p) / y)) * 100)


def scores(y, p) -> dict:
    return {"MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "MAPE_%": mape(np.asarray(y), np.asarray(p))}


def candidate_models() -> dict:
    return {
        "Régression Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, categorical_features=[0, 1, 2],
            random_state=SEED),
    }


def main(data_path=None, date_col="Datetime", value_col="PJME_MW") -> dict:
    raw, source = load_data(data_path, date_col, value_col)
    df = make_features(raw).dropna()
    print(f"Données : {source}, {len(df):,} heures du {df.index.min():%Y-%m-%d} au {df.index.max():%Y-%m-%d}")

    # Découpage TEMPOREL : on n'entraîne jamais sur le futur
    split = df.index.max() - pd.Timedelta(days=TEST_DAYS)
    train, test = df[df.index <= split], df[df.index > split]
    X_tr, y_tr, X_te, y_te = train[FEATURES], train["load"], test[FEATURES], test["load"]

    results = {"Référence naïve (même heure, semaine précédente)": scores(y_te, X_te["lag_168"])}
    cv = TimeSeriesSplit(n_splits=4, test_size=24 * 30)
    cv_mae = {}
    for name, model in candidate_models().items():
        cv_mae[name] = float(-cross_val_score(model, X_tr, y_tr, cv=cv, scoring="neg_mean_absolute_error").mean())
        model.fit(X_tr, y_tr)
        results[name] = scores(y_te, model.predict(X_te))
        print(f"  {name:22s} MAE CV = {cv_mae[name]:,.0f}  | test MAPE = {results[name]['MAPE_%']:.2f} %")
    print(f"  Référence naïve        test MAPE = {list(results.values())[0]['MAPE_%']:.2f} %")

    best = min(cv_mae, key=cv_mae.get)
    final = candidate_models()[best].fit(X_tr, y_tr)
    pred = pd.Series(final.predict(X_te), index=X_te.index)
    print(f"Meilleur modèle : {best}")

    MODELS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "figures").mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "model_name": best, "data_source": source},
                MODELS_DIR / "model.joblib")
    # Historique récent sauvegardé pour l'application (pas besoin du gros CSV en ligne)
    raw[["load"]].iloc[-24 * 120:].to_csv(REPORTS_DIR / "recent_history.csv")
    pd.DataFrame({"actual": y_te, "forecast": pred}).to_csv(REPORTS_DIR / "test_forecast.csv")

    metrics = {"data_source": source, "n_hours": int(len(df)), "test_days": TEST_DAYS,
               "cv_mae": cv_mae, "best_model": best, "test": results}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    _figures(raw, y_te, pred, results)
    return metrics


def _figures(raw, y_te, pred, results):
    fd, c1, c2 = REPORTS_DIR / "figures", "#2a6f97", "#e76f51"

    fig, ax = plt.subplots(figsize=(9, 3.5))
    raw["load"].resample("D").mean().plot(ax=ax, color=c1, lw=1)
    ax.set_title("Consommation moyenne journalière"); ax.set_ylabel("MW"); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(fd / "historique.png", dpi=150); plt.close(fig)

    week = y_te.index[-24 * 7:]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(week, y_te.loc[week], color=c1, lw=2, label="Réel")
    ax.plot(week, pred.loc[week], color=c2, lw=2, ls="--", label="Prévision")
    ax.set_title("Prévision J+1 sur la dernière semaine du jeu de test"); ax.set_ylabel("MW"); ax.legend()
    fig.tight_layout(); fig.savefig(fd / "prevision_semaine.png", dpi=150); plt.close(fig)

    err = (pred - y_te).abs().groupby(y_te.index.hour).mean()
    fig, ax = plt.subplots(figsize=(7, 3.5))
    err.plot.bar(ax=ax, color=c1)
    ax.set_title("Erreur absolue moyenne selon l'heure"); ax.set_xlabel("Heure"); ax.set_ylabel("MW")
    fig.tight_layout(); fig.savefig(fd / "erreur_par_heure.png", dpi=150); plt.close(fig)

    names = list(results)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh([n.replace(" (même heure, semaine précédente)", "\n(semaine précédente)") for n in names],
            [results[n]["MAPE_%"] for n in names], color=[ "#999", c1, c2][: len(names)])
    ax.set_xlabel("MAPE sur le jeu de test (%) — plus bas = meilleur"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(fd / "comparaison_modeles.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data"); p.add_argument("--date-col", default="Datetime"); p.add_argument("--value-col", default="PJME_MW")
    a = p.parse_args()
    main(a.data, a.date_col, a.value_col)
