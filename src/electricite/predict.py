"""Prévision des 24 prochaines heures à partir de l'historique."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .data import make_features

ROOT = Path(__file__).resolve().parents[2]


def load_model(path: Path = ROOT / "models" / "model.joblib") -> dict:
    return joblib.load(path)


def forecast_next_day(history: pd.DataFrame, bundle: dict | None = None) -> pd.Series:
    """Prévoit les 24 heures qui suivent la dernière heure de `history` (colonne `load`).

    Tous les décalages utilisés font au moins 24 h : les variables des 24 prochaines heures
    sont donc calculables avec l'historique seul.
    """
    bundle = bundle or load_model()
    history = history[["load"]].asfreq("h")
    if len(history) < 24 * 15:
        raise ValueError("Il faut au moins 15 jours d'historique horaire.")
    future_idx = pd.date_range(history.index[-1] + pd.Timedelta(hours=1), periods=24, freq="h")
    extended = pd.concat([history, pd.DataFrame({"load": float("nan")}, index=future_idx)])
    X = make_features(extended).loc[future_idx, bundle["features"]]
    return pd.Series(bundle["model"].predict(X), index=future_idx, name="forecast")
