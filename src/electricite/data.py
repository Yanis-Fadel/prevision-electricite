"""Chargement de la consommation électrique horaire et création des variables (features).

Format interne : DataFrame indexé par un DatetimeIndex horaire, avec une colonne `load` (MW).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REAL_DATA_PATH = Path("data/PJME_hourly.csv")

# Décalages >= 24 h : à 23 h la veille on connaît toutes ces valeurs,
# donc le modèle peut prévoir les 24 heures du lendemain (prévision "J+1").
LAGS = [24, 48, 72, 168, 336]
FEATURES = (
    ["hour", "dayofweek", "month", "dayofyear", "is_weekend"]
    + [f"lag_{l}" for l in LAGS]
    + ["roll_mean_24", "roll_mean_168", "roll_max_24"]
)


def generate_synthetic(start: str = "2022-01-01", years: int = 3, seed: int = 7) -> pd.DataFrame:
    """Consommation horaire réaliste : saisonnalités journalière, hebdomadaire et annuelle,
    effet de la température (chauffage l'hiver, climatisation l'été), tendance et bruit."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=years * 365 * 24, freq="h")
    h, dow, doy = idx.hour.to_numpy(), idx.dayofweek.to_numpy(), idx.dayofyear.to_numpy()

    # Température simulée (°C) : cycle annuel + cycle journalier + météo persistante (AR(1))
    weather = np.zeros(len(idx))
    eps = rng.normal(0, 0.35, len(idx))
    for i in range(1, len(idx)):
        weather[i] = 0.995 * weather[i - 1] + eps[i]
    temp = 15 - 10 * np.cos(2 * np.pi * (doy - 15) / 365) - 4 * np.cos(2 * np.pi * (h - 3) / 24) + weather

    daily = 0.10 * np.sin(2 * np.pi * (h - 7) / 24) + 0.12 * np.exp(-((h - 19) ** 2) / 8) - 0.12 * ((h >= 0) & (h <= 5))
    weekly = np.where(dow >= 5, -0.10, 0.0)
    thermal = 0.020 * np.clip(16 - temp, 0, None) + 0.028 * np.clip(temp - 22, 0, None)
    trend = 0.015 * np.arange(len(idx)) / (365 * 24)
    load = 30000 * (1 + daily + weekly + thermal + trend) + rng.normal(0, 600, len(idx))
    return pd.DataFrame({"load": load.round(1), "temperature": temp.round(1)}, index=idx).rename_axis("datetime")


def load_data(path: str | Path | None = None, date_col: str = "Datetime", value_col: str = "PJME_MW",
              allow_synthetic: bool = True) -> tuple[pd.DataFrame, str]:
    """Charge un CSV (par défaut le fichier PJM de Kaggle) ou des données synthétiques."""
    path = Path(path) if path else REAL_DATA_PATH
    if path.exists():
        raw = pd.read_csv(path)
        for c in (date_col, value_col):
            if c not in raw.columns:
                raise ValueError(f"Colonne '{c}' absente de {path}. Colonnes : {list(raw.columns)}")
        df = (raw.assign(datetime=pd.to_datetime(raw[date_col]))
                 .rename(columns={value_col: "load"})[["datetime", "load"]])
        return regularize(df.set_index("datetime")), "real"
    if not allow_synthetic:
        raise FileNotFoundError(f"{path} introuvable. Voir data/README.md.")
    return generate_synthetic(), "synthetic"


def regularize(df: pd.DataFrame) -> pd.DataFrame:
    """Trie, supprime les doublons (changement d'heure) et comble les heures manquantes."""
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.asfreq("h")
    df["load"] = df["load"].interpolate(limit=6)
    return df.dropna(subset=["load"])


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute les variables calendaires, les décalages et les moyennes glissantes."""
    out = pd.DataFrame(index=df.index)
    out["load"] = df["load"]
    out["hour"] = df.index.hour
    out["dayofweek"] = df.index.dayofweek
    out["month"] = df.index.month
    out["dayofyear"] = df.index.dayofyear
    out["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    for lag in LAGS:
        out[f"lag_{lag}"] = df["load"].shift(lag)
    shifted = df["load"].shift(24)
    out["roll_mean_24"] = shifted.rolling(24).mean()
    out["roll_mean_168"] = shifted.rolling(168).mean()
    out["roll_max_24"] = shifted.rolling(24).max()
    return out
