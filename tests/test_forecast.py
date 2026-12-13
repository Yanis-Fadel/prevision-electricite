import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from electricite.data import FEATURES, generate_synthetic, make_features, regularize  # noqa: E402
from electricite.predict import forecast_next_day  # noqa: E402


def test_synthetic_is_hourly_and_positive():
    df = generate_synthetic(years=1)
    assert pd.infer_freq(df.index[:100]) in ("h", "H")
    assert (df["load"] > 0).all()


def test_features_do_not_leak_the_future():
    """La valeur à l'instant t ne doit pas influencer les variables de t (seulement t+24 et après)."""
    df = generate_synthetic(years=1)
    f1 = make_features(df)
    df2 = df.copy()
    t = df.index[5000]
    df2.loc[t, "load"] = 1e9
    f2 = make_features(df2)
    pd.testing.assert_series_equal(f1.loc[t, FEATURES], f2.loc[t, FEATURES])
    assert f2.loc[t + pd.Timedelta(hours=24), "lag_24"] == 1e9


def test_regularize_fills_gaps_and_duplicates():
    idx = pd.date_range("2024-01-01", periods=10, freq="h")
    df = pd.DataFrame({"load": np.arange(10.0)}, index=idx).drop(idx[4])
    df = pd.concat([df, df.iloc[[0]]])
    out = regularize(df)
    assert len(out) == 10 and out.loc[idx[4], "load"] == 4.0


def test_forecast_next_day_shape_and_scale():
    hist = pd.read_csv(ROOT / "reports" / "recent_history.csv", index_col=0, parse_dates=True)
    fc = forecast_next_day(hist)
    assert len(fc) == 24
    assert fc.index[0] == hist.index[-1] + pd.Timedelta(hours=1)
    assert 0.5 < fc.mean() / hist["load"].iloc[-168:].mean() < 1.5
