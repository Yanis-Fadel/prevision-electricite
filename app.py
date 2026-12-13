"""Tableau de bord Streamlit : prévision de la consommation électrique.

Lancer en local :  streamlit run app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from electricite.predict import forecast_next_day, load_model  # noqa: E402

st.set_page_config(page_title="Prévision électrique", page_icon="⚡", layout="wide")
st.title("⚡ Prévision de la consommation électrique (J+1)")


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_csv(name):
    return pd.read_csv(ROOT / "reports" / name, index_col=0, parse_dates=True)


bundle = get_model()
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
if bundle["data_source"] == "synthetic":
    st.info("Démonstration sur données synthétiques. Réentraînez sur un vrai historique (voir README).")

tab1, tab2, tab3 = st.tabs(["🔮 Prévision de demain", "📊 Performance du modèle", "📤 Vos données"])

with tab1:
    history = get_csv("recent_history.csv")
    fc = forecast_next_day(history, bundle)
    c1, c2, c3 = st.columns(3)
    c1.metric("Pic prévu", f"{fc.max():,.0f} MW", f"à {fc.idxmax():%H:%M}")
    c2.metric("Creux prévu", f"{fc.min():,.0f} MW", f"à {fc.idxmin():%H:%M}", delta_color="off")
    c3.metric("Énergie totale prévue", f"{fc.sum() / 1000:,.0f} GWh")
    show = pd.concat([history["load"].iloc[-24 * 7:].rename("Historique"), fc.rename("Prévision")], axis=1)
    st.line_chart(show, y_label="MW")
    st.download_button("Télécharger la prévision (CSV)", fc.to_csv().encode(), "prevision_j1.csv")

with tab2:
    st.write(f"Modèle retenu : **{metrics['best_model']}**, évalué sur les **{metrics['test_days']} derniers jours** "
             "(jamais vus pendant l'entraînement).")
    st.dataframe(pd.DataFrame(metrics["test"]).T.style.format("{:,.2f}"), width="stretch")
    test = get_csv("test_forecast.csv")
    day = st.date_input("Choisir un jour du jeu de test", test.index[-1].date(),
                        min_value=test.index[0].date(), max_value=test.index[-1].date())
    st.line_chart(test.loc[str(day)].rename(columns={"actual": "Réel", "forecast": "Prévision"}), y_label="MW")
    st.image(str(ROOT / "reports" / "figures" / "erreur_par_heure.png"))

with tab3:
    st.write("Envoyez un CSV horaire avec une colonne date et une colonne consommation (au moins 15 jours).")
    up = st.file_uploader("Fichier CSV", type="csv")
    if up:
        raw = pd.read_csv(up)
        dcol = st.selectbox("Colonne date", raw.columns)
        vcol = st.selectbox("Colonne consommation", [c for c in raw.columns if c != dcol])
        h = raw.assign(datetime=pd.to_datetime(raw[dcol])).set_index("datetime").rename(columns={vcol: "load"})
        h = h[~h.index.duplicated()].sort_index()[["load"]].asfreq("h").interpolate(limit=6)
        try:
            st.line_chart(forecast_next_day(h, bundle), y_label="MW")
            st.caption("Le modèle a été entraîné sur un autre réseau : réentraînez-le sur vos données pour plus de précision.")
        except ValueError as e:
            st.error(str(e))
