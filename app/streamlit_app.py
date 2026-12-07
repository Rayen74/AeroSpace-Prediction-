import sys
from pathlib import Path

# Ajout de la racine du projet au PYTHONPATH pour importer src.*
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

import json
import pickle
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from src.config import DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, ALL_COLS, USEFUL_SENSORS, RUL_CAP
from src.transformer import TimeSeriesTransformer

# Configuration de la page
st.set_page_config(
    page_title="Aerospace Predictive Maintenance — Transformer RUL",
    page_icon="✈️",
    layout="wide"
)


@st.cache_resource
def load_model_and_scaler():
    """Charge le Custom Transformer entraîné, sa config et le MinMaxScaler."""
    with open(MODELS_DIR / "best_transformer_config.json", "r") as f:
        cfg = json.load(f)

    with open(DATA_PROCESSED_DIR / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TimeSeriesTransformer(
        input_dim=len(USEFUL_SENSORS),
        d_model=cfg["d_model"],
        n_heads=4,
        d_ff=cfg["d_model"] * 4,
        num_layers=cfg["num_layers"],
        dropout=0.1,
        pooling="mean"
    ).to(device)
    model.load_state_dict(torch.load(MODELS_DIR / "best_transformer.pth", map_location=device))
    model.eval()
    return model, scaler, cfg, device


@st.cache_data
def load_test_data():
    """Charge les données brutes de test FD001 et les vrais RUL."""
    df_test = pd.read_csv(DATA_RAW_DIR / "test_FD001.txt", sep=r"\s+", header=None, names=ALL_COLS)
    df_rul = pd.read_csv(DATA_RAW_DIR / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL"])
    return df_test, df_rul


# ==========================================
# INTERFACE UTILISATEUR STREAMLIT
# ==========================================
st.title("✈️ Maintenance Prédictive Aérospatiale — Custom Time-Series Transformer")
st.markdown(
    "Surveillance de l'état de santé des turboréacteurs (**NASA CMAPSS FD001**) et estimation de la "
    "**durée de vie utile restante (RUL)** via une architecture Transformer codée *from scratch* en PyTorch."
)

model, scaler, cfg, device = load_model_and_scaler()
df_test_raw, df_rul = load_test_data()
window_size = cfg["window_size"]

# Barre latérale (Contrôles)
st.sidebar.header("⚙️ Paramètres de Surveillance")
selected_unit = st.sidebar.selectbox(
    "Sélectionner un turboréacteur (Test ID 1 → 100) :",
    options=list(range(1, 101)),
    index=33  # Moteur #34 (critique) sélectionné par défaut pour démonstration
)

critical_threshold = st.sidebar.slider(
    "Seuil d'alerte critique (cycles) :",
    min_value=10,
    max_value=60,
    value=30,
    step=5
)

warning_threshold = critical_threshold + 25

st.sidebar.markdown("---")
st.sidebar.subheader("🧠 Architecture du Modèle")
st.sidebar.write(f"- **Type :** Encoder-Only Transformer")
st.sidebar.write(f"- **Fenêtre ($L$) :** {window_size} cycles")
st.sidebar.write(f"- **Dimension ($d_{{model}}$) :** {cfg['d_model']}")
st.sidebar.write(f"- **Blocs Encodeurs ($N$) :** {cfg['num_layers']} (4 têtes)")

# Préparation des données du moteur sélectionné
df_unit = df_test_raw[df_test_raw["unit_id"] == selected_unit].copy()
scaled_sensors = scaler.transform(df_unit[USEFUL_SENSORS])

if len(scaled_sensors) < window_size:
    pad_len = window_size - len(scaled_sensors)
    pad = np.repeat(scaled_sensors[0:1], pad_len, axis=0)
    window = np.vstack([pad, scaled_sensors])
else:
    window = scaled_sensors[-window_size:]

input_tensor = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(device)

with torch.no_grad():
    pred_rul, attn_maps = model(input_tensor, return_attention=True)
    pred_rul = float(pred_rul.item())

true_rul = float(min(df_rul.iloc[selected_unit - 1]["RUL"], RUL_CAP))
error_cycles = pred_rul - true_rul

# ==========================================
# BANNIÈRE D'ALERTE & INDICATEURS CLÉS (KPI)
# ==========================================
if pred_rul <= critical_threshold:
    st.error(
        f"🚨 **ALERTE MAINTENANCE CRITIQUE — Moteur #{selected_unit}** : "
        f"RUL estimé à **{pred_rul:.1f} cycles** (inférieur au seuil de {critical_threshold} cycles). "
        "Immobilisation et inspection immédiate requises."
    )
elif pred_rul <= warning_threshold:
    st.warning(
        f"⚠️ **VIGILANCE PRÉVENTIVE — Moteur #{selected_unit}** : "
        f"RUL estimé à **{pred_rul:.1f} cycles**. Planifier une révision lors de la prochaine escale."
    )
else:
    st.success(
        f"✅ **ÉTAT NOMINAL — Moteur #{selected_unit}** : "
        f"RUL estimé à **{pred_rul:.1f} cycles**. Aucune dégradation critique détectée."
    )

col1, col2, col3, col4 = st.columns(4)
col1.metric("Cycles de vol effectués", f"{len(df_unit)} cycles")
col2.metric("RUL Prédit (Transformer)", f"{pred_rul:.1f} cycles")
col3.metric("RUL Réel (NASA Ground Truth)", f"{true_rul:.1f} cycles")
col4.metric("Écart de prédiction", f"{error_cycles:+.1f} cycles")

# Jauge de santé globale (0 à 125 cycles)
health_pct = max(0.0, min(1.0, pred_rul / float(RUL_CAP)))
st.write(f"**Indice de santé résiduelle du réacteur :** `{health_pct * 100:.1f}%`")
st.progress(health_pct)

st.markdown("---")

# ==========================================
# VISUALISATIONS : CAPTEURS & ATTENTION MAP
# ==========================================
left_col, right_col = st.columns([1.3, 1.0])

with left_col:
    st.subheader(f"📈 Évolution des Capteurs Physiques — Moteur #{selected_unit}")
    selected_sensors = st.multiselect(
        "Capteurs critiques à afficher (valeurs brutes) :",
        options=USEFUL_SENSORS,
        default=["sensor_4", "sensor_11", "sensor_12"]
    )

    if selected_sensors:
        fig_s, axes = plt.subplots(len(selected_sensors), 1, figsize=(8, 2.6 * len(selected_sensors)), sharex=True)
        if len(selected_sensors) == 1:
            axes = [axes]

        for ax, s_name in zip(axes, selected_sensors):
            ax.plot(df_unit["time_cycles"], df_unit[s_name], color="#1f77b4", linewidth=1.8)
            # Surligner la fenêtre des 30 derniers cycles analysée par le Transformer
            start_win = max(1, len(df_unit) - window_size + 1)
            ax.axvspan(start_win, len(df_unit), color="orange", alpha=0.2, label="Fenêtre analysée (L=30)")
            ax.set_ylabel(s_name)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="upper left", fontsize=8)

        axes[-1].set_xlabel("Cycle de vol")
        plt.tight_layout()
        st.pyplot(fig_s)

with right_col:
    st.subheader("🔍 Interprétabilité : Carte d'Attention")
    st.caption("Poids moyens de la Self-Attention (dernière couche encodeur) sur les 30 derniers cycles :")

    attn_matrix = attn_maps[-1][0].mean(dim=0).cpu().numpy()  # (30, 30)
    fig_a, ax_a = plt.subplots(figsize=(6, 5.2))
    sns.heatmap(attn_matrix, ax=ax_a, cmap="magma")
    ax_a.set_xlabel("Cycles passés (Key : t-29 → t)")
    ax_a.set_ylabel("Cycles requêtes (Query : t-29 → t)")
    ax_a.set_title(f"Self-Attention Heatmap — Moteur #{selected_unit}")
    plt.tight_layout()
    st.pyplot(fig_a)