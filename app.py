from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from simulation import SimulationResult, run_simulation


def make_update_plot(result: SimulationResult):
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    honest = result.clients[result.clients["role"] == "Honest"]
    sybils = result.clients[result.clients["role"] != "Honest"]

    ax.scatter(honest["update_x"], honest["update_y"], s=95, marker="o", label="Clients honnêtes")
    ax.scatter(sybils["update_x"], sybils["update_y"], s=115, marker="X", label="Identités Sybil")

    for _, row in result.clients.iterrows():
        ax.annotate(row["client_id"], (row["update_x"], row["update_y"]), xytext=(6, 5), textcoords="offset points", fontsize=8)

    raw = result.raw_aggregate
    defended = result.defended_aggregate
    ax.scatter([raw[0]], [raw[1]], marker="*", s=250, label="Agrégat sans filtre", zorder=5)
    ax.scatter([defended[0]], [defended[1]], marker="D", s=90, label="Agrégat après filtre", zorder=6)
    ax.axhline(0, linewidth=0.7, alpha=0.5)
    ax.axvline(0, linewidth=0.7, alpha=0.5)
    ax.set_xlabel("Δ poids w₁ — progression utile (toy model)")
    ax.set_ylabel("Δ poids w₂ — influence de l'attaque (toy model)")
    ax.set_title("Mises à jour envoyées au serveur")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def make_similarity_chart(result: SimulationResult):
    frame = result.clients.sort_values("max_similarity", ascending=True)
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    labels = frame["client_id"].tolist()
    values = frame["max_similarity"].to_numpy(dtype=float)
    bar_colors = ["#d9534f" if bool(v) else "#4c9f70" for v in frame["detected_as_suspicious"]]
    ax.barh(labels, values, color=bar_colors, alpha=0.9)
    ax.axvline(result.threshold, color="#333333", linestyle="--", linewidth=1.5, label=f"Seuil = {result.threshold:.4f}")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Similarité cosinus maximale avec un autre client")
    ax.set_title("Détection des contributions coordonnées")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def show_vector_card(label: str, vector: np.ndarray):
    st.markdown(f"**{label}**")
    left, right = st.columns(2)
    left.metric("Δ w₁", f"{vector[0]:+.3f}")
    right.metric("Δ w₂", f"{vector[1]:+.3f}")


# -----------------------------------------------------------------------------
# Streamlit interface
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="Federated Learning — Sybil Defense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .main .block-container {padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1280px;}
      .hero {padding: 1.15rem 1.35rem; border-radius: 14px; background: linear-gradient(110deg, #202a44, #34466b); color: white; margin-bottom: 1rem;}
      .hero h1 {font-size: 1.8rem; margin: 0 0 .35rem 0; color: white;}
      .hero p {margin: 0; color: #e6eaf2;}
      .step {padding: .8rem 1rem; border: 1px solid rgba(128,128,128,.25); border-radius: 10px; min-height: 95px;}
      .step strong {display:block; margin-bottom:.35rem;}
      .small-note {font-size:.88rem; opacity:.85;}
      div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.20); padding: .8rem; border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>🛡️ Federated Learning & Sybil Defense</h1>
      <p>Simulation interactive d'une ronde FedAvg : contributions honnêtes, identités Sybil, détection et rejet des mises à jour suspectes.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("⚙️ Paramètres de la simulation")
    with st.form("simulation_controls"):
        honest_count = st.slider("Clients honnêtes", min_value=3, max_value=12, value=6)
        sybil_count = st.slider("Identités Sybil contrôlées par l'attaquant", min_value=2, max_value=8, value=3)
        attack_strength = st.slider("Intensité de l'attaque", min_value=0.5, max_value=5.0, value=2.8, step=0.1)
        threshold = st.slider("Seuil de similarité cosinus", min_value=0.90, max_value=0.9999, value=0.995, step=0.001, format="%.4f")
        method = st.selectbox(
            "Méthode d'agrégation",
            ["FedAvg (moyenne pondérée)", "Median (médiane)", "Trimmed Mean (moyenne tronquée)"],
        )
        trim_percent = 20
        if method == "Trimmed Mean (moyenne tronquée)":
            trim_percent = st.slider("Pourcentage retiré à chaque extrémité", 5, 30, 20, 5)
        defense_enabled = st.checkbox("Activer le filtre Sybil", value=True)
        seed = st.number_input("Graine aléatoire (résultat reproductible)", min_value=1, max_value=99999, value=42, step=1)
        run_clicked = st.form_submit_button("▶ Lancer la ronde", use_container_width=True)

    st.divider()
    st.caption("Conseil : commence avec 6 clients honnêtes, 3 identités Sybil et FedAvg. Compare ensuite avec le filtre désactivé.")

current_settings = {
    "honest_count": honest_count,
    "sybil_count": sybil_count,
    "attack_strength": attack_strength,
    "threshold": threshold,
    "method": method,
    "trim_percent": trim_percent,
    "defense_enabled": defense_enabled,
    "seed": int(seed),
}

if run_clicked or "simulation_result" not in st.session_state:
    st.session_state["simulation_result"] = run_simulation(**current_settings)
    st.session_state["simulation_settings"] = current_settings

result: SimulationResult = st.session_state["simulation_result"]

st.caption(
    f"Dernière ronde exécutée : {result.honest_count} clients honnêtes + {result.sybil_count} identités Sybil · "
    f"Agrégation : {result.method} · Filtre : {'activé' if result.defense_enabled else 'désactivé'}"
)

st.markdown("### Déroulement de la ronde")
steps = st.columns(4)
step_info = [
    ("1 · Distribution", "Le serveur partage le modèle global avec les clients sélectionnés."),
    ("2 · Entraînement local", "Chaque client calcule une mise à jour avec ses données locales."),
    ("3 · Contrôle Sybil", "Le serveur compare les directions des mises à jour pour repérer les identités coordonnées."),
    ("4 · Agrégation", "Les contributions acceptées sont agrégées pour produire le nouveau modèle global."),
]
for column, (heading, description) in zip(steps, step_info):
    with column:
        st.markdown(f'<div class="step"><strong>{heading}</strong><span class="small-note">{description}</span></div>', unsafe_allow_html=True)

st.markdown("### Résultat de la défense")
if result.defense_enabled:
    if result.rejected_ids:
        st.error("Mise(s) à jour rejetée(s) : " + ", ".join(result.rejected_ids))
    else:
        st.success("Aucune mise à jour n'a dépassé le seuil de similarité. Toutes les contributions sont acceptées.")
else:
    st.warning("Le filtre Sybil est désactivé : toutes les mises à jour sont envoyées à l'agrégateur, même celles signalées comme similaires.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Participants", len(result.clients))
col2.metric("Contributions acceptées", len(result.accepted_ids))
col3.metric("Contributions rejetées", len(result.rejected_ids))
col4.metric("Seuil du détecteur", f"{result.threshold:.4f}")

st.markdown("### Impact sur le modèle global")
left, right = st.columns(2)
with left:
    show_vector_card("Agrégation sans filtre", result.raw_aggregate)
with right:
    show_vector_card("Agrégation après décision du serveur", result.defended_aggregate)

before_y = float(result.raw_aggregate[1])
after_y = float(result.defended_aggregate[1])
if abs(before_y) > 1e-9:
    reduction = (before_y - after_y) / abs(before_y) * 100.0
    delta_text = f"{reduction:+.1f}% par rapport à l'agrégation sans filtre"
else:
    reduction = 0.0
    delta_text = "référence proche de zéro"
st.metric("Influence sur l'axe d'attaque (Δ w₂)", f"{after_y:+.3f}", delta=delta_text, delta_color="normal")

plot_col, similarity_col = st.columns([1.25, 1])
with plot_col:
    st.pyplot(make_update_plot(result), use_container_width=True)
with similarity_col:
    st.pyplot(make_similarity_chart(result), use_container_width=True)

st.markdown("### Décision de l'agrégateur")
view = result.clients.copy()
view["max_similarity"] = view["max_similarity"].map(lambda value: f"{value:.4f}")
view = view.rename(
    columns={
        "client_id": "Participant",
        "role": "Rôle simulé",
        "update_x": "Δ w₁",
        "update_y": "Δ w₂",
        "max_similarity": "Similarité max.",
        "detected_as_suspicious": "Signalé par le détecteur",
        "server_decision": "Décision du serveur",
    }
)
view["Δ w₁"] = view["Δ w₁"].map(lambda value: f"{value:+.3f}")
view["Δ w₂"] = view["Δ w₂"].map(lambda value: f"{value:+.3f}")
st.dataframe(
    view[["Participant", "Rôle simulé", "Δ w₁", "Δ w₂", "Similarité max.", "Signalé par le détecteur", "Décision du serveur"]],
    use_container_width=True,
    hide_index=True,
)
st.caption("Le rôle honnête/Sybil est connu uniquement parce qu'il s'agit d'une simulation. Dans un vrai système, le serveur ne connaît pas directement l'identité de l'attaquant.")

with st.expander("Comprendre la méthode de détection"):
    st.markdown(
        """
        Le prototype calcule la **similarité cosinus** entre les vecteurs de mise à jour de chaque paire de clients. Si une paire dépasse le seuil choisi, les deux identités sont signalées. Lorsque le filtre est activé, leurs contributions sont exclues avant l'agrégation.

        C'est une **simplification pédagogique inspirée de FoolsGold** : FoolsGold compare les historiques de gradients des clients et ajuste leurs poids de contribution. Cette maquette utilise une seule ronde et un seuil dur afin de rendre le rejet visuellement compréhensible ; elle n'est donc pas une implémentation fidèle ou certifiée de FoolsGold.
        """
    )

with st.expander("Limites de la maquette"):
    st.markdown(
        """
        - Les mises à jour sont représentées par deux paramètres fictifs, pas par les poids d'un véritable réseau neuronal.
        - Les identités Sybil simulées envoient volontairement des mises à jour très similaires ; un attaquant adaptatif peut essayer de les rendre différentes.
        - Des clients honnêtes peuvent aussi produire des mises à jour similaires. Un seuil mal choisi peut donc créer des faux positifs.
        - L'authentification, la confidentialité différentielle et l'agrégation sécurisée ne sont pas implémentées dans cette démonstration.
        """
    )

st.markdown("---")
st.caption("Maquette conceptuelle pour l'exposé : Apprentissage Fédéré & Défense Sybil · Simulation locale, aucune donnée réelle n'est envoyée.")
