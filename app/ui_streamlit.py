import html
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Simplificateur de Comptes Rendus Radiologiques", page_icon="🩻", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
.stApp textarea, .stApp button { font-family: 'IBM Plex Sans', sans-serif; }

.block-container { max-width: 1150px; padding-top: 3.5rem; }

/* Bandeau inspiré d'un négatoscope */
.hero { background: radial-gradient(ellipse at 85% 0%, #1D4E66, #0B1826 70%);
        border-radius: 18px; padding: 2.2rem 2.4rem; border-bottom: 4px solid #8FD3E8; }
.hero h1 { color: #FFFFFF; font-size: 2.1rem; line-height: 1.2; margin: 0; padding: 0; }
.hero p { color: #BFDCE8; margin: .6rem 0 0; font-size: 1.05rem; }

.notice { background: #FFF7E6; border-left: 4px solid #D99200; border-radius: 6px;
          padding: .8rem 1rem; margin: .4rem 0 .8rem; color: #5C4100; }

/* Panneaux et champs */
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
[data-testid="stTextArea"] textarea { background: #F7FAFB; line-height: 1.6; }
[data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div { border: 1px solid #C9D6DE; border-radius: 10px; }

.stButton button { width: 100%; border-radius: 10px; padding: .7rem 1rem; font-weight: 600; }

.result { background: #FFFFFF; border: 1px solid #C9E3EA; border-left: 5px solid #0B7285;
          border-radius: 12px; padding: 1.2rem 1.4rem; font-size: 1.12rem; line-height: 1.75; }
.empty { border: 2px dashed #C9D6DE; border-radius: 12px; padding: 4rem 1.5rem;
         text-align: center; color: #5B7083; }

[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #DCE5EA;
                           border-radius: 10px; padding: .7rem .9rem; }
</style>
<div class="hero">
  <h1>Simplification de comptes rendus de radiologie</h1>
  <p>Comprenez votre compte rendu avec des mots de tous les jours.</p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    '<div class="notice"><b>Avertissement médical :</b> cet outil traduit le vocabulaire radiologique '
    "en langage courant à titre informatif. Il ne remplace pas la consultation d'un médecin.</div>",
    unsafe_allow_html=True,
)

EXAMPLES = {
    "Exemple 1 — Épanchement pleural droit": (
        "Right basal opacity compatible with newly appeared pleural effusion. "
        "Cardiomegaly is present. No pneumothorax."
    ),
    "Exemple 2 — Pneumonie bilatérale": (
        "Bilateral pulmonary consolidations in the middle and lower lung fields and in the right lung base, "
        "in the context of COVID-19 pneumonia."
    ),
    "Exemple 3 — Voie centrale": (
        "Right jugular central line with the distal end in the superior vena cava. "
        "Inspiratory study with questionable small bilateral pleural effusions."
    ),
}

left, right = st.columns(2, gap="large")

with left:
    with st.container(border=True):
        st.subheader("Votre compte rendu")
        choice = st.selectbox("Choisir un exemple de test ou saisir votre propre texte :",
                              ["Saisie libre"] + list(EXAMPLES.keys()))
        default_txt = "" if choice == "Saisie libre" else EXAMPLES[choice]
        report_input = st.text_area("Compte rendu radiologique (en anglais) :", value=default_txt,
                                    height=220, placeholder="Collez ici le texte en anglais…")
        block_rep = st.toggle("Bloquer les répétitions de tri-grammes (recommandé en production)", value=True)
        submitted = st.button("Simplifier le compte rendu", type="primary")

with right:
    st.subheader("Version simplifiée pour le patient")

    if not submitted:
        st.markdown('<div class="empty">Le texte simplifié apparaîtra ici.<br>'
                    'Saisissez un compte rendu ou choisissez un exemple.</div>', unsafe_allow_html=True)
    elif not report_input.strip():
        st.warning("Veuillez saisir un compte rendu avant de lancer l'analyse.")
    else:
        with st.spinner("Génération et vérification clinique en cours..."):
            try:
                resp = requests.post(
                    f"{API_URL}/simplify",
                    json={"text": report_input, "block_trigrams": block_rep},
                    timeout=30,
                )
                if resp.status_code != 200:
                    st.error(f"Erreur ({resp.status_code}) : {resp.json().get('detail', resp.text)}")
                else:
                    data = resp.json()
                    safe_text = html.escape(data["simplified_report"]).replace("\n", "<br>")
                    st.markdown(f'<div class="result">{safe_text}</div>', unsafe_allow_html=True)

                    fid = data["fidelity"]
                    if fid["requires_human_review"]:
                        alerts = "\n".join(f"- {a}" for a in fid["alerts"])
                        st.error(f"**Vérification humaine recommandée :**\n\n{alerts}")
                    else:
                        st.success("Contrôles automatiques (latéralité, négations, nombres) : OK.")

                    m = data["metrics"]
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Lisibilité source (FK)", m["fk_grade_source"])
                    c2.metric("Lisibilité simplifiée (FK)", m["fk_grade_simplified"])
                    c3.metric("Latence", f"{m['latency_ms']} ms")
            except requests.exceptions.RequestException as e:
                st.error(f"Impossible de joindre l'API FastAPI ({API_URL}) : {e}")
uploaded_file = st.file_uploader(
    "Ou importer un compte rendu (PDF ou Image PNG/JPG) :",
    type=["pdf", "png", "jpg", "jpeg"],
)

if uploaded_file is not None and st.button("Simplifier le fichier importé", type="primary"):
    with st.spinner("Extraction du texte et simplification en cours..."):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        resp = requests.post(
            f"{API_URL}/simplify/file",
            files=files,
            data={"block_trigrams": str(block_rep).lower()},
            timeout=60,
        )
        if resp.status_code == 200:
            data = resp.json()
            with st.expander("Texte extrait du document"):
                st.write(data["source_cleaned"])
            st.subheader("Version simplifiée pour le patient")
            st.success(data["simplified_report"])
            fid = data["fidelity"]
            if fid["requires_human_review"]:
                for alert in fid["alerts"]:
                    st.warning(f"Vérification humaine recommandée : {alert}")
            else:
                st.caption("Contrôles automatiques (latéralité, négations, nombres) : OK.")

            m = data["metrics"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Lisibilité source (FK)", m["fk_grade_source"])
            c2.metric("Lisibilité simplifiée (FK)", m["fk_grade_simplified"])
            c3.metric("Latence", f"{m['latency_ms']} ms")
            # (Vous pouvez réutiliser ici le même affichage des alertes et métriques FK)
        else:
            st.error(f"Erreur ({resp.status_code}) : {resp.json().get('detail', resp.text)}")                