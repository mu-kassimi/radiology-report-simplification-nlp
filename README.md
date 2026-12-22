# Vulgarisation Automatique de Comptes Rendus Radiologiques (NLP / BioLaySumm)

Application de **vulgarisation médicale** permettant de traduire automatiquement des comptes rendus radiologiques complexes (texte brut, fichiers PDF ou images scannées) en un langage clair et accessible aux patients, tout en garantissant des contrôles stricts de **fidélité clinique**.

---

## Architecture & Fonctionnalités clés

* **Modèle de génération (`BART-base`) :** Modèle encodeur-décodeur fine-tuné sur le corpus *BioLaySumm* (`lr=5e-5`, génération par *beam search* avec `num_beams=4` et blocage des répétitions `no_repeat_ngram_size=3`).
* **Pipeline multimodal sans état (*Stateless*) :**
  * **Extraction PDF :** Lecture directe en mémoire vive (`io.BytesIO`) via `PyPDF`.
  * **Extraction Image (OCR) :** Reconnaissance optique de caractères via `EasyOCR` (`en`).
  * **Confidentialité (RGPD / HIPAA) :** Aucun fichier ni compte rendu patient n'est écrit sur disque ou conservé en base de données.
* **Garde-fous cliniques et détection hors domaine :**
  * **Filtre lexical métier :** Vérification de la présence d'au moins 2 termes radiologiques issus du lexique de référence (`jargon_candidates.csv`, 708 termes) afin de rejeter (`HTTP 400`) les documents hors domaine et prévenir les hallucinations.
  * **Contrôles de fidélité post-génération :** Alerte automatique (`requires_human_review`) en cas d'inversion ou d'omission de **latéralité** (`left` / `right`), de **négations** (`no`, `absent`, `negative`...) ou de **mesures numériques**.
  * **Score de lisibilité :** Calcul automatique du niveau **Flesch-Kincaid (FK Grade)** avant et après vulgarisation.
* **API REST & Interface Utilisateur :**
  * **Backend :** `FastAPI` exposant 4 endpoints (`/health`, `/simplify`, `/simplify/batch`, `/simplify/file`) avec documentation interactive Swagger UI (`/docs`).
  * **Frontend :** Interface web interactive développée sous `Streamlit`.

---

## Structure du Projet

```text
projet_radiologie_w6/
├── app/
│   ├── __init__.py
│   ├── api.py                   # Endpoints FastAPI et validation Pydantic
│   ├── pipeline.py              # Chargement BART, OCR/PDF en mémoire, filtre lexical & fidélité clinique
│   └── ui_streamlit.py          # Interface utilisateur interactive (texte, PDF, image)
├── artifacts/
│   ├── BART_base_lr_5e_5/       # Configuration, tokenizer et poids du modèle BART fine-tuné
│   │   ├── config.json
│   │   ├── generation_config.json
│   │   ├── tokenizer.json
│   │   ├── tokenizer_config.json
│   │   └── w5_config.json
│   └── jargon_candidates.csv    # Lexique de référence radiologique (708 termes)
├── tests/
│   └── test_pipeline_and_api.py # Suite de 6 tests automatisés (pytest)
├── requirements.txt             # Dépendances Python
└── README.md                    # Documentation du projet
