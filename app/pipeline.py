import json
import re
import time
import io
import csv
from pypdf import PdfReader
from pathlib import Path
from typing import Dict, Any, List

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Expressions régulières alignées sur le protocole d'évaluation Semaine 5
WORD_RE = re.compile(r"[a-z0-9]+")
LEFT_RE = re.compile(r"\bleft\b", re.I)
RIGHT_RE = re.compile(r"\bright\b", re.I)
NEG_SRC_RE = re.compile(r"\b(no|not|without|nor|none|never|absence|absent|negative)\b", re.I)
NEG_PRED_RE = re.compile(r"\b(no|not|without|nor|none|never|nothing|absent|absence|negative|free of|\w+n['’]t)\b", re.I)
DATE_RE = re.compile(r"\b(\d{1,2})[ /\-](\d{1,2})[ /\-](\d{2,4})\b")
BASE_MEDICAL_TERMS = {
    "lung", "lungs", "chest", "heart", "cardiopulmonary", "pleural", "effusion",
    "nodule", "opacity", "opacities", "consolidation", "atelectasis", "pneumonia",
    "pneumothorax", "cardiomegaly", "radiograph", "x-ray", "ct", "mri", "lobe",
    "thoracic", "cardiac", "aorta", "spine", "rib", "ribs", "diaphragm", "hilar",
    "pulmonary", "infiltrate", "edema", "fibrosis", "emphysema", "normal", "unremarkable"
}

def load_medical_lexicon(csv_path: Path) -> set[str]:
    terms = set(BASE_MEDICAL_TERMS)
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if row:
                    w = row[0].strip().lower()
                    if len(w) >= 4:  # ignore les petits mots ambigus ("a", "de", "en", "la"...)
                        terms.add(w)
    return terms

MEDICAL_LEXICON = load_medical_lexicon(
    Path(__file__).resolve().parent.parent / "artifacts" / "jargon_candidates.csv"
)

MEDICAL_DISCLAIMER = (
    "Avertissement : Cette simplification est générée automatiquement à titre informatif. "
    "Elle ne remplace en aucun cas l'interprétation ni l'avis d'un médecin."
)


def clean_light(text: str) -> str:
    """Prétraitement identique à la colonne src_light (Semaine 3)."""
    text = str(text).replace("\r\n", " ").replace("\n", " ").strip()
    return re.sub(r"\s+", " ", text)


def _syllables(w: str) -> int:
    w = re.sub(r"[^a-z]", "", w.lower())
    if not w:
        return 0
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and n > 1:
        n -= 1
    return max(1, n)


def compute_fk_grade(text: str) -> float:
    sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    words = WORD_RE.findall(text.lower())
    if not sents or not words:
        return 0.0
    grade = 0.39 * (len(words) / len(sents)) + 11.8 * (sum(_syllables(x) for x in words) / len(words)) - 15.59
    return round(float(grade), 2)


def run_fidelity_checks(src: str, pred: str) -> Dict[str, Any]:
    """Vérifie la conservation de la latéralité, des négations et des nombres (Semaine 5, sec. 6.2)."""
    alerts: List[str] = []

    # 1. Latéralité
    sl, sr = bool(LEFT_RE.search(src)), bool(RIGHT_RE.search(src))
    if sl != sr:
        pl, pr = bool(LEFT_RE.search(pred)), bool(RIGHT_RE.search(pred))
        lat_ok = (pl and not pr) if sl else (pr and not pl)
        if not lat_ok:
            alerts.append("Divergence de latéralité (gauche/droite) détectée.")

    # 2. Négations
    if NEG_SRC_RE.search(src) and not NEG_PRED_RE.search(pred):
        alerts.append("Négation présente dans le rapport original possiblement omise.")

    # 3. Nombres hors dates
    s_nodate, p_nodate = DATE_RE.sub(" ", src), DATE_RE.sub(" ", pred)
    ns_src = {str(int(x)) for x in re.findall(r"\d+", s_nodate)}
    ns_pred = {str(int(x)) for x in re.findall(r"\d+", p_nodate)}
    missing_nums = sorted(ns_src - ns_pred)
    if missing_nums:
        alerts.append(f"Valeurs numériques manquantes dans la sortie : {', '.join(missing_nums)}.")

    # 4. Vérification domaine minimal (heuristique)
    if len(WORD_RE.findall(src)) < 3:
        alerts.append("Texte source très court : résultat potentiellement peu fiable.")

    return {
        "requires_human_review": len(alerts) > 0,
        "alerts": alerts,
    }


class RadiologySimplificationPipeline:
    def __init__(self, model_dir: str = "artifacts/BART_base_lr_5e_5"):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(f"Dossier modèle introuvable : {self.model_dir}")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg_path = self.model_dir / "w5_config.json"
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

        self.prefix = self.cfg.get("prefix", "")
        self.decoding = self.cfg.get("decoding", {"num_beams": 4, "no_repeat_ngram_size": 3})

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_dir).to(self.device)
        self.model.eval()

    def validate_input(self, text: str) -> str:
        if not isinstance(text, str):
            raise ValueError("L'entrée doit être une chaîne de caractères.")
        cleaned = clean_light(text)
        if not cleaned:
            raise ValueError("Le compte rendu fourni est vide.")
        if len(cleaned) > 4000:
            raise ValueError("Le texte dépasse la limite maximale autorisée (4000 caractères).")
        if not re.search(r"[a-zA-Z]{2,}", cleaned):
            raise ValueError("Le texte ne contient pas de contenu linguistique valide.")
        src_words = set(WORD_RE.findall(cleaned.lower()))
        if len(src_words & MEDICAL_LEXICON) < 2:
            raise ValueError("Document hors domaine : ce fichier ne semble pas être un compte rendu radiologique en anglais.")
        return cleaned

    @torch.no_grad()
    def simplify(self, raw_text: str, block_trigrams: bool = True) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cleaned_src = self.validate_input(raw_text)

        prompt = self.prefix + cleaned_src
        enc = self.tokenizer(
            prompt,
            truncation=True,
            max_length=192,
            return_tensors="pt",
        ).to(self.device)

        no_repeat = 3 if block_trigrams else int(self.decoding.get("no_repeat_ngram_size", 0))
        num_beams = int(self.decoding.get("num_beams", 4))

        gen_ids = self.model.generate(
            **enc,
            max_new_tokens=192,
            num_beams=num_beams,
            no_repeat_ngram_size=no_repeat,
            do_sample=False,
            early_stopping=True,
        )
        simplified = self.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        fidelity = run_fidelity_checks(cleaned_src, simplified)
        fk_src = compute_fk_grade(cleaned_src)
        fk_pred = compute_fk_grade(simplified)

        return {
            "source_cleaned": cleaned_src,
            "simplified_report": simplified,
            "metrics": {
                "fk_grade_source": fk_src,
                "fk_grade_simplified": fk_pred,
                "latency_ms": latency_ms,
                "model_name": self.cfg.get("base_model", "facebook/bart-base"),
                "device": self.device,
            },
            "fidelity": fidelity,
            "disclaimer": MEDICAL_DISCLAIMER,
        }

# Chargement paresseux d'EasyOCR (uniquement si l'utilisateur envoie une image)
_OCR_READER = None

def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(pages_text).strip()
    if not text:
        raise ValueError("Aucun texte extractible trouvé dans ce PDF (s'il s'agit d'un scan, importez-le en image).")
    return text

def extract_text_from_image(file_bytes: bytes) -> str:
    global _OCR_READER
    if _OCR_READER is None:
        import easyocr
        _OCR_READER = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    results = _OCR_READER.readtext(file_bytes, detail=0)
    text = " ".join(results).strip()
    if not text:
        raise ValueError("Aucun texte lisible n'a pu être détecté sur cette image.")
    return text