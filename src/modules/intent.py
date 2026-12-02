import json
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(RACINE / "models" / "hf"))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from modules.securite import contenu_medical

DOSSIER = RACINE / "models" / "intent_xlmr"
_etat = {}


def _charger():
    if _etat:
        return
    tok = AutoTokenizer.from_pretrained(DOSSIER)
    model = AutoModelForSequenceClassification.from_pretrained(DOSSIER)
    model.eval()
    classes = json.loads((DOSSIER / "classes.json").read_text(encoding="utf-8"))
    _etat.update(tok=tok, model=model, classes=classes)


def classer(texte, regles=True):
    """Retourne (intention, confiance). Intentions : prise_rdv, dispo_examen, dispo_medecin,
    info_generale, rdv_existant, hors_perimetre (transfert humain). Fonctionne en FR et en EN.

    regles=True : un mot-clé médical (modules/securite.py) force hors_perimetre avant le modèle.
    Attention : la confiance du modèle est toujours proche de 1 (surconfiance), ne pas s'en servir
    comme seuil de décision.
    """
    if regles and contenu_medical(texte):
        return "hors_perimetre", 1.0
    _charger()
    b = _etat["tok"]([texte], return_tensors="pt", truncation=True, max_length=64)
    with torch.no_grad():
        probas = torch.softmax(_etat["model"](**b).logits[0], dim=-1)
    i = int(probas.argmax())
    return _etat["classes"][i], round(float(probas[i]), 3)