import json
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(RACINE / "models" / "hf"))

import torch

DOSSIER = RACINE / "models"
FICHIER = DOSSIER / "frustration_mlp.pt"
FICHIER_SEUIL = DOSSIER / "frustration_seuil.json"
_etat = {}


class MLP(torch.nn.Module):
    def __init__(self, dim=384):
        super().__init__()
        self.reseau = torch.nn.Sequential(torch.nn.Linear(dim, 128), torch.nn.ReLU(),
                                          torch.nn.Dropout(0.3), torch.nn.Linear(128, 1))

    def forward(self, x):
        return self.reseau(x).squeeze(-1)


def embeddings(textes):
    if "enc" not in _etat:
        from sentence_transformers import SentenceTransformer
        _etat["enc"] = SentenceTransformer("intfloat/multilingual-e5-small")
    return _etat["enc"].encode(["query: " + t for t in textes], normalize_embeddings=True,
                               show_progress_bar=False).astype("float32")


def _charger():
    if "mlp" not in _etat:
        mlp = MLP()
        mlp.load_state_dict(torch.load(FICHIER, map_location="cpu"))
        mlp.eval()
        _etat["mlp"] = mlp
        _etat["seuil"] = json.loads(FICHIER_SEUIL.read_text(encoding="utf-8"))["seuil"]


def score(texte):
    _charger()
    with torch.no_grad():
        return float(torch.sigmoid(_etat["mlp"](torch.tensor(embeddings([texte]))))[0])


def est_frustre(texte):
    return score(texte) >= _etat["seuil"]