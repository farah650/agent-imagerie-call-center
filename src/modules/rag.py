import os
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(RACINE / "models" / "hf"))

try:
    import faiss
except ImportError:          # DLL bloquée par Windows : repli en NumPy
    from modules import faiss_np as faiss
import pandas as pd

SEUIL = 0.842   # seuil de refus trouvé à l'étape 8 pour multilingual-e5-small
_etat = {}


def _charger():
    if _etat:
        return
    from sentence_transformers import SentenceTransformer
    faq = pd.read_csv(RACINE / "data" / "faq.csv", encoding="utf-8-sig", keep_default_na=False)
    modele = SentenceTransformer("intfloat/multilingual-e5-small")
    docs = ["passage: " + q + " " + r for q, r in zip(faq["question"], faq["reponse"])]
    D = modele.encode(docs, normalize_embeddings=True, show_progress_bar=False).astype("float32")
    index = faiss.IndexFlatIP(D.shape[1])
    index.add(D)
    _etat.update(faq=faq, modele=modele, index=index)


def chercher(question, langue):
    """Retourne (réponse de la FAQ ou None, score). None si le score est sous le seuil."""
    _charger()
    faq = _etat["faq"]
    Q = _etat["modele"].encode(["query: " + question], normalize_embeddings=True,
                               show_progress_bar=False).astype("float32")
    scores, indices = _etat["index"].search(Q, len(faq))
    for score, i in zip(scores[0], indices[0]):
        if faq.iloc[i]["langue"] == langue:
            return (faq.iloc[i]["reponse"] if score >= SEUIL else None), float(score)
    return None, 0.0