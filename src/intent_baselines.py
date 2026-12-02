import os

# le modèle d'embeddings se télécharge dans le projet (D:), pas sur C:
os.environ["HF_HOME"] = os.path.abspath("models/hf")

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

Path("results").mkdir(exist_ok=True)

ph = pd.read_csv("data/phrases.csv", encoding="utf-8-sig", keep_default_na=False)
dur = pd.read_csv("data/phrases_test_difficile.csv", encoding="utf-8-sig", keep_default_na=False)

# même découpage pour toutes les méthodes (70 % entraînement, 30 % test)
train, test = train_test_split(ph, test_size=0.3, random_state=42, stratify=ph["intention"])
split = pd.concat([train.assign(split="train"), test.assign(split="test")])[["id", "split"]]
split.to_csv("data/split_intentions.csv", index=False, encoding="utf-8-sig")
print("Entraînement :", len(train), "| Test :", len(test), "| Test difficile :", len(dur))

# ---------- Méthode 1 : règles à mots-clés (sans apprentissage) ----------
REGLES = [
    ("hors_perimetre", [r"douleur", r"mal à", r"grave", r"inquiet", r"urgence", r"médicament",
                        r"traitement", r"interpr", r"avis", r"réclamation", r"responsable",
                        r"humain", r"agent", r"\bnul\b", r"marre", r"n'importe quoi", r"inutile",
                        r"pain", r"serious", r"worr", r"emergency", r"medication", r"treatment",
                        r"opinion", r"complaint", r"manager", r"human", r"useless", r"terrible",
                        r"ridiculous", r"tired of", r"enough", r"real person"]),
    ("rdv_existant", [r"déjà (un|mon)", r"annuler", r"déplacer", r"décaler", r"reporter",
                      r"modifier", r"changer", r"confirm", r"mon rendez-vous", r"already have",
                      r"cancel", r"\bmove\b", r"reschedule", r"change", r"my appointment"]),
    ("dispo_medecin", [r"docteur", r"médecin", r"radiologue", r"doctor", r"radiologist"]),
    ("info_generale", [r"horaire", r"adresse", r"où se trouve", r"parking", r"document", r"cnam",
                       r"prescription", r"téléphone", r"récupérer", r"accessible",
                       r"carte bancaire", r"opening hours", r"located", r"phone", r"collect",
                       r"credit card"]),
    ("dispo_examen", [r"disponibilit", r"créneau", r"vous faites", r"possible", r"availability",
                      r"slot", r"do you perform", r"available"]),
    ("prise_rdv", [r"rendez-vous", r"réserver", r"passer", r"appointment", r"book", r"schedule",
                   r"need to get"]),
]


class Regles:
    def fit(self, textes, labels):
        return self

    def predict(self, textes):
        sorties = []
        for t in textes:
            t = t.lower()
            choix = "hors_perimetre"
            for classe, motifs in REGLES:
                if any(re.search(m, t) for m in motifs):
                    choix = classe
                    break
            sorties.append(choix)
        return sorties


# ---------- Méthode 2 : TF-IDF (lettres) + régression logistique ----------
class TfidfLR:
    def fit(self, textes, labels):
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True)
        X = self.vec.fit_transform(textes)
        self.clf = LogisticRegression(max_iter=3000, C=10).fit(X, labels)
        return self

    def predict(self, textes):
        return list(self.clf.predict(self.vec.transform(textes)))


# ---------- Méthode 3 : embeddings multilingues + régression logistique ----------
class EmbeddingsLR:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.enc = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    def _emb(self, textes):
        return self.enc.encode(list(textes), batch_size=32, show_progress_bar=False,
                               normalize_embeddings=True)

    def fit(self, textes, labels):
        self.clf = LogisticRegression(max_iter=3000, C=10).fit(self._emb(textes), labels)
        return self

    def predict(self, textes):
        return list(self.clf.predict(self._emb(textes)))


METHODES = {
    "regles": Regles,
    "tfidf_lr": TfidfLR,
    "embeddings_lr": EmbeddingsLR,
}
JEUX = {"test": test, "test_difficile": dur}

resume, details = [], []
for nom, classe in METHODES.items():
    print(f"\n=== {nom} ===")
    modele = classe().fit(train["texte"].tolist(), train["intention"].tolist())
    for nom_jeu, jeu in JEUX.items():
        debut = time.perf_counter()
        pred = modele.predict(jeu["texte"].tolist())
        ms = (time.perf_counter() - debut) * 1000 / len(jeu)
        vrai = jeu["intention"].tolist()
        acc = accuracy_score(vrai, pred)
        f1 = f1_score(vrai, pred, average="macro")
        resume.append({"methode": nom, "jeu": nom_jeu, "nb_phrases": len(jeu),
                       "accuracy": round(acc, 3), "f1_macro": round(f1, 3),
                       "temps_ms_par_phrase": round(ms, 1)})
        print(f"  {nom_jeu} : accuracy {acc:.3f} | F1 macro {f1:.3f}")
        for t, v, p, lg in zip(jeu["texte"], vrai, pred, jeu["langue"]):
            details.append({"methode": nom, "jeu": nom_jeu, "langue": lg, "texte": t,
                            "vrai": v, "predit": p, "ok": int(v == p)})

res = pd.DataFrame(resume)
det = pd.DataFrame(details)
res.to_csv("results/intent_baselines_resume.csv", index=False, encoding="utf-8-sig")
det.to_csv("results/intent_baselines_details.csv", index=False, encoding="utf-8-sig")

print("\n===== RÉSUMÉ =====")
print(res.to_string(index=False))

print("\n===== ERREURS SUR LE JEU DIFFICILE =====")
for nom in METHODES:
    err = det[(det["methode"] == nom) & (det["jeu"] == "test_difficile") & (det["ok"] == 0)]
    print(f"\n--- {nom} ({len(err)} erreurs sur {len(dur)}) ---")
    for r in err.head(6).itertuples():
        print(f"  vrai={r.vrai} | prédit={r.predit} | {r.texte[:80]}")