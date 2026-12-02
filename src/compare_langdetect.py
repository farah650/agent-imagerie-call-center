import os

# le modèle XLM-RoBERTa se télécharge dans le projet (D:), pas sur C:
os.environ["HF_HOME"] = os.path.abspath("models/hf")

import time
from pathlib import Path

import numpy as np
import pandas as pd

Path("results").mkdir(exist_ok=True)


def jeu_phrases():
    ph = pd.read_csv("data/phrases.csv", encoding="utf-8-sig", keep_default_na=False)
    return ph[["texte", "langue"]].copy()


def jeu_transcriptions():
    d = pd.read_csv("results/stt_details_noisy.csv", encoding="utf-8-sig", keep_default_na=False)
    d = d[d["transcription"].str.strip() != ""]
    d = d.rename(columns={"transcription": "texte"})
    return d[["texte", "langue"]].copy()


def det_langdetect():
    from langdetect import DetectorFactory, detect_langs
    DetectorFactory.seed = 0

    def f(texte):
        try:
            probas = {x.lang: x.prob for x in detect_langs(texte)}
        except Exception:
            return "autre", 0.0
        fr, en = probas.get("fr", 0.0), probas.get("en", 0.0)
        if fr == 0 and en == 0:
            return "autre", 0.0
        return ("fr", fr) if fr >= en else ("en", en)

    return f


def det_langid():
    from langid.langid import LanguageIdentifier, model
    ident = LanguageIdentifier.from_modelstring(model, norm_probs=True)
    ident.set_languages(["fr", "en"])

    def f(texte):
        lang, p = ident.classify(texte)
        return lang, float(p)

    return f


def det_xlmr():
    from transformers import pipeline
    clf = pipeline("text-classification",
                   model="papluca/xlm-roberta-base-language-detection",
                   top_k=None, device=-1)

    def f(texte):
        out = clf(texte, truncation=True, max_length=128)
        if out and isinstance(out[0], list):
            out = out[0]
        s = {d["label"]: d["score"] for d in out}
        fr, en = s.get("fr", 0.0), s.get("en", 0.0)
        return ("fr", fr) if fr >= en else ("en", en)

    return f


DETECTEURS = {
    "langdetect": det_langdetect,
    "langid": det_langid,
    "xlm-roberta": det_xlmr,
}
JEUX = {"phrases": jeu_phrases(), "transcriptions": jeu_transcriptions()}

details, resume = [], []
for nom, fabrique in DETECTEURS.items():
    print(f"\n=== {nom} ===")
    f = fabrique()
    for nom_jeu, jeu in JEUX.items():
        lignes = []
        for r in jeu.itertuples():
            debut = time.perf_counter()
            pred, conf = f(r.texte)
            duree = (time.perf_counter() - debut) * 1000
            lignes.append({
                "detecteur": nom, "jeu": nom_jeu, "texte": r.texte,
                "langue_vraie": r.langue, "langue_predite": pred,
                "confiance": round(conf, 3), "ok": int(pred == r.langue),
                "temps_ms": round(duree, 1),
            })
        d = pd.DataFrame(lignes)
        details.append(d)
        resume.append({
            "detecteur": nom, "jeu": nom_jeu, "nb_textes": len(d),
            "accuracy": round(d["ok"].mean(), 3),
            "acc_fr": round(d[d["langue_vraie"] == "fr"]["ok"].mean(), 3),
            "acc_en": round(d[d["langue_vraie"] == "en"]["ok"].mean(), 3),
            "temps_ms_moyen": round(d["temps_ms"].mean(), 1),
        })
        print(f"  {nom_jeu} : accuracy {resume[-1]['accuracy']}")

det_all = pd.concat(details, ignore_index=True)
res = pd.DataFrame(resume)
det_all.to_csv("results/langdetect_details.csv", index=False, encoding="utf-8-sig")
res.to_csv("results/langdetect_resume.csv", index=False, encoding="utf-8-sig")

print("\n===== RÉSUMÉ =====")
print(res.to_string(index=False))

print("\n===== QUELQUES ERREURS (jeu transcriptions) =====")
err = det_all[(det_all["jeu"] == "transcriptions") & (det_all["ok"] == 0)]
for nom in DETECTEURS:
    sous = err[err["detecteur"] == nom].head(5)
    print(f"\n--- {nom} ({len(err[err['detecteur'] == nom])} erreurs au total) ---")
    for r in sous.itertuples():
        print(f"  vrai={r.langue_vraie} prédit={r.langue_predite} | {r.texte[:90]}")