import os

# les modèles se téléchargent dans le projet (D:), pas sur C:
os.environ["HF_HOME"] = os.path.abspath("models/hf")

import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          MarianMTModel, MarianTokenizer, get_linear_schedule_with_warmup)
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

VOIES = sys.argv[1].split(",") if len(sys.argv) > 1 else ["B_direct", "A_traduit"]
EPOQUES = 10
Path("results").mkdir(exist_ok=True)

# ---------- Données ----------
ph = pd.read_csv("data/phrases.csv", encoding="utf-8-sig", keep_default_na=False)
dur = pd.read_csv("data/phrases_test_difficile.csv", encoding="utf-8-sig", keep_default_na=False)
sp = pd.read_csv("data/split_intentions.csv", encoding="utf-8-sig", keep_default_na=False)
train = ph[ph["id"].isin(sp[sp["split"] == "train"]["id"])].reset_index(drop=True)
test = ph[ph["id"].isin(sp[sp["split"] == "test"]["id"])].reset_index(drop=True)
classes = sorted(ph["intention"].unique())
print("Classes :", classes)
print("Entraînement :", len(train), "| Test :", len(test), "| Test difficile :", len(dur))


# ---------- Traduction FR -> EN (Marian + normalisation de « radio ») ----------
def normaliser_fr(texte):
    return re.sub(r"\bradio\b", "radiographie", texte, flags=re.IGNORECASE)


def charger_traducteur():
    nom = "Helsinki-NLP/opus-mt-fr-en"
    tok = MarianTokenizer.from_pretrained(nom)
    mod = MarianMTModel.from_pretrained(nom)

    def f(t):
        b = tok([normaliser_fr(t)], return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            out = mod.generate(**b, num_beams=4, max_new_tokens=128)
        return tok.decode(out[0], skip_special_tokens=True)

    return f


CACHE_CSV = "data/traductions_fr_en.csv"
cache = {}
if Path(CACHE_CSV).exists():
    c = pd.read_csv(CACHE_CSV, encoding="utf-8-sig", keep_default_na=False)
    cache = dict(zip(c["fr"], c["en"]))


def traduire_df(df, f_tr):
    sorties = []
    for t, lg in zip(df["texte"], df["langue"]):
        if lg == "fr":
            if t not in cache:
                cache[t] = f_tr(t)
            sorties.append(cache[t])
        else:
            sorties.append(t)
    pd.DataFrame({"fr": list(cache.keys()), "en": list(cache.values())}).to_csv(
        CACHE_CSV, index=False, encoding="utf-8-sig")
    return sorties


# ---------- Entraînement et prédiction XLM-RoBERTa ----------
def entrainer(textes, labels, epoques=EPOQUES, lr=3e-5, bs=8):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
    model = AutoModelForSequenceClassification.from_pretrained("xlm-roberta-base",
                                                               num_labels=len(classes))
    # on gèle la table des mots (la partie la plus lourde) : plus rapide, moins de mémoire
    for p in model.roberta.embeddings.word_embeddings.parameters():
        p.requires_grad = False

    y = np.array([classes.index(l) for l in labels])
    comptes = np.bincount(y, minlength=len(classes))
    poids = torch.tensor(len(y) / (len(classes) * comptes), dtype=torch.float)
    perte = torch.nn.CrossEntropyLoss(weight=poids)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    etapes = epoques * int(np.ceil(len(y) / bs))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * etapes), etapes)
    rng = np.random.default_rng(42)

    model.train()
    for ep in range(epoques):
        ordre = rng.permutation(len(y))
        total = 0.0
        for i in range(0, len(y), bs):
            idx = ordre[i:i + bs]
            b = tok([textes[j] for j in idx], return_tensors="pt", padding=True,
                    truncation=True, max_length=64)
            logits = model(**b).logits
            l = perte(logits, torch.tensor(y[idx]))
            l.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            total += l.item() * len(idx)
        print(f"   époque {ep + 1}/{epoques} | perte {total / len(y):.3f}")
    model.eval()
    return tok, model


def predire(tok, model, textes, bs=16):
    preds = []
    with torch.no_grad():
        for i in range(0, len(textes), bs):
            b = tok(textes[i:i + bs], return_tensors="pt", padding=True,
                    truncation=True, max_length=64)
            preds += model(**b).logits.argmax(-1).tolist()
    return [classes[p] for p in preds]


# ---------- Expériences ----------
resume, details = [], []
f_tr = None
for voie in VOIES:
    print(f"\n=== XLM-RoBERTa, voie {voie} ===")
    traduire = voie == "A_traduit"
    t_trad_ms = None

    if traduire:
        if f_tr is None:
            f_tr = charger_traducteur()
        # temps de traduction mesuré sur les phrases françaises du jeu difficile
        fr_dur = dur[dur["langue"] == "fr"]["texte"].tolist()
        debut = time.perf_counter()
        for t in fr_dur:
            f_tr(t)
        t_trad_ms = (time.perf_counter() - debut) * 1000 / len(fr_dur)
        print(f"   temps de traduction moyen : {t_trad_ms:.0f} ms par phrase française")
        x_train = traduire_df(train, f_tr)
    else:
        x_train = train["texte"].tolist()

    tok, model = entrainer(x_train, train["intention"].tolist())

    for nom_jeu, jeu in [("test", test), ("test_difficile", dur)]:
        x = traduire_df(jeu, f_tr) if traduire else jeu["texte"].tolist()
        debut = time.perf_counter()
        pred = predire(tok, model, x)
        ms = (time.perf_counter() - debut) * 1000 / len(jeu)
        vrai = jeu["intention"].tolist()
        acc = accuracy_score(vrai, pred)
        f1 = f1_score(vrai, pred, average="macro")
        resume.append({
            "methode": f"xlmr_{voie}", "jeu": nom_jeu, "nb_phrases": len(jeu),
            "accuracy": round(acc, 3), "f1_macro": round(f1, 3),
            "temps_ms_par_phrase": round(ms, 1),
            "temps_traduction_ms": round(t_trad_ms, 0) if t_trad_ms else 0,
        })
        print(f"   {nom_jeu} : accuracy {acc:.3f} | F1 macro {f1:.3f}")
        for t, v, p, lg in zip(jeu["texte"], vrai, pred, jeu["langue"]):
            details.append({"methode": f"xlmr_{voie}", "jeu": nom_jeu, "langue": lg,
                            "texte": t, "vrai": v, "predit": p, "ok": int(v == p)})
    del model, tok

res = pd.DataFrame(resume)
det = pd.DataFrame(details)
res.to_csv("results/intent_xlmr_resume.csv", index=False, encoding="utf-8-sig")
det.to_csv("results/intent_xlmr_details.csv", index=False, encoding="utf-8-sig")

print("\n===== RÉSUMÉ XLM-RoBERTa =====")
print(res.to_string(index=False))

# ---------- Comparaison globale avec les méthodes simples (étape 6.1) ----------
if Path("results/intent_baselines_resume.csv").exists():
    base = pd.read_csv("results/intent_baselines_resume.csv", encoding="utf-8-sig")
    base["temps_traduction_ms"] = 0
    glob = pd.concat([base, res], ignore_index=True)
    glob = glob.sort_values(["jeu", "accuracy"], ascending=[True, False])
    glob.to_csv("results/intent_comparaison.csv", index=False, encoding="utf-8-sig")
    print("\n===== COMPARAISON GLOBALE (toutes les méthodes) =====")
    print(glob.to_string(index=False))

print("\n===== ERREURS SUR LE JEU DIFFICILE =====")
for voie in VOIES:
    nom = f"xlmr_{voie}"
    err = det[(det["methode"] == nom) & (det["jeu"] == "test_difficile") & (det["ok"] == 0)]
    print(f"\n--- {nom} ({len(err)} erreurs sur {len(dur)}) ---")
    for r in err.head(8).itertuples():
        print(f"  vrai={r.vrai} | prédit={r.predit} | {r.texte[:80]}")