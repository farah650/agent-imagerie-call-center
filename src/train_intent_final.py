import os

os.environ["HF_HOME"] = os.path.abspath("models/hf")

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

EPOQUES = 10
SORTIE = Path("models/intent_xlmr")

ph = pd.read_csv("data/phrases.csv", encoding="utf-8-sig", keep_default_na=False)
sup = pd.concat([pd.read_csv(f, encoding="utf-8-sig", keep_default_na=False)
                 for f in ("data/phrases_supplement.csv", "data/phrases_supplement_medical.csv")],
                ignore_index=True)
dur = pd.read_csv("data/phrases_test_difficile.csv", encoding="utf-8-sig", keep_default_na=False)

# entraînement : toutes les phrases générées + le supplément. Le jeu difficile reste un VRAI test.
entrainement = pd.concat([ph[["texte", "intention"]], sup[["texte", "intention"]]], ignore_index=True)
classes = sorted(entrainement["intention"].unique())
print("Classes :", classes)
print("Phrases d'entraînement :", len(entrainement), "| test difficile (jamais vu) :", len(dur))
print(entrainement["intention"].value_counts().to_string())

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
model = AutoModelForSequenceClassification.from_pretrained("xlm-roberta-base", num_labels=len(classes))
for p in model.roberta.embeddings.word_embeddings.parameters():   # table des mots gelée : plus léger
    p.requires_grad = False

textes = entrainement["texte"].tolist()
y = np.array([classes.index(l) for l in entrainement["intention"]])
comptes = np.bincount(y, minlength=len(classes))
poids = torch.tensor(len(y) / (len(classes) * comptes), dtype=torch.float)
perte = torch.nn.CrossEntropyLoss(weight=poids)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=3e-5, weight_decay=0.01)
BS = 8
etapes = EPOQUES * int(np.ceil(len(y) / BS))
sched = get_linear_schedule_with_warmup(opt, int(0.1 * etapes), etapes)
rng = np.random.default_rng(42)

debut = time.time()
model.train()
for ep in range(EPOQUES):
    ordre = rng.permutation(len(y))
    total = 0.0
    for i in range(0, len(y), BS):
        idx = ordre[i:i + BS]
        b = tok([textes[j] for j in idx], return_tensors="pt", padding=True,
                truncation=True, max_length=64)
        l = perte(model(**b).logits, torch.tensor(y[idx]))
        l.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        total += l.item() * len(idx)
    print(f"   époque {ep + 1}/{EPOQUES} | perte {total / len(y):.3f}")
print(f"Entraînement terminé en {(time.time() - debut) / 60:.1f} minutes")

# ---------- test sur le jeu difficile ----------
model.eval()
preds = []
with torch.no_grad():
    for i in range(0, len(dur), 16):
        b = tok(dur["texte"].tolist()[i:i + 16], return_tensors="pt", padding=True,
                truncation=True, max_length=64)
        preds += model(**b).logits.argmax(-1).tolist()
preds = [classes[p] for p in preds]
vrai = dur["intention"].tolist()
acc = accuracy_score(vrai, preds)
f1 = f1_score(vrai, preds, average="macro")
print(f"\nTest difficile : accuracy {acc:.3f} | F1 macro {f1:.3f}  (étape 6 : 0,875 / 0,871)")
print("\nErreurs :")
for t, v, p in zip(dur["texte"], vrai, preds):
    if v != p:
        print(f"  vrai={v} | prédit={p} | {t[:80]}")

# ---------- sauvegarde du modèle pour le pipeline ----------
SORTIE.mkdir(parents=True, exist_ok=True)
model.save_pretrained(SORTIE)
tok.save_pretrained(SORTIE)
(SORTIE / "classes.json").write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")
pd.DataFrame([{"modele": "xlmr_final", "jeu": "test_difficile", "nb_phrases": len(dur),
               "accuracy": round(acc, 3), "f1_macro": round(f1, 3),
               "phrases_entrainement": len(entrainement)}]).to_csv(
    "results/intent_final_resume.csv", index=False, encoding="utf-8-sig")
print(f"\nModèle sauvegardé dans {SORTIE}")