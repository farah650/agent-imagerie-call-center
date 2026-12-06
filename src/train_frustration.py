import json
import os
import re

os.environ["HF_HOME"] = os.path.abspath("models/hf")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from modules.frustration import DOSSIER, FICHIER, FICHIER_SEUIL, MLP, embeddings

torch.manual_seed(42)
DOSSIER.mkdir(exist_ok=True)
os.makedirs("results", exist_ok=True)
train = pd.read_csv("data/frustration_train.csv", encoding="utf-8-sig", keep_default_na=False)
test = pd.read_csv("data/frustration_test.csv", encoding="utf-8-sig", keep_default_na=False)

# Méthode 1 : lexique et règles
LEXIQUE = re.compile(
    r"marre|\bnul\b|inutile|n'importe quoi|insupportable|ridicule|exasp|énerv|enerv|agaç|lamentable|catastrophe|"
    r"perte de temps|déjà dit|je répète|je me répète|ne comprenez|n'écoutez|ne m'écoutez|robot|exprès|useless|"
    r"ridiculous|unbearable|sick of|fed up|waste of|terrible|disaster|nonsense|rubbish|infuriating|annoying|"
    r"crazy|repeating|already told|don't understand|not listening|on purpose|stupid|good for nothing|joke", re.I)

# Méthode 2 : MLP sur embeddings e5
X, y = embeddings(train["texte"].tolist()), train["frustre"].values.astype("float32")
X_test, y_test = embeddings(test["texte"].tolist()), test["frustre"].values
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

mlp = MLP(X.shape[1])
opt = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
perte = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((len(y_tr) - y_tr.sum()) / y_tr.sum())))
Xt, yt = torch.tensor(X_tr), torch.tensor(y_tr)
mlp.train()
for ep in range(300):
    opt.zero_grad()
    l = perte(mlp(Xt), yt)
    l.backward()
    opt.step()
    if (ep + 1) % 100 == 0:
        print(f"époque {ep + 1}/300 | perte {l.item():.4f}")
mlp.eval()

# seuil choisi sur la validation
with torch.no_grad():
    p_val = torch.sigmoid(mlp(torch.tensor(X_val))).numpy()
f_best, seuil = -1.0, 0.5
for s in np.arange(0.2, 0.96, 0.05):
    f = f1_score(y_val, p_val >= s)
    if f >= f_best:
        f_best, seuil = f, round(float(s), 2)
print(f"Seuil retenu : {seuil} (F1 validation {f_best:.3f})")

with torch.no_grad():
    p_test = torch.sigmoid(mlp(torch.tensor(X_test))).numpy()
pred_mlp = (p_test >= seuil).astype(int)
pred_regles = np.array([int(bool(LEXIQUE.search(t))) for t in test["texte"]])


def mesures(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"precision": round(p, 3), "rappel": round(r, 3), "f1": round(f, 3),
            "faux_declenchements": int(((pred == 1) & (y == 0)).sum()),
            "frustrations_ratees": int(((pred == 0) & (y == 1)).sum())}


res = pd.DataFrame([{"methode": "lexique et règles", **mesures(y_test, pred_regles)},
                    {"methode": "MLP sur embeddings e5", **mesures(y_test, pred_mlp)}])
res.to_csv("results/frustration_resume.csv", index=False, encoding="utf-8-sig")
test.assign(score_mlp=p_test.round(3), pred_mlp=pred_mlp, pred_regles=pred_regles).to_csv(
    "results/frustration_details.csv", index=False, encoding="utf-8-sig")
print("\n", res.to_string(index=False), "\nObjectif : F1 MLP >= 0.80")
for r in test.assign(s=p_test.round(2), p=pred_mlp).query("p != frustre").itertuples():
    print(f"  ERREUR vrai={r.frustre} score={r.s} | {r.texte[:80]}")

torch.save(mlp.state_dict(), FICHIER)
FICHIER_SEUIL.write_text(json.dumps({"seuil": seuil}), encoding="utf-8")
print("Modèle sauvegardé :", FICHIER)
