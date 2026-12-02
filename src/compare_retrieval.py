import os

os.environ["HF_HOME"] = os.path.abspath("models/hf")

import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

Path("results").mkdir(exist_ok=True)
faq = pd.read_csv("data/faq.csv", encoding="utf-8-sig", keep_default_na=False)
test = pd.read_csv("data/faq_test.csv", encoding="utf-8-sig", keep_default_na=False)
docs = (faq["question"] + " " + faq["reponse"]).tolist()
topics_faq = faq["topic"].tolist()
langues_faq = np.array(faq["langue"].tolist())


# ---------- Les 3 moteurs de recherche : chacun renvoie une matrice de scores (questions x entrées) ----------
def moteur_tfidf():
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
    D = vec.fit_transform(docs)

    def scores(questions):
        return (vec.transform(questions) @ D.T).toarray()

    return scores


def moteur_dense(nom_modele, prefixe_q="", prefixe_d=""):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(nom_modele)
    D = m.encode([prefixe_d + d for d in docs], normalize_embeddings=True,
                 show_progress_bar=False).astype("float32")
    index = faiss.IndexFlatIP(D.shape[1])
    index.add(D)

    def scores(questions):
        Q = m.encode([prefixe_q + q for q in questions], normalize_embeddings=True,
                     show_progress_bar=False).astype("float32")
        s, idx = index.search(Q, len(docs))
        out = np.zeros((len(questions), len(docs)), dtype="float32")
        for i in range(len(questions)):
            out[i, idx[i]] = s[i]
        return out

    return scores


MOTEURS = {
    "tfidf": moteur_tfidf,
    "minilm": lambda: moteur_dense("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
    "e5_small": lambda: moteur_dense("intfloat/multilingual-e5-small", "query: ", "passage: "),
}

questions = test["question"].tolist()
attendus = test["topic"].tolist()
langues_q = test["langue"].tolist()

resume, details = [], []
for nom, fabrique in MOTEURS.items():
    print(f"\n=== {nom} ===")
    try:
        moteur = fabrique()
    except Exception as e:
        print(f"   moteur indisponible : {e}")
        continue
    debut = time.perf_counter()
    S = moteur(questions)
    ms = (time.perf_counter() - debut) * 1000 / len(questions)

    h1m, h3m, h1f, h3f, lang_ok = [], [], [], [], []
    scores_in, scores_out, ok_filtre_in = [], [], []
    for i, (att, lq) in enumerate(zip(attendus, langues_q)):
        ordre = np.argsort(-S[i])
        S_f = np.where(langues_faq == lq, S[i], -1e9)          # même langue que la question
        ordre_f = np.argsort(-S_f)
        top1_f = ordre_f[0]
        score_f = float(S_f[top1_f])
        if att == "hors_faq":
            scores_out.append(score_f)
        else:
            h1m.append(topics_faq[ordre[0]] == att)
            h3m.append(att in [topics_faq[j] for j in ordre[:3]])
            h1f.append(topics_faq[top1_f] == att)
            h3f.append(att in [topics_faq[j] for j in ordre_f[:2]])   # 2 entrées max par langue
            lang_ok.append(langues_faq[ordre[0]] == lq)
            scores_in.append(score_f)
            ok_filtre_in.append(topics_faq[top1_f] == att)
        details.append({"moteur": nom, "langue": lq, "question": questions[i], "attendu": att,
                        "top1_multilingue": topics_faq[ordre[0]], "top1_meme_langue": topics_faq[top1_f],
                        "score": round(score_f, 3)})

    # seuil de refus : on répond seulement si le score dépasse le seuil
    scores_in, scores_out = np.array(scores_in), np.array(scores_out)
    ok_filtre_in = np.array(ok_filtre_in)
    meilleur = (-1, 0.0)
    for seuil in np.unique(np.concatenate([scores_in, scores_out])):
        bons = (ok_filtre_in & (scores_in >= seuil)).sum() + (scores_out < seuil).sum()
        acc = bons / (len(scores_in) + len(scores_out))
        if acc > meilleur[0]:
            meilleur = (acc, float(seuil))
    acc_seuil, seuil_opt = meilleur
    resume.append({
        "moteur": nom,
        "top1_multilingue": round(np.mean(h1m), 3),
        "top3_multilingue": round(np.mean(h3m), 3),
        "top1_meme_langue": round(np.mean(h1f), 3),
        "top2_meme_langue": round(np.mean(h3f), 3),
        "bonne_langue_top1": round(np.mean(lang_ok), 3),
        "seuil_refus": round(seuil_opt, 3),
        "accuracy_avec_refus": round(acc_seuil, 3),
        "faux_acceptes": int((scores_out >= seuil_opt).sum()),
        "faux_refuses": int((scores_in < seuil_opt).sum()),
        "temps_ms_par_question": round(ms, 1),
    })
    print("   top-1 même langue :", resume[-1]["top1_meme_langue"],
          "| accuracy avec refus :", resume[-1]["accuracy_avec_refus"])

res = pd.DataFrame(resume)
det = pd.DataFrame(details)
res.to_csv("results/rag_resume.csv", index=False, encoding="utf-8-sig")
det.to_csv("results/rag_details.csv", index=False, encoding="utf-8-sig")

print("\n===== RÉSUMÉ RAG =====")
print(res.to_string(index=False))

print("\n===== ERREURS (recherche dans la même langue, hors questions hors FAQ) =====")
for nom in res["moteur"]:
    d = det[(det["moteur"] == nom) & (det["attendu"] != "hors_faq")
            & (det["top1_meme_langue"] != det["attendu"])]
    print(f"\n--- {nom} ({len(d)} erreurs) ---")
    for r in d.head(5).itertuples():
        print(f"  {r.question} | attendu {r.attendu} | trouvé {r.top1_meme_langue} | score {r.score}")