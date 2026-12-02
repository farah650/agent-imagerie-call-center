import json
import sys
from pathlib import Path

import pandas as pd

from modules import exam_pipeline as pipe
from modules import llm

BACKENDS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["ollama:qwen2.5:3b"]
Path("results").mkdir(exist_ok=True)
tests = pd.read_csv("data/test_examens.csv", encoding="utf-8-sig", keep_default_na=False)


def construire_prompt(texte, candidats):
    liste = "\n".join(f"{i + 1}. {pipe.NOMS[c]}" for i, c in enumerate(candidats))
    return (
        "Tu aides un centre d'imagerie médicale à identifier l'examen demandé par un patient.\n"
        f"Phrase du patient : « {texte} »\n"
        "Examens possibles :\n"
        f"{liste}\n"
        "Règles :\n"
        "- Choisis uniquement parmi les examens listés.\n"
        "- Si le patient ne mentionne pas d'injection, choisis l'examen sans injection.\n"
        "- Si le côté (gauche ou droite) n'est pas précisé alors que plusieurs côtés sont proposés, "
        "ou si aucun examen ne correspond, réponds 0.\n"
        'Réponds uniquement en JSON : {"choix": <numéro de l\'examen ou 0>, "confiance": <nombre de 0 à 1>}'
    )


def lire_choix(brut, n):
    """Retourne (indice du candidat ou None, statut)."""
    try:
        c = int(json.loads(brut).get("choix", 0))
    except Exception:
        return None, "json_invalide"
    if c == 0:
        return None, "demande_precision"
    if 1 <= c <= n:
        return c - 1, "ok"
    return None, "choix_hors_liste"


resume, details = [], []
for backend in BACKENDS:
    print(f"\n=== {backend} ===")
    llm.reinitialiser_stats()
    lignes = []
    for r in tests.itertuples():
        res = pipe.analyser(r.texte)
        final, source, statut = res["exam_id"], "gazetteer", ""
        if res["action"] != "ok":
            source = "llm"
            cands = res["candidats"]
            final, statut = None, "pas_de_candidat"
            if cands:
                brut = llm.appeler_llm(construire_prompt(r.texte, cands), backend)
                idx, statut = lire_choix(brut, len(cands))
                final = cands[idx] if idx is not None else None
        lignes.append({
            "backend": backend, "jeu": r.jeu, "langue": r.langue, "texte": r.texte,
            "exam_attendu": r.exam_id, "exam_pipeline": res["exam_id"], "exam_final": final,
            "source": source, "statut_llm": statut, "raison": res["raison"],
            "gazetteer_seul_ok": int(source == "gazetteer" and res["exam_id"] == r.exam_id),
            "devinette_pipeline_ok": int(res["exam_id"] == r.exam_id),
            "final_ok": int(final == r.exam_id),
        })
    d = pd.DataFrame(lignes)
    details.append(d)
    for jeu, g in d.groupby("jeu", sort=False):
        appels = g[g["source"] == "llm"]
        resume.append({
            "backend": backend, "jeu": jeu, "nb_phrases": len(g),
            "accuracy_gazetteer_seul": round(g["gazetteer_seul_ok"].mean(), 3),
            "accuracy_gazetteer_plus_llm": round(g["final_ok"].mean(), 3),
            "part_appels_llm": round(len(appels) / len(g), 3),
            "nb_cas_llm": len(appels),
            "llm_correct_sur_ses_cas": f"{int(appels['final_ok'].sum())}/{len(appels)}",
            "devinette_pipeline_sur_ces_cas": f"{int(appels['devinette_pipeline_ok'].sum())}/{len(appels)}",
            "demandes_precision": int((appels["statut_llm"] == "demande_precision").sum()),
            "json_invalides": int(appels["statut_llm"].isin(["json_invalide", "choix_hors_liste"]).sum()),
        })
    s = llm.STATS
    n_app = max(s["appels"], 1)
    print(f"   appels réels : {s['appels']} | cache : {s['cache']} | erreurs : {s['erreurs']}")
    print(f"   jetons : {s['tokens_in']} en entrée, {s['tokens_out']} en sortie")
    print(f"   temps moyen par appel : {s['secondes'] / n_app:.1f} s")

res = pd.DataFrame(resume)
det = pd.concat(details, ignore_index=True)
res.to_csv("results/exam_llm_resume.csv", index=False, encoding="utf-8-sig")
det.to_csv("results/exam_llm_details.csv", index=False, encoding="utf-8-sig")

print("\n===== RÉSUMÉ : GAZETTEER SEUL ou GAZETTEER + LLM =====")
print(res.to_string(index=False))

print("\n===== CAS OÙ LE LLM S'EST TROMPÉ ou A DEMANDÉ UNE PRÉCISION =====")
for backend in BACKENDS:
    x = det[(det["backend"] == backend) & (det["source"] == "llm") & (det["final_ok"] == 0)]
    print(f"\n--- {backend} ({len(x)} cas) ---")
    for r in x.head(6).itertuples():
        print(f"  {r.texte[:65]}\n     attendu : {pipe.NOMS.get(r.exam_attendu, '?')} "
              f"| LLM : {pipe.NOMS.get(r.exam_final, 'aucun')} | {r.statut_llm} | {r.raison}")