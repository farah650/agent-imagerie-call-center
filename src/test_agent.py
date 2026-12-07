import os

os.environ["HF_HOME"] = os.path.abspath("models/hf")

import sys
import time
from pathlib import Path

import pandas as pd

from modules import agenda, llm
from modules import exam_pipeline as pipe
from modules.agent import Agent

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "ollama:qwen2.5:3b"
CHOIX = sys.argv[2].split(",") if len(sys.argv) > 2 else None
Path("results").mkdir(exist_ok=True)


def trouver_id(modalite, region, lateralite, injection):
    sel = pipe.cat[(pipe.cat["modalite"] == modalite) & (pipe.cat["region"] == region)
                   & (pipe.cat["lateralite"] == lateralite) & (pipe.cat["injection"] == injection)]
    return sel.iloc[0]["exam_id"]


DIALOGUES = [
    {"id": "D1", "titre": "Réservation en français (côté donné, injection à préciser)",
     "attendu": "reservation", "tel": "20123456", "exam": ("IRM", "genou", "gauche", 0),
     "tours": ["Bonjour, je voudrais prendre rendez-vous pour une IRM du genou gauche.",
               "Sans injection.","oui", "Le deuxième s'il vous plaît.", "Je m'appelle Sami Benali.",
               "20123456","non", "Oui, c'est correct."]},
    {"id": "D2", "titre": "Réservation en anglais",
     "attendu": "reservation", "tel": "21345678", "exam": ("Scanner", "épaule", "droite", 1),
     "tours": ["Hi, I need a CT scan of the right shoulder with contrast.","yes",
               "The first one is fine.", "My name is Leila Trabelsi.",
               "My phone number is 21 345 678.","No.", "No.", "Yes, that's right."]},
    {"id": "D3", "titre": "Question d'information en plein dialogue",
     "attendu": "reservation", "tel": "22456789", "exam": ("Échographie", "thyroïde", "NA", 0),
     "contient": "18 h",
     "tours": ["Bonjour, je voudrais une échographie de la thyroïde.",
               "Vous êtes ouverts jusqu'à quelle heure ?","oui", "Le premier.", "Amel Gharbi.",
               "22 456 789", "Oui."]},
    {"id": "D4", "titre": "Frustration : transfert humain",
     "attendu": "escalade",
     "tours": ["Je veux une IRM du genou.",
               "Ça fait dix minutes que je répète, passez-moi une vraie personne !"]},
    {"id": "D5", "titre": "Question médicale : transfert humain",
     "attendu": "escalade",
     "tours": ["My mother has been dizzy since yesterday, does she need a CT scan?"]},
    {"id": "D6", "titre": "Examen avec fautes de frappe",
     "attendu": "reservation", "tel": "23456789", "exam": ("Scanner", "genou", "gauche", 1),
     "tours": ["Salut, j'ai besoin de passer un scanner du gnou, côté gauche.",
               "Avec injection.","oui", "Le troisième.", "Mehdi Jlassi.", "23 456 789","Non.", "Non.",
               "Oui, c'est ça."]},
    {"id": "D7", "titre": "Hors périmètre : pas de réservation (transfert ou redirection)",
     "attendu": "hors_perimetre", "tours": ["Quel temps fera-t-il demain ?"]},
    {"id": "D8", "titre": "Information seule, en anglais",
     "attendu": "aucun", "contient": "6 p.m.", "tours": ["What time do you close today?"]},
    {"id": "D9", "titre": "Question de sécurité positive : transfert humain",
     "attendu": "escalade",
     "tours": ["Bonjour, je voudrais une IRM du genou gauche sans injection.","oui",
               "Le premier.", "Karim Ayari.", "24 567 890", "Oui, j'ai un stimulateur cardiaque."]},
    {"id": "D10", "titre": "Questions de sécurité négatives : réservation",
     "attendu": "reservation", "tel": "25678901", "exam": ("IRM", "épaule", "droite", 0),
     "tours": ["I need an MRI of the right shoulder without contrast.","yes",
               "The first one.", "My name is Nadia Cherif.", "25 678 901", "No.",
               "Yes, that's correct."]},
]

agenda.initialiser(force=True)
llm.reinitialiser_stats()
resume, texte_sortie = [], []

for d in DIALOGUES:
    if CHOIX and d["id"] not in CHOIX:
        continue
    print(f"\n===== {d['id']} : {d['titre']} =====")
    agent = Agent(BACKEND)
    reponses, latences, escalade = [], [], False
    texte_sortie.append(f"===== {d['id']} : {d['titre']} =====")
    for u in d["tours"]:
        debut = time.perf_counter()
        r = agent.repondre(u)
        latences.append(time.perf_counter() - debut)
        reponses.append(r["reponse"])
        escalade = escalade or r["escalade"]
        print(f"  Patient : {u}\n  Agent   : {r['reponse']}   [{r['etape']}, JSON {'ok' if r['json_valide'] else 'INVALIDE'}, {latences[-1]:.1f} s]")
        texte_sortie += [f"Patient : {u}", f"Agent   : {r['reponse']}"]

    if d["attendu"] == "reservation":
        rdvs = agenda.rdv_du_patient(d["tel"])
        ok = len(rdvs) == 1 and rdvs[0]["exam_id"] == trouver_id(*d["exam"])
    elif d["attendu"] == "escalade":
        ok = escalade
    elif d["attendu"] == "hors_perimetre":
        ok = not agent.etat["rdv"]
    else:
        ok = (not escalade) and not agent.etat["rdv"]
    if d.get("contient"):
        ok = ok and any(d["contient"] in rep for rep in reponses)
    print(f"  --> {'RÉUSSI' if ok else 'ÉCHEC'} (attendu : {d['attendu']})")
    texte_sortie.append(f"--> {'RÉUSSI' if ok else 'ÉCHEC'} (attendu : {d['attendu']})\n")
    resume.append({"dialogue": d["id"], "attendu": d["attendu"], "reussi": int(ok),
                   "tours": len(d["tours"]), "json_invalides": agent.json_invalides,
                   "latence_moyenne_s": round(sum(latences) / len(latences), 2),
                   "escalade": int(escalade)})

res = pd.DataFrame(resume)
res.to_csv("results/agent_resume.csv", index=False, encoding="utf-8-sig")
Path("results/agent_dialogues.txt").write_text("\n".join(texte_sortie), encoding="utf-8")

s = llm.STATS
print("\n===== RÉSUMÉ DE L'AGENT =====")
print(res.to_string(index=False))
print(f"\nDialogues réussis : {res['reussi'].sum()}/{len(res)}")
print(f"Tours : {res['tours'].sum()} | appels LLM réels : {s['appels']} | lus dans le cache : {s['cache']}")
print(f"JSON invalides : {res['json_invalides'].sum()} | erreurs LLM : {s['erreurs']}")
print(f"Jetons : {s['tokens_in']} en entrée, {s['tokens_out']} en sortie")
print(f"Latence moyenne par tour : {res['latence_moyenne_s'].mean():.1f} s (hors STT et TTS)")