"""Mesure la latence et la fiabilité de chaque modèle LLM, pour choisir celui de la démo (et pour le rapport).

Usage (depuis la racine) :
    python src\bench_llm.py
    python src\bench_llm.py gemini:gemini-3.5-flash gemini:gemini-3.1-flash-lite
Pour comparer avec et sans réflexion :  set GEMINI_THINKING=minimal   puis relancer.
"""
import json
import os
import statistics
import sys
import time

os.environ["LLM_CACHE"] = "0"      # toujours de vrais appels
os.environ["LLM_BREAKER_S"] = "0"  # pas de disjoncteur pendant la mesure
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modules import llm

N = 10
PROMPT = """Tu es le module de compréhension d'un assistant téléphonique de centre d'imagerie médicale.
Le message vient d'une transcription vocale : il peut contenir des erreurs ou des hésitations.
Étape : accueil. Déjà connu : rien.
Message du patient : « {texte} »
Réponds uniquement par un objet JSON avec ces clés (null si absent) : "intention" ("rdv", "info", "oui", "non", "humain", "medical" ou "autre"),
"examen" (l'examen demandé, reformulé en français), "cote" ("gauche", "droite" ou null), "injection" ("avec", "sans" ou null),
"periode", "jour_iso", "nom", "telephone", "correction"."""
PHRASES = ["Bonjour, je voudrais une IRM du genou gauche sans injection.", "euh oui je veux un rendez-vous pour une radio du poignet",
           "I need a CT scan of the right shoulder with contrast.", "une échographie de la thyroïde s'il vous plaît",
           "je voudrais passer un scanner du gnou côté gauche", "vous êtes ouverts jusqu'à quelle heure ?"]

backends = sys.argv[1:]
if not backends:
    backends = ["gemini:gemini-3.1-flash-lite", "gemini:gemini-3.5-flash"]
    if os.getenv("GROQ_API_KEY"):
        backends += ["groq:llama-3.3-70b-versatile", "groq:openai/gpt-oss-20b"]
print(f"Réflexion Gemini : {os.getenv('GEMINI_THINKING') or 'réglage par défaut du modèle'} | délai max : {llm.TIMEOUT} s | {N} appels par modèle\n")
for b in backends:
    temps, erreurs, invalides = [], 0, 0
    for i in range(N):
        prompt = PROMPT.format(texte=PHRASES[i % len(PHRASES)])
        t = time.perf_counter()
        rep = llm.appeler_llm(prompt, b, 200)
        dt = time.perf_counter() - t
        if not rep:
            erreurs += 1
            continue
        try:
            json.loads(rep)
        except Exception:
            invalides += 1
        temps.append(dt)
    if temps:
        temps.sort()
        p90 = temps[min(len(temps) - 1, int(0.9 * len(temps)))]
        print(f"{b}\n   médiane {statistics.median(temps):.1f} s | 90e centile {p90:.1f} s | "
              f"erreurs {erreurs}/{N} | JSON invalides {invalides}\n")
    else:
        print(f"{b}\n   aucune réponse ({erreurs} erreurs)\n")