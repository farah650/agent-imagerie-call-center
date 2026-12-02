import json
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv(".env")
cle = os.getenv("GEMINI_API_KEY")
if not cle:
    raise SystemExit("GEMINI_API_KEY introuvable : vérifiez le fichier .env à la racine du projet.")
print("Clé trouvée (longueur :", len(cle), ")")

BASE = "https://generativelanguage.googleapis.com/v1beta"
entetes = {"x-goog-api-key": cle, "Content-Type": "application/json"}

r = requests.get(f"{BASE}/models", headers=entetes, timeout=30)
print("Liste des modèles : code", r.status_code)
if r.status_code != 200:
    print(r.text[:400])
    raise SystemExit("La clé est refusée ou le service est inaccessible.")

modeles = [m["name"].replace("models/", "") for m in r.json().get("models", [])
           if "generateContent" in m.get("supportedGenerationMethods", [])]
flash = [m for m in modeles if "flash" in m]
print("Modèles flash disponibles :", flash[:10])
if not flash:
    raise SystemExit("Aucun modèle flash disponible.")

modele = "gemini-2.5-flash" if "gemini-2.5-flash" in flash else flash[0]
print("Modèle testé :", modele)

prompt = ('Phrase du patient : « je voudrais une IRM du genou, côté gauche ». '
          'Candidats : 1. IRM genou gauche  2. IRM genou droite. '
          'Réponds uniquement en JSON : {"choix": <numéro>, "confiance": <0 à 1>}')
debut = time.perf_counter()
rep = requests.post(f"{BASE}/models/{modele}:generateContent", headers=entetes, timeout=60,
                    json={"contents": [{"parts": [{"text": prompt}]}],
                          "generationConfig": {"temperature": 0,
                                               "responseMimeType": "application/json"}})
dt = time.perf_counter() - debut
print("Appel : code", rep.status_code, "| temps", round(dt, 1), "s")
if rep.status_code == 200:
    data = rep.json()
    print("Réponse :", data["candidates"][0]["content"]["parts"][0]["text"].strip())
    print("Jetons :", data.get("usageMetadata", {}))
else:
    print(rep.text[:400])