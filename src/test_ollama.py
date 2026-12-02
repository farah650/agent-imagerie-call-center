import json
import sys
import time

import requests

URL = "http://localhost:11434"

try:
    r = requests.get(f"{URL}/api/tags", timeout=5)
    r.raise_for_status()
except Exception as e:
    raise SystemExit(f"Ollama ne répond pas : {e}\nLancez l'application Ollama puis réessayez.")

installes = [m["name"] for m in r.json().get("models", [])]
print("Modèles installés :", installes)
modeles = sys.argv[1].split(",") if len(sys.argv) > 1 else installes

PROMPT = (
    "Phrase du patient : « je voudrais une IRM du genou, côté gauche »\n"
    "Candidats :\n"
    "1. IRM genou gauche\n"
    "2. IRM genou gauche avec injection\n"
    "3. IRM genou droite\n"
    'Réponds uniquement en JSON : {"choix": <numéro du candidat>, "confiance": <nombre de 0 à 1>}'
)

for nom in modeles:
    print(f"\n=== {nom} ===")
    temps, bons = [], 0
    for essai in (1, 2, 3):
        debut = time.perf_counter()
        try:
            rep = requests.post(
                f"{URL}/api/chat",
                json={"model": nom, "stream": False, "format": "json", "keep_alive": "30m",
                      "options": {"temperature": 0},
                      "messages": [{"role": "user", "content": PROMPT}]},
                timeout=600,
            )
            if rep.status_code == 404:
                print(f"  modèle absent : lancez  ollama pull {nom}")
                break
            rep.raise_for_status()
            texte = rep.json()["message"]["content"]
            dt = time.perf_counter() - debut
        except Exception as e:
            print(f"  essai {essai} : erreur ({e})")
            break
        try:
            choix = json.loads(texte).get("choix")
            valide = "oui"
        except Exception:
            choix, valide = None, "NON"
        if essai > 1:
            temps.append(dt)
            bons += int(str(choix) == "1")
        print(f"  essai {essai} : {dt:.1f} s | JSON valide : {valide} | réponse : {texte.strip()[:90]}")
    if temps:
        print(f"  -> temps moyen (essais 2 et 3) : {sum(temps) / len(temps):.1f} s | bon choix : {bons}/{len(temps)}")