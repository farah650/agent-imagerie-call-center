import os
os.environ["HF_HOME"] = os.path.abspath("models/hf")

import sys

from modules import agenda, tts
from modules.pipeline import Appel, precharger

BACKEND = sys.argv[1] if len(sys.argv) > 1 else "ollama:qwen2.5:3b"
agenda.initialiser(force=True)
print("Préchargement des modèles...")
precharger()

APPEL = [
    "Bonjour, je voudrais prendre rendez-vous pour une échographie de la thyroïde.",
    "Oui.",
    "Le premier.",
    "Je m'appelle Amel Gharbi.",
    "22 456 789",
    "Oui, c'est correct.",
]
appel = Appel(BACKEND)
for i, phrase in enumerate(APPEL, start=1):
    voix_patient = tts.synthetiser(phrase, "fr", f"data/audio_out/patient_{i}")
    r = appel.tour(voix_patient)
    print(f"\nTour {i} | patient : {r['texte_patient']}")
    print(f"        agent   : {r['reponse']}")
    print(f"        étape {r['etape']} | audio : {r['action_audio']} | temps : {r['temps']}")
print("\nJournal anonymisé écrit dans logs/appels.jsonl")