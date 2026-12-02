import time

import numpy as np
import soundfile as sf

from modules import audio, tts

PHRASES = [
    ("fr", "Bonjour, je voudrais prendre rendez-vous pour une IRM du genou gauche."),
    ("en", "Hello, I would like to book an appointment for a CT scan of the right shoulder."),
]

for langue, texte in PHRASES:
    print(f"\n=== {langue} ===")
    debut = time.perf_counter()
    fichier = tts.synthetiser(texte, langue, f"data/audio_out/test_module_{langue}")
    print(f"TTS : {fichier} ({time.perf_counter() - debut:.2f} s)")
    r = audio.transcrire(fichier)     # la langue est détectée automatiquement
    print(f"Qualité : {r['qualite']} | langue détectée : {r['langue']} | moteur : {r['moteur']}")
    print(f"Texte reconnu : {r['texte']}")
    print(f"Action : {r['action']} | confiance : {r['confiance']} | temps STT : {r['secondes']} s")

# audio volontairement très bruité (SNR 0 dB) : doit être refusé avant transcription
y, sr = sf.read("data/audio_out/test_module_fr.wav")
bruit = np.random.default_rng(0).normal(0, np.sqrt(np.mean(y ** 2)), size=y.shape)
sf.write("data/audio_out/test_module_bruite.wav", np.clip(y + bruit, -1, 1), sr)
r = audio.transcrire("data/audio_out/test_module_bruite.wav")
print("\n=== audio bruité (0 dB) ===")
print(f"Qualité : {r['qualite']} | action : {r['action']} (attendu : redemander_ou_transferer)")