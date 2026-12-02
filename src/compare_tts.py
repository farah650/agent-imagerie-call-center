import os

os.environ["HF_HOME"] = os.path.abspath("models/hf")

import asyncio
import random
import re
import shutil
import sys
import time
import wave
from pathlib import Path

import jiwer
import librosa
import pandas as pd

MOTEURS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["gtts", "edge", "piper"]
DOSSIER = Path("data/audio_out/tts")
ECOUTE = Path("data/tts_ecoute")
for d in (DOSSIER, ECOUTE, Path("results")):
    d.mkdir(parents=True, exist_ok=True)

# Réponses types de l'agent. ecoute=True : l'échantillon entre dans le test d'écoute.
TEXTES = [
    ("F1", "fr", "Bonjour, je suis l'assistant du centre d'imagerie. Quel examen souhaitez-vous réserver ?", True),
    ("F2", "fr", "Très bien, une IRM du genou gauche. Quel jour vous conviendrait le mieux ?", True),
    ("F3", "fr", "Nous avons un créneau mardi à dix heures trente. Souhaitez-vous le confirmer ?", True),
    ("F4", "fr", "Votre rendez-vous est confirmé pour mardi à dix heures trente. Vous recevrez un rappel la veille.", False),
    ("F5", "fr", "Le centre est ouvert du lundi au samedi, de huit heures à dix-huit heures.", False),
    ("F6", "fr", "Je vous transfère vers un conseiller humain, merci de patienter quelques instants.", False),
    ("E1", "en", "Hello, I am the virtual assistant of the imaging center. Which exam would you like to book?", True),
    ("E2", "en", "Great, an MRI of the left knee. Which day would suit you best?", True),
    ("E3", "en", "We have a slot on Tuesday at ten thirty in the morning. Would you like to confirm it?", True),
    ("E4", "en", "Your appointment is confirmed for Tuesday at ten thirty in the morning. You will receive a reminder the day before.", False),
    ("E5", "en", "The center is open from Monday to Saturday, from eight in the morning to six in the evening.", False),
    ("E6", "en", "I am transferring you to a human advisor, please hold for a moment.", False),
]


# ---------- Moteurs de synthèse : chaque fonction renvoie f(texte, langue, base) -> fichier ----------
def preparer_gtts():
    from gtts import gTTS

    def f(texte, langue, base):
        p = f"{base}.mp3"
        gTTS(text=texte, lang=langue).save(p)
        return p

    return f


def preparer_edge():
    import edge_tts
    voix = {"fr": "fr-FR-DeniseNeural", "en": "en-US-JennyNeural"}

    def f(texte, langue, base):
        p = f"{base}.mp3"
        asyncio.run(edge_tts.Communicate(texte, voix[langue]).save(p))
        return p

    return f


def preparer_piper():
    from huggingface_hub import hf_hub_download
    from piper import PiperVoice
    modeles = {
        "fr": "fr/fr_FR/siwis/medium/fr_FR-siwis-medium",
        "en": "en/en_US/lessac/medium/en_US-lessac-medium",
    }
    voix = {}
    for langue, chemin in modeles.items():
        for ext in (".onnx", ".onnx.json"):
            hf_hub_download("rhasspy/piper-voices", chemin + ext, local_dir="models/piper")
        voix[langue] = PiperVoice.load(f"models/piper/{chemin}.onnx")

    def f(texte, langue, base):
        p = f"{base}.wav"
        with wave.open(p, "wb") as w:
            try:
                voix[langue].synthesize_wav(texte, w)
            except AttributeError:
                voix[langue].synthesize(texte, w)
        return p

    return f


PREPARER = {"gtts": preparer_gtts, "edge": preparer_edge, "piper": preparer_piper}
EN_LIGNE = {"gtts", "edge"}

# ---------- Synthèse de toutes les réponses ----------
lignes, indisponibles = [], []
for moteur in MOTEURS:
    print(f"\n=== {moteur} ===")
    try:
        synth = PREPARER[moteur]()
    except Exception as e:
        print(f"   moteur indisponible : {e}")
        indisponibles.append(moteur)
        continue
    for id_, langue, texte, ecoute in TEXTES:
        base = str(DOSSIER / f"{moteur}_{id_}")
        try:
            debut = time.perf_counter()
            fichier = synth(texte, langue, base)
            dt = time.perf_counter() - debut
            y, sr = librosa.load(fichier, sr=None)
            duree = len(y) / sr
        except Exception as e:
            print(f"   erreur sur {id_} : {e}")
            continue
        lignes.append({"moteur": moteur, "id": id_, "langue": langue, "texte": texte,
                       "ecoute": ecoute, "fichier": fichier,
                       "temps_synthese_s": round(dt, 2), "duree_audio_s": round(duree, 2),
                       "facteur_temps_reel": round(dt / duree, 2)})
        print(f"   {id_} : {dt:.2f} s pour {duree:.1f} s d'audio")
        if moteur in EN_LIGNE:
            time.sleep(0.5)

if not lignes:
    raise SystemExit("Aucun audio généré.")

det = pd.DataFrame(lignes)

# ---------- Mesure objective : Whisper transcrit, on calcule le WER ----------
import whisper

print("\nTranscription de contrôle avec Whisper base...")
modele = whisper.load_model("base", device="cpu", download_root="models/whisper")


def normaliser(t):
    t = t.lower().replace("’", "'")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


trans, wers = [], []
for r in det.itertuples():
    res = modele.transcribe(r.fichier, language=r.langue, fp16=False)
    texte_w = res["text"].strip()
    hyp = normaliser(texte_w) or "[vide]"
    trans.append(texte_w)
    wers.append(round(jiwer.wer(normaliser(r.texte), hyp), 3))
det["transcription_whisper"] = trans
det["wer"] = wers

det.to_csv("results/tts_details.csv", index=False, encoding="utf-8-sig")
resume = (det.groupby(["moteur", "langue"])
          .agg(wer_moyen=("wer", "mean"), temps_synthese_s=("temps_synthese_s", "mean"),
               duree_audio_s=("duree_audio_s", "mean"),
               facteur_temps_reel=("facteur_temps_reel", "mean"))
          .round(3).reset_index())
resume.to_csv("results/tts_resume.csv", index=False, encoding="utf-8-sig")

print("\n===== RÉSUMÉ (mesures objectives) =====")
print(resume.to_string(index=False))
if indisponibles:
    print("\nMoteurs indisponibles :", ", ".join(indisponibles))

# ---------- Préparation du test d'écoute (échantillons anonymes) ----------
for p in ECOUTE.glob("ech_*"):
    p.unlink()
ech = det[det["ecoute"]].copy().sample(frac=1, random_state=42).reset_index(drop=True)
cles = []
for i, r in enumerate(ech.itertuples(), start=1):
    nom = f"ech_{i:02d}"
    shutil.copy2(r.fichier, ECOUTE / f"{nom}{Path(r.fichier).suffix}")
    cles.append({"echantillon": nom, "moteur": r.moteur, "id": r.id, "langue": r.langue})
cle = pd.DataFrame(cles)
cle.to_csv("results/tts_cle_secrete.csv", index=False, encoding="utf-8-sig")

grille = pd.DataFrame({"echantillon": cle["echantillon"], "langue": cle["langue"]})
for a in range(1, 6):
    grille[f"a{a}_intelligibilite"] = ""
    grille[f"a{a}_naturel"] = ""
grille.to_excel("results/tts_grille_ecoute.xlsx", index=False)

(ECOUTE / "CONSIGNES.txt").write_text(
    "Test d'écoute : voix d'un assistant de centre d'imagerie.\n\n"
    "Écoutez chaque fichier ech_XX et notez de 1 à 5 :\n"
    "  - intelligibilité : 1 = incompréhensible, 5 = parfaitement clair\n"
    "  - naturel : 1 = voix très robotique, 5 = voix humaine\n"
    "Remplissez UNE paire de colonnes (aX_intelligibilite, aX_naturel) dans la grille Excel, "
    "avec X = votre numéro d'auditeur (1 à 5).\n"
    "Ne cherchez pas à deviner quel logiciel a produit la voix.\n",
    encoding="utf-8")

print(f"\nTest d'écoute prêt : {len(ech)} échantillons dans {ECOUTE}")
print("Grille à remplir : results/tts_grille_ecoute.xlsx")
print("Clé secrète (à ne pas donner aux auditeurs) : results/tts_cle_secrete.csv")