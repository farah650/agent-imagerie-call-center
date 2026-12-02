import re
import sys
import time
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

JEU = sys.argv[1] if len(sys.argv) > 1 else "clean"
ITEMS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["tiny", "base", "small", "google"]
CSV = {"clean": "data/audio_tests.csv", "noisy": "data/audio_tests_noisy.csv"}[JEU]

Path("results").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)
tests = pd.read_csv(CSV, encoding="utf-8-sig", keep_default_na=False)


def normaliser(texte):
    texte = texte.lower().replace("’", "'")
    texte = re.sub(r"[^\w\s]", " ", texte)
    return re.sub(r"\s+", " ", texte).strip()


def charger(item):
    """Retourne une fonction transcrire(chemin, langue) -> (texte, langue_detectee, confiance)."""
    if item == "google":
        import speech_recognition as sr
        reco = sr.Recognizer()
        codes = {"fr": "fr-FR", "en": "en-US"}

        def transcrire(chemin, langue):
            y, _ = librosa.load(chemin, sr=16000, mono=True)
            tmp = "data/_tmp_google.wav"
            sf.write(tmp, y, 16000, subtype="PCM_16")
            try:
                with sr.AudioFile(tmp) as source:
                    audio = reco.record(source)
                res = reco.recognize_google(audio, language=codes[langue], show_all=True)
            except Exception as e:
                print("   erreur Google :", e)
                return "", "", 0.0
            time.sleep(0.5)
            if not res or "alternative" not in res:
                return "", "", 0.0
            alt = res["alternative"][0]
            return alt.get("transcript", "").strip(), "", float(alt.get("confidence", 0.0))

        return transcrire

    import whisper
    modele = whisper.load_model(item, device="cpu", download_root="models/whisper")

    def transcrire(chemin, langue):
        r = modele.transcribe(chemin, fp16=False)
        segs = r["segments"]
        conf = float(np.exp(np.mean([s["avg_logprob"] for s in segs]))) if segs else 0.0
        return r["text"].strip(), r["language"], conf

    return transcrire


lignes = []
for item in ITEMS:
    moteur = "google" if item == "google" else "whisper"
    taille = "api" if item == "google" else item
    print(f"\n=== {moteur} / {taille} / jeu {JEU} ===")
    transcrire = charger(item)
    for r in tests.itertuples():
        debut = time.perf_counter()
        texte, langue_detectee, conf = transcrire(r.fichier, r.langue)
        duree = time.perf_counter() - debut
        ref = normaliser(r.texte_reference)
        hyp = normaliser(texte) or "[vide]"
        wer = jiwer.wer(ref, hyp)
        lignes.append({
            "moteur": moteur,
            "taille": taille,
            "id": r.id,
            "fichier": r.fichier,
            "langue": r.langue,
            "snr_cible": getattr(r, "snr_cible", "propre"),
            "reference": r.texte_reference,
            "transcription": texte,
            "langue_detectee": langue_detectee,
            "confiance": round(conf, 3),
            "wer": round(wer, 3),
            "temps_s": round(duree, 2),
        })
    sous = [x for x in lignes if x["moteur"] == moteur and x["taille"] == taille]
    print("WER moyen :", round(np.mean([x["wer"] for x in sous]), 3))

df = pd.DataFrame(lignes)
df["langue_ok"] = (df["langue_detectee"] == df["langue"]).astype(float)
df.loc[df["moteur"] == "google", "langue_ok"] = np.nan
df.to_csv(f"results/stt_details_{JEU}.csv", index=False, encoding="utf-8-sig")

resume = (
    df.groupby(["moteur", "taille", "langue"])
    .agg(wer_moyen=("wer", "mean"), confiance=("confiance", "mean"),
         temps_moyen_s=("temps_s", "mean"), langue_ok=("langue_ok", "mean"))
    .round(3)
    .reset_index()
)
resume.to_csv(f"results/stt_resume_{JEU}.csv", index=False, encoding="utf-8-sig")

print("\n===== RÉSUMÉ =====")
print(resume.to_string(index=False))