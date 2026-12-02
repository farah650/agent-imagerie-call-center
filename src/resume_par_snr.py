from pathlib import Path

import pandas as pd

det = pd.read_csv("results/stt_details_noisy.csv", encoding="utf-8-sig", keep_default_na=False)
det["snr_cible"] = det["snr_cible"].astype(str)
det["langue_ok"] = pd.to_numeric(det["langue_ok"], errors="coerce")

# --- Tableau 1 : WER par niveau de bruit cible ---
t1 = det.pivot_table(index=["moteur", "taille", "langue"], columns="snr_cible",
                     values="wer", aggfunc="mean").round(3)
print("===== WER moyen par SNR cible (dB) =====")
print(t1.to_string())

# --- Tableau 2 : langue détectée correctement (Whisper) par SNR cible ---
w = det[det["moteur"] == "whisper"]
t2 = w.pivot_table(index=["taille", "langue"], columns="snr_cible",
                   values="langue_ok", aggfunc="mean").round(3)
print("\n===== Langue détectée correctement (Whisper) par SNR cible =====")
print(t2.to_string())

# --- Tableau 3 : WER selon la qualité estimée par audio_quality.py ---
if Path("results/audio_quality.csv").exists():
    q = pd.read_csv("results/audio_quality.csv", encoding="utf-8-sig", keep_default_na=False)
    q = q[["fichier", "snr_estime", "qualite"]]
    m = det.merge(q, on="fichier", how="left")
    t3 = m.pivot_table(index=["moteur", "taille", "langue"], columns="qualite",
                       values="wer", aggfunc="mean").round(3)
    print("\n===== WER selon la qualité estimée (bon / dégradé / inexploitable) =====")
    print(t3.to_string())
    print("\nNombre d'audios par qualité :")
    print(q["qualite"].value_counts().to_string())
    t3.to_csv("results/stt_par_qualite.csv", encoding="utf-8-sig")
else:
    print("\nLancez d'abord : python src\\audio_quality.py")

t1.to_csv("results/stt_par_snr.csv", encoding="utf-8-sig")
t2.to_csv("results/stt_langue_par_snr.csv", encoding="utf-8-sig")