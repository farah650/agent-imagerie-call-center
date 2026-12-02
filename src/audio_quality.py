from pathlib import Path

import librosa
import numpy as np
import pandas as pd

SR = 16000
SEUIL_BON = 15.0        # SNR >= 15 dB : audio bon
SEUIL_DEGRADE = 8.0     # 8 à 15 dB : dégradé (confirmer / redemander)


def estimer_snr(chemin):
    """Retourne (snr_en_dB, durée_en_secondes) estimés sans signal de référence."""
    y, _ = librosa.load(chemin, sr=SR, mono=True)
    duree = len(y) / SR
    if duree < 0.3:
        return 0.0, duree
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    p = rms ** 2
    bruit = np.percentile(p, 10) + 1e-12
    signal = np.percentile(p, 90) + 1e-12
    snr = 10 * np.log10(signal / bruit)
    return float(np.clip(snr, 0, 60)), duree


def qualite(snr):
    if snr >= SEUIL_BON:
        return "bon"
    if snr >= SEUIL_DEGRADE:
        return "dégradé"
    return "inexploitable"


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    propres = pd.read_csv("data/audio_tests.csv", encoding="utf-8-sig", keep_default_na=False)
    propres["snr_cible"] = "propre"
    bruites = pd.read_csv("data/audio_tests_noisy.csv", encoding="utf-8-sig", keep_default_na=False)
    bruites["snr_cible"] = bruites["snr_cible"].astype(str)
    tous = pd.concat([propres, bruites], ignore_index=True)

    snrs, durees, quals = [], [], []
    for chemin in tous["fichier"]:
        snr, duree = estimer_snr(chemin)
        snrs.append(round(snr, 1))
        durees.append(round(duree, 2))
        quals.append(qualite(snr))
    tous["snr_estime"] = snrs
    tous["duree_s"] = durees
    tous["qualite"] = quals

    tous.to_csv("results/audio_quality.csv", index=False, encoding="utf-8-sig")
    print(tous.groupby("snr_cible")["snr_estime"].agg(["count", "mean", "min", "max"]).round(1))
    print()
    print(pd.crosstab(tous["snr_cible"], tous["qualite"]))