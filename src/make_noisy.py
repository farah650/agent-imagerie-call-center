from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

SR = 16000
tests = pd.read_csv("data/audio_tests.csv", encoding="utf-8-sig", keep_default_na=False)
Path("data/audio_noisy").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(42)

rows = []
for r in tests.itertuples():
    y, _ = librosa.load(r.fichier, sr=SR, mono=True)
    p_sig = np.mean(y ** 2)
    for snr_db in (20, 10, 0):
        p_noise = p_sig / (10 ** (snr_db / 10))
        bruit = rng.normal(0, np.sqrt(p_noise), size=y.shape)
        z = np.clip(y + bruit, -1.0, 1.0)
        sortie = f"data/audio_noisy/{r.id}_{r.langue}_snr{snr_db}.wav"
        sf.write(sortie, z, SR)
        rows.append({
            "id": r.id,
            "fichier": sortie,
            "langue": r.langue,
            "texte_reference": r.texte_reference,
            "intention": r.intention,
            "exam_id": r.exam_id,
            "snr_cible": snr_db,
        })

pd.DataFrame(rows).to_csv("data/audio_tests_noisy.csv", index=False, encoding="utf-8-sig")
print("Audios bruités générés :", len(rows))