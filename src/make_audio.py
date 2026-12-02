import time
from pathlib import Path

import pandas as pd
from gtts import gTTS

ph = pd.read_csv("data/phrases.csv", encoding="utf-8-sig", keep_default_na=False)
Path("data/audio_in").mkdir(parents=True, exist_ok=True)

plan = [
    ("prise_rdv", 6),
    ("dispo_examen", 2),
    ("rdv_existant", 1),
    ("info_generale", 1),
    ("dispo_medecin", 1),
]

sel = []
for langue in ["fr", "en"]:
    sub = ph[ph["langue"] == langue]
    for intention, n in plan:
        sel.append(sub[sub["intention"] == intention].sample(n, random_state=42))
    sel.append(sub[sub["frustre"] == 1].sample(1, random_state=42))
sel = pd.concat(sel).reset_index(drop=True)

tests = []
for r in sel.itertuples():
    fichier = f"data/audio_in/{r.id}_{r.langue}.mp3"
    try:
        gTTS(text=r.texte, lang=r.langue).save(fichier)
        print("OK     ", fichier)
    except Exception as e:
        print("ERREUR ", fichier, "->", e)
        continue
    tests.append({
        "id": r.id,
        "fichier": fichier,
        "langue": r.langue,
        "texte_reference": r.texte,
        "intention": r.intention,
        "exam_id": r.exam_id,
    })
    time.sleep(1)

pd.DataFrame(tests).to_csv("data/audio_tests.csv", index=False, encoding="utf-8-sig")
print("Audios générés :", len(tests))