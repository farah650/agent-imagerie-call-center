import os

# les modèles se téléchargent dans le projet (D:), pas sur C:
os.environ["HF_HOME"] = os.path.abspath("models/hf")

import re
import sys
import time
from pathlib import Path

import pandas as pd
import sacrebleu
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

ITEMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["marian", "marian_norm", "nllb"]
Path("results").mkdir(exist_ok=True)

ph = pd.read_csv("data/phrases.csv", encoding="utf-8-sig", keep_default_na=False)
cat = pd.read_csv("data/catalogue.csv", encoding="utf-8-sig", keep_default_na=False)

# ---------- Jeu A : paires FR/EN parallèles (même ordre dans phrases.csv) ----------
groupes = [
    ("rdv_existant", (ph["intention"] == "rdv_existant")),
    ("info_generale", (ph["intention"] == "info_generale")),
    ("dispo_medecin", (ph["intention"] == "dispo_medecin")),
    ("hors_perimetre", (ph["intention"] == "hors_perimetre") & (ph["frustre"] == 0)),
    ("frustration", (ph["frustre"] == 1)),
]
paires = []
for nom, masque in groupes:
    fr = ph[masque & (ph["langue"] == "fr")]["texte"].tolist()
    en = ph[masque & (ph["langue"] == "en")]["texte"].tolist()
    assert len(fr) == len(en), f"groupe {nom} : longueurs différentes"
    paires += list(zip(fr, en))
jeu_a = pd.DataFrame(paires, columns=["fr", "ref_en"])

# ---------- Jeu B : phrases avec un examen, à vérifier par mots-clés ----------
jeu_b = ph[(ph["langue"] == "fr") & (ph["intention"].isin(["prise_rdv", "dispo_examen"]))]
jeu_b = jeu_b.merge(cat[["exam_id", "region_en"]], on="exam_id", how="left").reset_index(drop=True)

MOD_EN = {
    "Radiographie": [r"x-?\s?ray", r"radiograph"],
    "Scanner": [r"\bct\b", r"\bscan", r"tomograph"],
    "IRM": [r"\bmri\b", r"magnetic resonance"],
    "Échographie": [r"ultrasound", r"sonograph", r"echograph"],
    "Mammographie": [r"mammogra"],
    "Densitométrie": [r"densit", r"dexa"],
    "Arthro-IRM": [r"arthro"],
    "Arthroscanner": [r"arthro"],
}
SIDE_EN = {"gauche": [r"\bleft\b"], "droite": [r"\bright\b"], "bilatéral": [r"bilateral", r"both"]}


def contient(texte, motifs):
    return any(re.search(m, texte) for m in motifs)


def verifier(texte_en, ligne):
    t = texte_en.lower()
    mod_ok = contient(t, MOD_EN.get(ligne.modalite, []))
    mots = [w for w in re.sub(r"[()]", " ", ligne.region_en.lower()).split() if len(w) > 3]
    region_ok = all(w[:4] in t for w in mots)
    side_ok = True if ligne.lateralite == "NA" else contient(t, SIDE_EN[ligne.lateralite])
    return mod_ok, region_ok, side_ok


# ---------- Normalisation avant traduction ----------
def normaliser_fr(texte):
    """Remplace le mot familier « radio » par « radiographie »."""
    return re.sub(r"\bradio\b", "radiographie", texte, flags=re.IGNORECASE)


# ---------- Moteurs de traduction ----------
_cache = {}


def charger_marian():
    if "marian" not in _cache:
        from transformers import MarianMTModel, MarianTokenizer
        nom = "Helsinki-NLP/opus-mt-fr-en"
        tok = MarianTokenizer.from_pretrained(nom)
        mod = MarianMTModel.from_pretrained(nom)

        def f(t):
            b = tok([t], return_tensors="pt", padding=True, truncation=True, max_length=128)
            out = mod.generate(**b, num_beams=4, max_new_tokens=128)
            return tok.decode(out[0], skip_special_tokens=True)

        _cache["marian"] = f
    return _cache["marian"]


def charger_nllb():
    if "nllb" not in _cache:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        nom = "facebook/nllb-200-distilled-600M"
        tok = AutoTokenizer.from_pretrained(nom, src_lang="fra_Latn")
        mod = AutoModelForSeq2SeqLM.from_pretrained(nom)
        bos = tok.convert_tokens_to_ids("eng_Latn")

        def f(t):
            b = tok(t, return_tensors="pt", truncation=True, max_length=128)
            out = mod.generate(**b, forced_bos_token_id=bos, num_beams=4, max_new_tokens=128)
            return tok.batch_decode(out, skip_special_tokens=True)[0]

        _cache["nllb"] = f
    return _cache["nllb"]


def charger(item):
    if item == "marian":
        return charger_marian()
    if item == "marian_norm":
        base = charger_marian()
        return lambda t: base(normaliser_fr(t))
    if item == "nllb":
        return charger_nllb()
    if item == "nllb_norm":
        base = charger_nllb()
        return lambda t: base(normaliser_fr(t))
    raise ValueError(f"moteur inconnu : {item} (choix : marian, marian_norm, nllb, nllb_norm)")


def mesurer(f, texte):
    debut = time.perf_counter()
    hyp = f(texte)
    return hyp, time.perf_counter() - debut


resume, details = [], []
for item in ITEMS:
    print(f"\n=== {item} ===")
    f = charger(item)
    vides = 0

    # jeu A
    hyps_a, temps = [], []
    for r in jeu_a.itertuples():
        hyp, dt = mesurer(f, r.fr)
        hyps_a.append(hyp)
        temps.append(dt)
        vides += int(hyp == "")
    bleu = sacrebleu.corpus_bleu(hyps_a, [jeu_a["ref_en"].tolist()]).score
    chrf = sacrebleu.corpus_chrf(hyps_a, [jeu_a["ref_en"].tolist()]).score
    for fr, ref, hyp in zip(jeu_a["fr"], jeu_a["ref_en"], hyps_a):
        details.append({"moteur": item, "jeu": "A", "fr": fr, "reference": ref, "traduction": hyp})

    # jeu B
    mods, regs, sides, alls = [], [], [], []
    for r in jeu_b.itertuples():
        hyp, dt = mesurer(f, r.texte)
        temps.append(dt)
        vides += int(hyp == "")
        m, g, s = verifier(hyp, r)
        mods.append(m)
        regs.append(g)
        sides.append(s)
        alls.append(m and g and s)
        details.append({"moteur": item, "jeu": "B", "fr": r.texte, "reference": "",
                        "traduction": hyp, "mod_ok": m, "region_ok": g, "side_ok": s})

    resume.append({
        "moteur": item,
        "bleu": round(bleu, 1),
        "chrf": round(chrf, 1),
        "modalite_ok": round(sum(mods) / len(mods), 3),
        "region_ok": round(sum(regs) / len(regs), 3),
        "cote_ok": round(sum(sides) / len(sides), 3),
        "examen_complet_ok": round(sum(alls) / len(alls), 3),
        "temps_moyen_s": round(sum(temps) / len(temps), 2),
        "traductions_vides": vides,
    })
    print("   examen complet conservé :", resume[-1]["examen_complet_ok"],
          "| temps moyen :", resume[-1]["temps_moyen_s"], "s")

res = pd.DataFrame(resume)
det = pd.DataFrame(details)
res.to_csv("results/translation_resume.csv", index=False, encoding="utf-8-sig")
det.to_csv("results/translation_details.csv", index=False, encoding="utf-8-sig")

print("\n===== RÉSUMÉ =====")
print(res.to_string(index=False))

print("\n===== EXEMPLES D'ERREURS SUR L'EXAMEN (jeu B) =====")
for item in ITEMS:
    sous = det[(det["moteur"] == item) & (det["jeu"] == "B")].copy()
    ok = sous["mod_ok"].astype(bool) & sous["region_ok"].astype(bool) & sous["side_ok"].astype(bool)
    sous = sous[~ok].head(4)
    print(f"\n--- {item} ---")
    for r in sous.itertuples():
        print(f"  FR : {r.fr}\n  EN : {r.traduction}")