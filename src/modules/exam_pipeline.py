import re
import unicodedata
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

SEUIL = 0.85   # en dessous : clarification ou LLM
RACINE = Path(__file__).resolve().parents[2]
cat = pd.read_csv(RACINE / "data" / "catalogue.csv", encoding="utf-8-sig", keep_default_na=False)
NOMS = dict(zip(cat["exam_id"], cat["nom_fr"]))


# ---------- Normalisation ----------
def normaliser(texte):
    t = texte.lower().replace("’", "'").replace("œ", "oe")
    t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
    t = re.sub(r"\bradio\b", "radiographie", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


STOP = {"de", "du", "des", "la", "le", "les", "l", "d", "et", "of", "the", "and", "a", "an",
        "un", "une", "pour", "avec", "sans"}


def tokens(texte):
    return [w for w in normaliser(texte).split() if w not in STOP]


def tokens_phrase_region(t):
    """Tokens pour chercher la région : on retire « côté » (qui ressemble à « côtes »)."""
    t = re.sub(r"\bdeux cotes\b|\bboth sides\b", " ", t)
    t = re.sub(r"\bcote\b", " ", t)
    return tokens(t)


# ---------- Filtre A : modalité ----------
MODALITES = {
    "Densitométrie": [r"densitometr\w*", r"bone densit\w*", r"\bdexa\b"],
    "Mammographie": [r"mammograph\w*", r"\bmammo\b", r"mammogram"],
    "Échographie": [r"echograph\w*", r"\becho\b", r"ultrason\w*", r"ultrasound", r"sonograph\w*"],
    "Radiographie": [r"radiograph\w*", r"\bx ?ray\b", r"rayons x"],
    "IRM": [r"\birm\b", r"\bmri\b", r"resonance magnetique", r"magnetic resonance"],
    "Scanner": [r"\bscanner\b", r"\bscan\b", r"\btdm\b", r"\bct\b", r"tomodensitometrie"],
}
MOTS_FLOUS = {
    "scanner": "Scanner", "radiographie": "Radiographie", "radio": "Radiographie",
    "echographie": "Échographie", "ultrasound": "Échographie", "ultrason": "Échographie",
    "mammographie": "Mammographie", "mammogram": "Mammographie",
    "densitometrie": "Densitométrie",
}


def detecter_modalite(t):
    mots = t.split()
    if any(len(w) >= 6 and fuzz.ratio(w[:6], "arthro") >= 80 for w in mots):
        exact = any(w.startswith("arthro") for w in mots)
        if re.search(r"\b(irm|mri|mr)\b", t):
            return "Arthro-IRM", not exact
        return "Arthroscanner", not exact
    for mod, motifs in MODALITES.items():
        if any(re.search(m, t) for m in motifs):
            return mod, False
    for w in mots:
        if len(w) >= 4:
            m = process.extractOne(w, list(MOTS_FLOUS), scorer=fuzz.ratio, score_cutoff=80)
            if m:
                return MOTS_FLOUS[m[0]], True
    return None, False


def detecter_cote(t):
    if re.search(r"bilateral\w*|deux cotes|both sides|deux seins|des deux", t):
        return "bilatéral"
    if re.search(r"\bgauche\b|\bleft\b", t):
        return "gauche"
    if re.search(r"\bdroite?\b|\bright\b", t):
        return "droite"
    for w in t.split():
        if len(w) >= 5:
            m = process.extractOne(w, ["gauche", "droite", "left", "right"],
                                   scorer=fuzz.ratio, score_cutoff=80)
            if m:
                return {"gauche": "gauche", "left": "gauche",
                        "droite": "droite", "right": "droite"}[m[0]]
    return None


def detecter_injection(t):
    present = bool(re.search(r"injection|injecte|contraste|contrast", t))
    if not present:
        for w in t.split():
            if len(w) >= 6 and process.extractOne(w, ["injection", "contraste", "contrast"],
                                                  scorer=fuzz.ratio, score_cutoff=80):
                present = True
                break
    if not present:
        return None
    return 0 if re.search(r"\b(sans|without)\b", t) else 1


# ---------- Filtre B : région ----------
REGIONS = {}
for _mod, _g in cat.groupby("modalite"):
    REGIONS[_mod] = {r.region: (tokens(r.region), tokens(r.region_en)) for r in _g.itertuples()}


def score_token(tok, tokens_phrase):
    if len(tok) <= 4:
        ok = tok in tokens_phrase or (tok + "s") in tokens_phrase \
            or (tok.endswith("s") and tok[:-1] in tokens_phrase)
        return 100.0 if ok else 0.0
    meilleur = 0.0
    for p in tokens_phrase:
        s = fuzz.ratio(tok, p)
        if len(p) >= 5 and p.startswith(tok[:5]):
            s = max(s, 90.0)
        meilleur = max(meilleur, s)
    return meilleur


def score_region(tokens_region, tokens_phrase):
    if not tokens_region:
        return 0.0
    return sum(score_token(t, tokens_phrase) for t in tokens_region) / len(tokens_region) / 100.0


def _ids(mod, region):
    return cat[(cat["modalite"] == mod) & (cat["region"] == region)]["exam_id"].tolist()


# ---------- Pipeline complet ----------
def analyser(texte):
    """Retourne {exam_id, conf, action ('ok' ou 'clarifier'), raison, candidats}."""
    t = normaliser(texte)
    tp = tokens_phrase_region(t)
    mod, flou = detecter_modalite(t)

    if mod is None:
        classement = []
        for m, regions in REGIONS.items():
            for region, (tf, te) in regions.items():
                s = max(score_region(tf, tp), score_region(te, tp))
                classement.append((s, len(tf), m, region))
        classement.sort(key=lambda x: (x[0], x[1]), reverse=True)
        candidats = []
        for s, _, m, region in classement[:3]:
            if s >= 0.6:
                candidats += _ids(m, region)
        return {"exam_id": None, "conf": 0.0, "action": "clarifier",
                "raison": "modalite_absente", "candidats": sorted(set(candidats))[:8]}

    classement = []
    for region, (tf, te) in REGIONS[mod].items():
        s = max(score_region(tf, tp), score_region(te, tp))
        classement.append((s, len(tf), region))
    classement.sort(key=lambda x: (x[0] >= 0.85, x[1] if x[0] >= 0.85 else 0, x[0]), reverse=True)
    s_best, _, region = classement[0]

    lignes = cat[(cat["modalite"] == mod) & (cat["region"] == region)]
    candidats = _ids(mod, region)
    if s_best < 0.85 and len(classement) > 1:
        candidats += _ids(mod, classement[1][2])
    candidats = sorted(set(candidats))[:8]

    conf = s_best
    raisons = []
    if flou:
        conf *= 0.9
        raisons.append("modalite_floue")

    cote = detecter_cote(t)
    cotes_dispo = set(lignes["lateralite"])
    if cotes_dispo != {"NA"}:
        if cote in cotes_dispo:
            lignes_c = lignes[lignes["lateralite"] == cote]
        else:
            lignes_c = lignes[lignes["lateralite"] == sorted(cotes_dispo)[0]]
            conf *= 0.5
            raisons.append("cote_manquant")
    else:
        lignes_c = lignes

    inj = detecter_injection(t)
    inj_dispo = set(int(x) for x in lignes_c["injection"])
    if inj is None:
        if inj_dispo == {0, 1}:
            choisi = 0
            conf *= 0.92
            raisons.append("injection_non_precisee")
        else:
            choisi = list(inj_dispo)[0]
    elif inj in inj_dispo:
        choisi = inj
    else:
        choisi = list(inj_dispo)[0]
        conf *= 0.7
        raisons.append("injection_non_prevue")
    ligne = lignes_c[lignes_c["injection"] == choisi].iloc[0]

    if s_best < 0.6:
        raisons.append("hors_catalogue")
    action = "ok" if conf >= SEUIL and s_best >= 0.6 else "clarifier"
    if action == "clarifier" and not raisons:
        raisons.append("region_incertaine")
    return {"exam_id": ligne["exam_id"], "conf": round(conf, 3), "action": action,
            "raison": ",".join(raisons), "candidats": candidats}