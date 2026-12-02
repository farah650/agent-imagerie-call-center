import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

SEUIL = 0.85   # en dessous : clarification ou LLM
Path("results").mkdir(exist_ok=True)

cat = pd.read_csv("data/catalogue.csv", encoding="utf-8-sig", keep_default_na=False)
tests = pd.read_csv("data/test_examens.csv", encoding="utf-8-sig", keep_default_na=False)
NOMS = dict(zip(cat["exam_id"], cat["nom_fr"]))


# ---------- Étape 1 : normalisation ----------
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
    """Tokens de la phrase pour chercher la région : on retire « côté » (qui ressemble à « côtes »)."""
    t = re.sub(r"\bdeux cotes\b|\bboth sides\b", " ", t)
    t = re.sub(r"\bcote\b", " ", t)
    return tokens(t)


# ---------- Étape 2 : filtre A (modalité) ----------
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
    # 1. « arthro » d'abord (avec ou sans fautes), sinon « CT arthro... » serait pris pour un scanner
    if any(len(w) >= 6 and fuzz.ratio(w[:6], "arthro") >= 80 for w in mots):
        exact = any(w.startswith("arthro") for w in mots)
        if re.search(r"\b(irm|mri|mr)\b", t):
            return "Arthro-IRM", not exact
        return "Arthroscanner", not exact
    # 2. recherche exacte par expressions
    for mod, motifs in MODALITES.items():
        if any(re.search(m, t) for m in motifs):
            return mod, False
    # 3. repli : recherche floue (fautes de frappe), mots de 4 lettres ou plus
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


# ---------- Étape 3 : filtre B (région) ----------
REGIONS = {}
for mod, g in cat.groupby("modalite"):
    REGIONS[mod] = {r.region: (tokens(r.region), tokens(r.region_en)) for r in g.itertuples()}


def score_token(tok, tokens_phrase):
    if len(tok) <= 4:                       # mots courts : exact, pluriel accepté
        ok = tok in tokens_phrase or (tok + "s") in tokens_phrase \
            or (tok.endswith("s") and tok[:-1] in tokens_phrase)
        return 100.0 if ok else 0.0
    meilleur = 0.0
    for p in tokens_phrase:
        s = fuzz.ratio(tok, p)
        if len(p) >= 5 and p.startswith(tok[:5]):   # abdomen / abdominale
            s = max(s, 90.0)
        meilleur = max(meilleur, s)
    return meilleur


def score_region(tokens_region, tokens_phrase):
    if not tokens_region:
        return 0.0
    return sum(score_token(t, tokens_phrase) for t in tokens_region) / len(tokens_region) / 100.0


# ---------- Pipeline complet ----------
def identifier(texte):
    t = normaliser(texte)
    mod, flou = detecter_modalite(t)
    if mod is None:
        return {"exam_id": None, "conf": 0.0, "action": "clarifier", "raison": "modalite_absente"}

    tp = tokens_phrase_region(t)
    classement = []
    for region, (tf, te) in REGIONS[mod].items():
        s = max(score_region(tf, tp), score_region(te, tp))
        classement.append((s, len(tf), region))
    # parmi les régions bien reconnues (>= 0,85), on prend la plus précise (le plus de mots)
    classement.sort(key=lambda x: (x[0] >= 0.85, x[1] if x[0] >= 0.85 else 0, x[0]), reverse=True)
    s_best, _, region = classement[0]

    lignes = cat[(cat["modalite"] == mod) & (cat["region"] == region)]
    conf = s_best
    raisons = []
    if flou:
        conf *= 0.9
        raisons.append("modalite_floue")

    # côté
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

    # injection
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
            "raison": ",".join(raisons)}


# ---------- Recherche floue simple (comparaison) ----------
CHOIX, IDS = [], []
for r in cat.itertuples():
    CHOIX += [normaliser(r.nom_fr), normaliser(r.nom_en)]
    IDS += [r.exam_id, r.exam_id]


def naif(scorer):
    def f(texte):
        m = process.extractOne(normaliser(texte), CHOIX, scorer=scorer)
        return {"exam_id": IDS[m[2]], "conf": 1.0, "action": "ok", "raison": ""}
    return f


METHODES = {
    "flou_token_set_ratio": naif(fuzz.token_set_ratio),
    "flou_WRatio": naif(fuzz.WRatio),
    "flou_token_sort_ratio": naif(fuzz.token_sort_ratio),
    "pipeline_gazetteer": identifier,
}

# ---------- Évaluation ----------
resume, details = [], []
for nom, f in METHODES.items():
    for jeu, sous in tests.groupby("jeu", sort=False):
        debut = time.perf_counter()
        sorties = [f(t) for t in sous["texte"]]
        ms = (time.perf_counter() - debut) * 1000 / len(sous)
        vrais = sous["exam_id"].tolist()
        bons = [s["exam_id"] == v for s, v in zip(sorties, vrais)]
        repondus = [s["action"] == "ok" for s in sorties]
        n = len(sous)
        bons_repondus = sum(b and r for b, r in zip(bons, repondus))
        nb_rep = sum(repondus)
        resume.append({
            "methode": nom, "jeu": jeu, "nb_phrases": n,
            "accuracy_top1": round(bons_repondus / n, 3),
            "accuracy_si_reponse": round(bons_repondus / nb_rep, 3) if nb_rep else 0.0,
            "accuracy_meilleur_choix": round(sum(bons) / n, 3),
            "part_clarification_ou_llm": round(1 - nb_rep / n, 3),
            "temps_ms_par_phrase": round(ms, 2),
        })
        for (_, r), s, b in zip(sous.iterrows(), sorties, bons):
            details.append({"methode": nom, "jeu": jeu, "langue": r["langue"], "texte": r["texte"],
                            "exam_attendu": r["exam_id"], "exam_predit": s["exam_id"],
                            "correct": int(b), "action": s["action"], "conf": s["conf"],
                            "raison": s["raison"]})

res = pd.DataFrame(resume)
det = pd.DataFrame(details)
res.to_csv("results/exam_identification_resume.csv", index=False, encoding="utf-8-sig")
det.to_csv("results/exam_identification_details.csv", index=False, encoding="utf-8-sig")

print("===== RÉSUMÉ =====")
print(res.to_string(index=False))

p = det[det["methode"] == "pipeline_gazetteer"]
print("\n===== PIPELINE : RAISONS DES CLARIFICATIONS =====")
print(p[p["action"] == "clarifier"]["raison"].value_counts().to_string())

print("\n===== PIPELINE : ERREURS SUR LES JEUX bruite ET manuel =====")
for jeu in ["bruite", "manuel"]:
    err = p[(p["jeu"] == jeu) & (p["correct"] == 0)]
    print(f"\n--- {jeu} ({len(err)} erreurs sur {len(p[p['jeu'] == jeu])}) ---")
    for r in err.head(8).itertuples():
        attendu = NOMS.get(r.exam_attendu, "?")
        predit = NOMS.get(r.exam_predit, "aucun")
        print(f"  {r.texte[:60]}\n     attendu : {attendu} | prédit : {predit} "
              f"| conf {r.conf} | {r.action} {r.raison}")