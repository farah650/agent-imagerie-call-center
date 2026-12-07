import json
import re
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
LOGS = RACINE / "logs"
RE_TEL = re.compile(r"(?<!\d)(?:\+?216[\s.-]?)?(?:\d[\s.-]?){7}\d(?!\d)")
RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def masquer(texte, noms=()):
    """Remplace téléphones, e-mails et noms du patient par des étiquettes."""
    t = RE_EMAIL.sub("[EMAIL]", texte)
    t = RE_TEL.sub("[TEL]", t)
    for nom in noms:
        for morceau in (nom or "").split():
            if len(morceau) > 1:
                t = re.sub(re.escape(morceau), "[NOM]", t, flags=re.I)
    return t


def ecrire(appel_id, evenement, noms=()):
    """Ajoute une ligne au journal logs/appels.jsonl (texte masqué)."""
    LOGS.mkdir(exist_ok=True)
    ligne = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "appel": appel_id}
    for k, v in evenement.items():
        ligne[k] = masquer(v, noms) if isinstance(v, str) else v
    with open(LOGS / "appels.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")