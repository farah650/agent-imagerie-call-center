import re

from modules import exam_pipeline as pipe

QUESTIONS = {
    "implant": {
        "fr": "Pour votre sécurité : avez-vous un stimulateur cardiaque, une pompe, une prothèse ou un implant métallique ?",
        "en": "For your safety: do you have a pacemaker, a pump, a prosthesis or a metal implant?",
    },
    "enceinte": {
        "fr": "Pour votre sécurité : êtes-vous enceinte, ou y a-t-il une possibilité que vous le soyez ?",
        "en": "For your safety: are you pregnant, or could you possibly be pregnant?",
    },
    "allergie": {
        "fr": "Avez-vous déjà eu une allergie à un produit de contraste ou à l'iode ?",
        "en": "Have you ever had an allergy to a contrast agent or to iodine?",
    },
}
RE_NON = re.compile(r"\bnon\b|\bno\b|\bnope\b|pas du tout|jamais|never", re.I)
RE_OUI = re.compile(r"\boui\b|\bouais\b|\byes\b|\byeah\b", re.I)


def questions_pour(exam_id):
    """Liste des questions de sécurité selon la modalité et l'injection."""
    ligne = pipe.cat[pipe.cat["exam_id"] == exam_id].iloc[0]
    mod, inj = ligne["modalite"], int(ligne["injection"])
    q = []
    if mod in ("IRM", "Arthro-IRM"):
        q.append("implant")
    if mod in ("Scanner", "Arthroscanner", "Radiographie", "Mammographie", "Densitométrie"):
        q.append("enceinte")
    if inj == 1 or mod in ("Arthro-IRM", "Arthroscanner"):
        q.append("allergie")
    return q


class ScriptSecurite:
    """Déroule les questions une par une. Toute réponse positive ou incomprise deux fois : transfert humain."""

    def __init__(self, exam_id, langue):
        self.langue = langue
        self.q = questions_pour(exam_id)
        self.i = 0
        self.essais = 0

    def a_des_questions(self):
        return bool(self.q)

    def question(self):
        return QUESTIONS[self.q[self.i]][self.langue]

    def repondre(self, texte):
        """Retourne 'suite', 'termine', 'repeter', 'positif' ou 'incompris'."""
        if RE_NON.search(texte):
            oui = False
        elif RE_OUI.search(texte):
            oui = True
        else:
            self.essais += 1
            return "incompris" if self.essais >= 2 else "repeter"
        self.essais = 0
        if oui:
            return "positif"
        self.i += 1
        return "termine" if self.i >= len(self.q) else "suite"