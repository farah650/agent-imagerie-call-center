import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as DelaiDepasse
from datetime import date, timedelta

from modules import agenda, llm, rag
from modules import exam_pipeline as pipe
from modules.frustration import est_frustre
from modules.securite import contenu_medical
from modules.securite_examen import ScriptSecurite

_ident = {}
CHAINE = ["groq:openai/gpt-oss-20b"]   # modèles rapides seulement
PAUSE_PANNE = 10   # secondes pendant lesquelles un modèle en échec est ignoré
_pool = ThreadPoolExecutor(max_workers=4)
DELAIS = {"groq": 5, "gemini": 6, "ollama": 12}      # secondes d'attente maximum par modèle


def detecter_langue(texte):
    """Langue du premier message (fr ou en). Le pipeline final utilise XLM-RoBERTa (étape 4)."""
    if "i" not in _ident:
        from langid.langid import LanguageIdentifier, model
        ident = LanguageIdentifier.from_modelstring(model, norm_probs=True)
        ident.set_languages(["fr", "en"])
        _ident["i"] = ident
    return _ident["i"].classify(texte)[0]


TXT = {
    "fr": {
        "accueil": "Bonjour, je suis l'assistant du centre d'imagerie. Quel examen souhaitez-vous réserver ?",
        "demande_examen": ["Quel examen souhaitez-vous réserver ?", "Pour quel examen souhaitez-vous un rendez-vous ?", "Dites-moi quel examen vous souhaitez passer."],
        "preciser_examen": ["Pouvez-vous préciser l'examen souhaité ?", "Quel type d'examen vous faut-il : IRM, scanner, échographie ou radiographie ?", "Je n'ai pas bien saisi l'examen. De quoi avez-vous besoin ?"],
        "preciser_partie": ["Pour quelle partie du corps souhaitez-vous {modalite} ?", "{modalite} de quelle partie du corps ?"],
        "demande_cote": ["De quel côté : gauche ou droite ?", "C'est pour le côté gauche ou le côté droit ?", "Gauche ou droite ?"],
        "demande_injection": ["Avec ou sans injection ?", "L'examen est-il prévu avec ou sans injection ?", "Souhaitez-vous l'examen avec injection de produit, ou sans ?"],
        "confirmer_examen": "Souhaitez-vous bien : {examen} ?",
        "exam_ok": ["Très bien : {examen}.", "C'est noté : {examen}.", "D'accord, {examen}."],
        "propose_jour": ["Le premier jour disponible est {jour}. Cela vous convient ?", "Je peux vous proposer {jour}. Est-ce que ça vous va ?", "Le prochain jour libre est {jour}. Ce jour vous convient-il ?"],
        "propose_heures": ["Ce jour-là, j'ai {heures}. Quelle heure vous convient ?", "Il reste {heures}. Laquelle préférez-vous ?", "Voici les horaires libres : {heures}. Lequel choisissez-vous ?"],
        "jour_dispo": "Oui, {jour} est disponible.",
        "jour_indispo": "Désolé, je n'ai plus de disponibilité ce jour-là.",
        "demande_nom": ["Quel est votre nom ?", "À quel nom dois-je faire la réservation ?", "Pouvez-vous me donner votre nom, s'il vous plaît ?"],
        "demande_tel": ["Merci. Quel est votre numéro de téléphone ?", "Parfait. Pouvez-vous me donner votre numéro de téléphone ?", "Merci. Quel numéro de téléphone puis-je noter ?"],
        "recapitulatif": ["Je récapitule : {examen}, {creneau}, au nom de {nom}, téléphone {tel}. Est-ce correct ?", "Donc : {examen}, {creneau}, au nom de {nom}, téléphone {tel}. C'est bien cela ?", "Pour vérifier : {examen}, {creneau}, {nom}, téléphone {tel}. Je confirme ?"],
        "confirme": "C'est confirmé. Votre numéro de réservation est {num}... Merci et à bientôt.",
        "creneau_pris": ["Désolé, ce créneau vient d'être pris.", "Je suis désolé, quelqu'un vient de réserver ce créneau."],
        "aucun_creneau": "Je n'ai pas de créneau disponible pour cet examen. Je vous transfère vers un conseiller humain, merci de patienter quelques instants.",
        "escalade": "Je vous transfère vers un conseiller humain, merci de patienter quelques instants.",
        "info_inconnue": "Je n'ai pas cette information. Je vous transfère vers un conseiller humain, merci de patienter quelques instants.",
        "hors_sujet": ["Je peux vous aider à prendre un rendez-vous ou répondre à des questions sur le centre.", "Je peux réserver un examen ou renseigner sur le centre. Que souhaitez-vous ?"],
        "fin": "Avec plaisir. Bonne journée.",
        "securite_positive": "Pour votre sécurité, un conseiller humain doit vérifier ce point avant le rendez-vous. Je vous transfère, merci de patienter quelques instants.",
        "aide_accueil": ["Je n'ai pas bien compris l'examen. Précisez le type d'examen et la partie du corps.", "Excusez-moi, je n'ai pas saisi. Quel examen et pour quelle partie du corps ?"],
        "aide_confirmer_examen": ["Je n'ai pas compris. Répondez simplement par oui ou par non.", "Excusez-moi, est-ce un oui ou un non ?"],
        "aide_choix_jour": ["Je n'ai pas compris. Dites oui pour ce jour, non pour le jour suivant, ou citez un autre jour.", "Pardon. Ce jour vous convient-il ? Sinon, proposez-moi un autre jour."],
        "aide_choix_creneau": ["Je n'ai pas trouvé cette heure. Choisissez une heure de la liste, ou dites un autre jour.", "Cette heure n'est pas disponible. Pouvez-vous en choisir une dans la liste ?"],
        "aide_collecte_nom": ["Je n'ai pas bien saisi votre nom. Pouvez-vous le répéter ?", "Excusez-moi, pouvez-vous redire votre nom ?"],
        "aide_collecte_tel": ["J'ai compris {n} chiffres, il m'en faut 8. Redites votre numéro lentement, par groupes de deux chiffres.", "Il me manque des chiffres : j'en ai entendu {n} sur 8. Pouvez-vous répéter le numéro, doucement ?"],
        "aide_securite": ["Je n'ai pas compris. Répondez par oui ou par non.", "Excusez-moi, c'est un oui ou un non ?"],
        "aide_recapitulatif": ["Je n'ai pas compris. Dites oui pour confirmer, ou non pour changer le créneau.", "Pardon. Confirmez-vous ce rendez-vous : oui ou non ?"],
    },
    "en": {
        "accueil": "Hello, I am the virtual assistant of the imaging center. Which exam would you like to book?",
        "demande_examen": ["Which exam would you like to book?", "What exam do you need an appointment for?", "Tell me which exam you would like."],
        "preciser_examen": ["Could you specify the exam you need?", "Which type of exam: MRI, CT scan, ultrasound or X-ray?", "I did not catch the exam. What do you need?"],
        "preciser_partie": ["Which part of the body is the {modalite} for?", "{modalite}: for which part of the body?"],
        "demande_cote": ["Which side: left or right?", "Is it for the left or the right side?", "Left or right?"],
        "demande_injection": ["With or without injection?", "Is the exam planned with or without injection?", "Would you like it with a contrast injection, or without?"],
        "confirmer_examen": "Do you mean: {examen}?",
        "exam_ok": ["Great: {examen}.", "Noted: {examen}.", "All right, {examen}."],
        "propose_jour": ["The first available day is {jour}. Does that work for you?", "I can offer you {jour}. Does that suit you?", "The next free day is {jour}. Is that fine?"],
        "propose_heures": ["On that day I have {heures}. Which time suits you?", "The free times are {heures}. Which one would you like?", "I have {heures} available. Which do you prefer?"],
        "jour_dispo": "Yes, {jour} is available.",
        "jour_indispo": "Sorry, I have no availability on that day.",
        "demande_nom": ["What is your name?", "Under what name should I book?", "Could you give me your name, please?"],
        "demande_tel": ["Thank you. What is your phone number?", "Perfect. Could you give me your phone number?", "Thanks. Which phone number can I note?"],
        "recapitulatif": ["Let me summarize: {examen}, {creneau}, under the name {nom}, phone {tel}. Is that correct?", "So: {examen}, {creneau}, under the name {nom}, phone {tel}. Is that right?", "To check: {examen}, {creneau}, {nom}, phone {tel}. Shall I confirm?"],
        "confirme": "Confirmed. Your booking number is {num}... Thank you and see you soon.",
        "creneau_pris": ["Sorry, that slot has just been taken.", "I am sorry, someone just booked that slot."],
        "aucun_creneau": "I have no available slot for this exam. I am transferring you to a human advisor, please hold for a moment.",
        "escalade": "I am transferring you to a human advisor, please hold for a moment.",
        "info_inconnue": "I do not have that information. I am transferring you to a human advisor, please hold for a moment.",
        "hors_sujet": ["I can help you book an appointment or answer questions about the center.", "I can book an exam or give information about the center. What would you like?"],
        "fin": "You're welcome. Have a nice day.",
        "securite_positive": "For your safety, a human advisor must check this point before the appointment. I am transferring you, please hold for a moment.",
        "aide_accueil": ["I did not understand the exam. Please give the type of exam and the body part.", "Sorry, I did not catch that. Which exam, and for which body part?"],
        "aide_confirmer_examen": ["I did not understand. Please simply answer yes or no.", "Sorry, is that a yes or a no?"],
        "aide_choix_jour": ["I did not understand. Say yes for this day, no for the next day, or name another day.", "Sorry. Does this day suit you? If not, suggest another day."],
        "aide_choix_creneau": ["I could not find that time. Please pick a time from the list, or say another day.", "That time is not available. Could you pick one from the list?"],
        "aide_collecte_nom": ["I did not catch your name. Could you repeat it?", "Sorry, could you say your name again?"],
        "aide_collecte_tel": ["I understood {n} digits, I need 8. Please repeat your number slowly, in groups of two digits.", "I am missing some digits: I heard {n} out of 8. Could you repeat the number, slowly?"],
        "aide_securite": ["I did not understand. Please answer yes or no.", "Sorry, is that a yes or a no?"],
        "aide_recapitulatif": ["I did not understand. Say yes to confirm, or no to change the slot.", "Sorry. Do you confirm this appointment: yes or no?"],
    },
}


class Phrases(dict):
    """Phrases de l'agent : si la valeur est une liste, une variante est tirée au hasard."""
    def __getitem__(self, cle):
        v = super().__getitem__(cle)
        return random.choice(v) if isinstance(v, list) else v

    def get(self, cle, defaut=""):
        return self[cle] if cle in self else defaut


PROMPT = """Tu es l'assistant d'un centre d'imagerie médicale. Analyse le DERNIER message du patient (en français ou en anglais). Ne donne jamais d'avis médical.
Étape de la conversation : {etape}
Créneaux proposés : {creneaux}
Message du patient : « {texte} »

Réponds uniquement avec un objet JSON contenant exactement ces clés :
"intention" : "rdv" (veut un rendez-vous ou répond à une question de l'étape), "info" (question sur le centre : horaires, adresse, parking, documents, assurance, paiement, résultats, accessibilité, présence du médecin, examens disponibles), "oui", "non", "humain" (demande un conseiller humain), "medical" (question de santé ou de symptômes) ou "autre"
"examen" : l'examen cité par le patient, recopié tel quel, sinon null
"periode" : "matin" ou "apres_midi", sinon null
"nom" : nom donné par le patient, sinon null
"telephone" : numéro donné par le patient, sinon null
"question_patient" : true si le patient pose une question ou demande une précision au lieu de répondre à la question de l'étape, sinon false"""

PROMPT_NATUREL = """Tu es l'assistant vocal d'un centre d'imagerie médicale, au téléphone. Réécris le message ci-dessous avec tes propres mots, de façon naturelle, chaleureuse et courte (1 à 2 phrases), en {langue}.
Règles : garde exactement le même sens, la même question et les mêmes informations (jours, dates, heures, chiffres, noms), recopiés tels quels. N'ajoute aucune information et aucun avis médical. Réponds uniquement avec un objet JSON : {{"reponse": "ta phrase"}}
Dernier message du patient : « {texte} »
Message à réécrire : « {reference} »"""

RE_SALUT = re.compile(r"^(bonjour|salut|bonsoir|hello|hi|hey|good (morning|afternoon|evening))\b", re.I)
RE_HUMAIN = re.compile(r"vraie personne|conseiller|humain|real person|human|operator|opérateur", re.I)
RE_FRUSTRE = re.compile(r"marre|inutile|n'importe quoi|insupportable|useless|ridiculous|fed up|unbearable", re.I)
RE_MEDICAL = re.compile(r"douleur|vertige|dizzy|\bpain\b|dangereux|dangerous|\bgrave\b|serious|"
                        r"médicament|medication|symptôm|symptom", re.I)
RE_NON = re.compile(r"\bnon\b|\bno\b|\bnope\b|pas du tout|incorrect|\bwrong\b|\bfaux\b|pas correct", re.I)
RE_OUI = re.compile(r"\boui\b|\bouais\b|d'accord|correct|exact|c'est ça|c'est bon|parfait|\byes\b|"
                    r"\byeah\b|\bok\b|okay|\bsure\b|that's right|that's correct|\bfine\b", re.I)
RE_NOM_EXPLICITE = re.compile(r"je m'appelle|mon nom est|my name is", re.I)
ORDINAUX = [
    (1, r"\b(1|1er|1st|premier|première|premiere|first)\b"),
    (2, r"\b(2|2e|2nd|deuxième|deuxieme|second|seconde)\b"),
    (3, r"\b(3|3e|3rd|troisième|troisieme|third|dernier|last)\b"),
]
JOURS = {"lundi": 0, "mardi": 1, "mercredi": 2, "jeudi": 3, "vendredi": 4, "samedi": 5,
         "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5}


def nom_examen(exam_id, langue):
    ligne = pipe.cat[pipe.cat["exam_id"] == exam_id].iloc[0]
    return ligne["nom_fr"] if langue == "fr" else ligne["nom_en"]


MODALITES = [
    (r"scanner|\bct\b", "un scanner", "a CT scan"),
    (r"\birm\b|\bmri\b", "une IRM", "an MRI"),
    (r"échograph|echograph|ultrason|ultrasound", "une échographie", "an ultrasound"),
    (r"radiograph|x-?ray|\bradio\b", "une radiographie", "an X-ray"),
    (r"mammo", "une mammographie", "a mammogram"),
    (r"densito|bone density", "une densitométrie", "a bone density scan"),
]


def modalite_citee(texte, langue):
    """Type d'examen cité par le patient (None s'il n'en a cité aucun)."""
    for motif, fr, en in MODALITES:
        if re.search(motif, texte.lower()):
            return fr if langue == "fr" else en
    return None


def formater_jour(iso, langue):
    """'mardi 1 décembre' / 'Tuesday, December 1' (jour seul)."""
    c = {"date": iso, "heure": "00:00"}
    return agenda.formater_creneau(c, langue).split(" à " if langue == "fr" else " at ")[0]


def formater_heures(creneaux, langue):
    """'9 h, 10 h 30 et 14 h' / '9:00 AM, 10:30 AM and 2:00 PM'."""
    sep, lien = (" à ", " et ") if langue == "fr" else (" at ", " and ")
    h = [agenda.formater_creneau(c, langue).split(sep)[1] for c in creneaux]
    return h[0] if len(h) == 1 else ", ".join(h[:-1]) + lien + h[-1]


def oui_non(texte, data):
    if RE_NON.search(texte):
        return "non"
    if RE_OUI.search(texte):
        return "oui"
    i = str(data.get("intention") or "").lower()
    return i if i in ("oui", "non") else None


def devine_creneau(texte, creneaux, data):
    """Créneau choisi : l'heure dite d'abord (2:30 pm, 14h30, 2 30), sinon l'ordinal (le premier)."""
    if not creneaux:
        return None
    t = texte.lower()
    pm = re.search(r"\bp\.?\s?m\b|après-midi|apres-midi|afternoon", t)
    am = re.search(r"\ba\.?\s?m\b|\bmatin\b|morning", t)
    m = (re.search(r"\b(\d{1,2})\s*(?::|h|\.|\s)\s*(\d{2})\b", t)
         or re.search(r"\b(\d{1,2})\s*(?:h\b|p\.?\s?m\b|a\.?\s?m\b)", t))
    if m:
        h = int(m.group(1))
        mn = int(m.group(2)) if m.re.groups >= 2 else 0
        if pm and h < 12:
            candidats = {h + 12}
        elif am:
            candidats = {0 if h == 12 else h}
        else:
            candidats = {h, h + 12} if h < 12 else {h}
        for c in creneaux:
            if any(c["heure"] == f"{x:02d}:{mn:02d}" for x in candidats):
                return c
        return None          # heure dite mais indisponible : on ne devine pas un ordinal
    for numero, motif in ORDINAUX:
        if re.search(motif, t) and numero <= len(creneaux):
            return creneaux[numero - 1]
    return None


def devine_tel(texte, data):
    """Numéro à 8 chiffres, présent dans la phrase du patient."""
    if not re.search(r"\d", texte):
        return None
    for source in (texte, str(data.get("telephone") or "")):
        chiffres = re.sub(r"\D", "", source)
        if chiffres.startswith("216") and len(chiffres) == 11:
            chiffres = chiffres[3:]
        if len(chiffres) == 8:
            return chiffres
    return None


def devine_nom(texte, data):
    t0 = texte.strip()
    explicite = bool(RE_NOM_EXPLICITE.search(t0))
    if not explicite and (RE_OUI.search(t0) or RE_NON.search(t0) or t0.endswith("?")
                          or any(re.search(m, t0.lower()) for _, m in ORDINAUX)):
        return None
    nom = data.get("nom")
    if (isinstance(nom, str) and nom.strip().lower() not in ("", "null", "none")
            and not re.search(r"\d", nom) and nom.strip().lower() in t0.lower()):
        return nom.strip()
    t = re.sub(r"(?i)^(bonjour|salut|hello|hi)[,! ]*", "", t0)
    t = re.sub(r"(?i)(je m'appelle|mon nom est|my name is|je suis|c'est|i am|i'm|it's|this is)\s+", "", t)
    t = t.strip(" .!?")
    if t and not re.search(r"\d", t) and 1 <= len(t.split()) <= 4:
        return " ".join(w.capitalize() for w in t.split())
    return None


MOIS = {"janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
        "juillet": 7, "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11,
        "décembre": 12, "decembre": 12, "january": 1, "february": 2, "march": 3, "april": 4,
        "may": 5, "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
        "november": 11, "december": 12}


def parse_jour(texte):
    t = texte.lower()
    if re.search(r"\bdemain\b|\btomorrow\b", t):
        return (date.today() + timedelta(days=1)).isoformat()
    mois = "|".join(MOIS)
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th|er)?\s*(?:of\s+)?({mois})\b", t)
    if m:
        jour, nom_mois = int(m.group(1)), m.group(2)
    else:
        m = re.search(rf"\b({mois})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", t)
        jour, nom_mois = (int(m.group(2)), m.group(1)) if m else (None, None)
    if jour:
        try:
            d = date(date.today().year, MOIS[nom_mois], jour)
            if d < date.today():
                d = date(d.year + 1, d.month, d.day)
            return d.isoformat()
        except ValueError:
            pass
    for nom, idx in JOURS.items():
        if re.search(rf"\b{nom}\b", t):
            return agenda.prochaine_date(idx)
    return None


def parse_periode(texte):
    t = texte.lower()
    if re.search(r"après-midi|apres-midi|après midi|afternoon", t):
        return "apres_midi"
    if re.search(r"\bmatin\b|morning", t):
        return "matin"
    return None


def verifier_faits(reference, texte):
    """Accepte la phrase du LLM seulement si elle garde chiffres, jours, mois et question."""
    r, t = reference.lower(), texte.lower()
    nombres = all(n in t for n in re.findall(r"\d+", r))
    mots = all(m in t for m in list(JOURS) + list(MOIS) if re.search(rf"\b{m}\b", r))
    question = "?" in t or "?" not in reference
    return nombres and mots and question and 0 < len(texte) < 300


def extraire_phrase(brut):
    """Le LLM peut répondre en JSON {"reponse": "..."} : on garde seulement la phrase."""
    brut = (brut or "").strip()
    m = re.search(r"\{.*\}", brut, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            if isinstance(d, dict):
                valeurs = [v for v in d.values() if isinstance(v, str)]
                brut = d["reponse"] if isinstance(d.get("reponse"), str) else (valeurs[0] if valeurs else "")
        except Exception:
            pass
    return brut.strip().strip('"«» ')


class Agent:
    def __init__(self, backend="gemini:gemini-3.1-flash-lite", naturel=False, repli=True):
        self.historique = []
        self.naturel = naturel
        agenda.initialiser()
        self.backend = backend
        if ">" in backend:                  # ex. "groq:openai/gpt-oss-20b>gemini:gemini-3.1-flash-lite"
            self.chaine = [b.strip() for b in backend.split(">")]
        elif repli and backend in CHAINE:
            self.chaine = CHAINE[CHAINE.index(backend):]
        else:
            self.chaine = [backend]
        self.panne = {}
        self.backend_actif = None
        self.tours = 0
        self.json_invalides = 0
        self.etat = {"langue": None, "etape": "accueil", "manque": None, "texte_exam": "",
                     "exam_id": None, "exam_en_attente": None, "creneaux": [], "creneau": None,
                     "jour": None, "periode": None, "nom": None, "tel": None, "rdv": None,
                     "escalade": False, "essais": 0, "securite": None, "jour_propose": None}

    # ---------- un seul appel LLM par tour ----------
    def _appeler(self, prompt, max_tokens, gemini_seulement=False):
        """Un essai par modèle, avec délai maximum ; passe au suivant en cas d'échec."""
        for b in self.chaine:
            if gemini_seulement and not b.startswith("gemini"):
                continue
            if self.panne.get(b, 0) > time.time():
                continue
            delai = DELAIS.get(b.split(":")[0], 6)
            t0 = time.perf_counter()
            try:
                rep = _pool.submit(llm.appeler_llm, prompt, b, max_tokens=max_tokens).result(timeout=delai)
            except DelaiDepasse:
                rep = None
                print(f"   {b} : délai dépassé ({delai} s)")
            except Exception as e:
                rep = None
                print(f"   {b} : erreur {e}")
            print(f"   LLM {b} : {time.perf_counter() - t0:.1f} s")
            if rep:
                self.backend_actif = b
                return rep
            self.panne[b] = time.time() + PAUSE_PANNE
            print(f"   {b} ne répond pas : passage au modèle suivant")
        return None

    def _analyser_llm(self, texte):
        """Un appel LLM pour comprendre le message du patient (retourne un dict JSON, ou None)."""
        et = self.etat
        if et["etape"] == "choix_creneau" and et["creneaux"]:
            creneaux = " ; ".join(f"{i + 1}. {agenda.formater_creneau(c, et['langue'])}"
                                  for i, c in enumerate(et["creneaux"]))
        else:
            creneaux = "aucun"
        prompt = PROMPT.format(etape=et["etape"], creneaux=creneaux, texte=texte)
        brut = self._appeler(prompt, 100)
        m = re.search(r"\{.*\}", brut or "", re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except Exception:
            return None
        return d if isinstance(d, dict) else None

    # ---------- le message répond-il à la question posée ? ----------
    def _structuree(self, texte, data):
        et = self.etat
        e = et["etape"]
        t = texte.lower()
        if e == "choix_creneau":
            return devine_creneau(texte, et["creneaux"], data) is not None
        if e == "choix_jour":
            return bool(RE_OUI.search(texte) or RE_NON.search(texte) or parse_jour(texte))
        if e == "collecte_tel":
            return devine_tel(texte, data) is not None
        if e == "collecte_nom":
            return devine_nom(texte, data) is not None
        if e in ("confirmer_examen", "recapitulatif", "securite"):
            return bool(RE_OUI.search(texte) or RE_NON.search(texte))
        if e == "accueil" and et["manque"] == "cote":
            return bool(re.search(r"\bgauche\b|\bdroite?\b|\bleft\b|\bright\b", t))
        if e == "accueil" and et["manque"] == "injection":
            return bool(re.search(r"\b(avec|sans|with|without)\b", t))
        return False

    def _salut_seul(self, texte):
        return bool(RE_SALUT.match(texte.strip())) and len(texte.split()) <= 3

    def _exam_reconnu(self, texte):
        """Salutation seule, ou message qui nomme déjà un examen : pas besoin du LLM pour le comprendre."""
        if self._salut_seul(texte):
            return True
        base = (self.etat["texte_exam"] + " " + texte).strip()
        return pipe.analyser(base)["exam_id"] is not None

    # ---------- agenda ----------
    def _proposer_jour(self, apres=False):
        et = self.etat
        mod = pipe.cat[pipe.cat["exam_id"] == et["exam_id"]].iloc[0]["modalite"]
        debut = None
        if apres and et["jour_propose"]:
            debut = (date.fromisoformat(et["jour_propose"]) + timedelta(days=1)).isoformat()
        c = agenda.creneaux_libres(mod, a_partir_du=debut, jour=et["jour"], periode=et["periode"], limite=1)
        if not c:
            c = agenda.creneaux_libres(mod, a_partir_du=debut, limite=1)
        et["jour"] = None
        et["jour_propose"] = c[0]["date"] if c else None
        return bool(c)

    def _charger_creneaux(self):
        et = self.etat
        mod = pipe.cat[pipe.cat["exam_id"] == et["exam_id"]].iloc[0]["modalite"]
        c = agenda.creneaux_libres(mod, jour=et["jour_propose"], periode=et["periode"], limite=5)
        if not c and et["periode"]:
            c = agenda.creneaux_libres(mod, jour=et["jour_propose"], limite=5)
        et["creneaux"] = c
        return bool(c)

    def _valider_examen(self, exam_id):
        et = self.etat
        et.update(exam_id=exam_id, exam_en_attente=None, manque=None, texte_exam="",
                  etape="choix_jour")
        return self._proposer_jour()

    # ---------- examen : le LLM propose, le gazetteer valide ----------
    def _detecter_examen(self, texte, data):
        et = self.etat
        t = texte.lower()
        ajout = ""
        if et["manque"] == "injection":
            if re.search(r"\b(avec|with|yes|oui)\b", t):
                ajout = " avec injection"
            else:
                ajout = " sans injection"
        nouvelle, ancienne = modalite_citee(texte, "fr"), modalite_citee(et["texte_exam"], "fr")
        if nouvelle and ancienne and nouvelle != ancienne:
            et["texte_exam"] = ""      # le patient change d'examen : on repart de zéro
        base = (et["texte_exam"] + " " + texte + ajout).strip()
        resultats = [pipe.analyser(base)]
        examen_llm = data.get("examen")
        if isinstance(examen_llm, str) and examen_llm.strip().lower() not in ("", "null", "none"):
            resultats.append(pipe.analyser((et["texte_exam"] + " " + examen_llm + ajout).strip()))
        res = max(resultats, key=lambda r: (r["exam_id"] is not None, r["action"] == "ok", r["conf"]))
        et["texte_exam"] = base[-200:]
        raisons = set(filter(None, res["raison"].split(",")))

        if res["exam_id"] is None:
            et["manque"] = None
            return "rien"
        if "hors_catalogue" in raisons:
            et["manque"] = "exam"
            return "demande"
        if "cote_manquant" in raisons:
            et["manque"] = "cote"
            return "demande"
        if "injection_non_precisee" in raisons:
            et["manque"] = "injection"
            return "demande"
        if res["action"] == "ok":
            self._valider_examen(res["exam_id"])
            return "valide"
        et["exam_en_attente"] = res["exam_id"]
        et["etape"] = "confirmer_examen"
        et["manque"] = None
        return "attente"

    # ---------- la question à poser selon l'étape ----------
    def _question(self):
        et = self.etat
        L = et["langue"]
        t = Phrases(TXT[L])
        e = et["etape"]
        if e == "accueil":
            m = et["manque"]
            if m == "cote":
                return t["demande_cote"]
            if m == "injection":
                return t["demande_injection"]
            if m == "exam":
                mod = modalite_citee(et["texte_exam"], L)
                return t["preciser_partie"].format(modalite=mod) if mod else t["preciser_examen"]
            return t["accueil"] if self.tours <= 1 else t["demande_examen"]
        if e == "confirmer_examen":
            return t["confirmer_examen"].format(examen=nom_examen(et["exam_en_attente"], L))
        if e == "choix_jour":
            return t["propose_jour"].format(jour=formater_jour(et["jour_propose"], L))
        if e == "choix_creneau":
            return t["propose_heures"].format(heures=formater_heures(et["creneaux"], L))
        if e == "collecte_nom":
            return t["demande_nom"]
        if e == "collecte_tel":
            return t["demande_tel"]
        if e == "recapitulatif":
            return t["recapitulatif"].format(
                examen=nom_examen(et["exam_id"], L),
                creneau=agenda.formater_creneau(et["creneau"], L),
                nom=et["nom"], tel=et["tel"])
        if e == "securite":
            return et["securite"].question()
        return ""

    def _dire(self, message, texte_patient, repli=None):
        """Le LLM formule la phrase ; repli sur la phrase fixe si les faits ne sont pas respectés."""
        et = self.etat
        fixe = repli or message
        libres = ("accueil", "confirmer_examen", "choix_jour", "choix_creneau",
                  "collecte_nom", "collecte_tel", "recapitulatif")
        if not self.naturel or et["etape"] not in libres or not message:
            return fixe
        prompt = PROMPT_NATUREL.format(langue="français" if et["langue"] == "fr" else "anglais",
                                       texte=texte_patient, reference=message)
        phrase = extraire_phrase(self._appeler(prompt, 140, gemini_seulement=True))
        return phrase if verifier_faits(fixe, phrase) else fixe

    # ---------- un tour de conversation ----------
    def repondre(self, texte, langue=None):
        et = self.etat
        self.tours += 1
        if et["langue"] is None:
            et["langue"] = langue or detecter_langue(texte)
        L = et["langue"]
        t = Phrases(TXT[L])

        # règles d'abord : le LLM n'est appelé que si elles ne comprennent pas
        etapes_rapides = ("confirmer_examen", "choix_jour", "choix_creneau", "collecte_nom",
                          "collecte_tel", "securite", "recapitulatif")
        rapide = ((et["etape"] in etapes_rapides and self._structuree(texte, {}))
                  or (et["etape"] == "accueil"
                      and (self._structuree(texte, {}) or self._exam_reconnu(texte))))
        data = {} if rapide else self._analyser_llm(texte)
        json_valide = data is not None
        if not json_valide:
            self.json_invalides += 1
            data = {}
        intention = str(data.get("intention") or "autre").lower()
        sentiment = str(data.get("sentiment") or "neutre").lower()

        def sortie(reponse, motif=""):
            self.historique.append((texte, reponse))
            return {"reponse": reponse, "etape": et["etape"], "escalade": et["escalade"],
                    "motif": motif, "intention": intention, "sentiment": sentiment,
                    "json_valide": json_valide, "exam_id": et["exam_id"],
                    "reponse_llm": data.get("reponse")}

        def escalader(message, motif):
            et["escalade"] = True
            et["etape"] = "escalade"
            return sortie(message, motif)

        if et["etape"] == "termine":
            return sortie(t["fin"])
        if et["etape"] == "escalade":
            return sortie(t["escalade"], "deja_escalade")

        # le message répond-il à la question posée (créneau, nom, téléphone, oui/non) ?
        structuree = self._structuree(texte, data)

        # 1. sécurité : les mots-clés agissent toujours ; les étiquettes du LLM seulement
        #    si le message ne répond pas à la question posée (le petit LLM se trompe souvent)
        alerte_llm = intention in ("humain", "medical") or est_frustre(texte)
        if (RE_HUMAIN.search(texte) or RE_FRUSTRE.search(texte) or contenu_medical(texte)
                or (alerte_llm and not structuree)):
            return escalader(t["escalade"], "securite")

        # 2. question d'information : FAQ d'abord, réponse mot pour mot
        examen_reconnu = pipe.analyser(texte)["exam_id"] is not None
        if (not structuree and not examen_reconnu
                and (intention == "info" or texte.strip().endswith("?"))):
            reponse_faq, _score = rag.chercher(texte, L)
            if reponse_faq:
                suite = self._question()
                return sortie(reponse_faq + (" " + suite if suite else ""), "info_faq")
            if intention == "info":
                return escalader(t["info_inconnue"], "info_inconnue")

        # 2b. le patient pose une question au lieu de répondre : on y répond sans avancer
        if (self.naturel and data.get("question_patient") is True
                and et["etape"] in ("accueil", "confirmer_examen", "choix_jour", "choix_creneau",
                                    "collecte_nom", "collecte_tel", "recapitulatif")):
            suite = self._question()
            brief = ("Le patient demande une précision au lieu de répondre. Réponds-lui simplement et "
                     "brièvement (sans avis médical), puis repose cette question : " + suite)
            return sortie(self._dire(brief, texte, repli=suite), "clarification")

        # 3. jour et période souhaités
        j = parse_jour(texte)
        p = data.get("periode") if data.get("periode") in ("matin", "apres_midi") else parse_periode(texte)
        refiltre = False
        if et["etape"] in ("accueil", "confirmer_examen", "choix_jour", "choix_creneau"):
            if j and j != et["jour"]:
                et["jour"] = j
                refiltre = True
            if p and p != et["periode"]:
                et["periode"] = p
                refiltre = True

        avant = (et["etape"], et["manque"], et["exam_id"], et["exam_en_attente"],
                 et["creneau"]["id"] if et["creneau"] else None, et["nom"], et["tel"],
                 et["jour_propose"], modalite_citee(et["texte_exam"], "fr"))
        prefixe, directe = "", ""

        def traiter_statut(statut):
            if statut == "valide":
                return t["exam_ok"].format(examen=nom_examen(et["exam_id"], L)) + " ", ""
            if statut == "rien":
                et["manque"] = None
                if intention == "rdv":
                    et["manque"] = "exam"
                elif not RE_SALUT.match(texte.strip()):
                    return "", t["hors_sujet"] + " " + t["demande_examen"]
            return "", ""

        e0 = et["etape"]
        question_secu = et["securite"].question() if e0 == "securite" else None
        if e0 == "confirmer_examen":
            yn = oui_non(texte, data)
            if yn == "oui":
                self._valider_examen(et["exam_en_attente"])
                prefixe = t["exam_ok"].format(examen=nom_examen(et["exam_id"], L)) + " "
            elif yn == "non":
                et.update(exam_en_attente=None, texte_exam="", etape="accueil", manque="exam")
            else:
                et["etape"] = "accueil"
                prefixe, directe = traiter_statut(self._detecter_examen(texte, data))
        elif e0 == "accueil":
            prefixe, directe = traiter_statut(self._detecter_examen(texte, data))
        elif e0 == "choix_jour":
            yn = oui_non(texte, data)
            if j and j != et["jour_propose"]:
                self._proposer_jour()
                if et["jour_propose"] == j:          # le jour demandé est libre : directement les heures
                    self._charger_creneaux()
                    et["etape"] = "choix_creneau"
                    prefixe = t["jour_dispo"].format(jour=formater_jour(j, L)) + " "
                else:
                    prefixe = t["jour_indispo"] + " "
            elif yn == "non":
                self._proposer_jour(apres=True)
            elif yn == "oui" or j:
                self._charger_creneaux()
                et["etape"] = "choix_creneau"
        elif e0 == "choix_creneau":
            c = devine_creneau(texte, et["creneaux"], data)
            if c:
                et["creneau"] = c
                et["etape"] = "collecte_nom"
            elif j and j != et["jour_propose"]:
                self._proposer_jour()
                if et["jour_propose"] == j:
                    self._charger_creneaux()
                    prefixe = t["jour_dispo"].format(jour=formater_jour(j, L)) + " "
                else:
                    et["etape"] = "choix_jour"
                    prefixe = t["jour_indispo"] + " "
            elif oui_non(texte, data) == "non":
                et["etape"] = "choix_jour"
                self._proposer_jour(apres=True)
            elif refiltre:
                self._charger_creneaux()
        elif e0 == "collecte_nom":
            nom = devine_nom(texte, data)
            if nom:
                et["nom"] = nom
                et["etape"] = "collecte_tel"
        elif e0 == "collecte_tel":
            tel = devine_tel(texte, data)
            if tel:
                et["tel"] = tel
                et["securite"] = ScriptSecurite(et["exam_id"], L)
                et["etape"] = "securite" if et["securite"].a_des_questions() else "recapitulatif"
        elif e0 == "securite":
            statut = et["securite"].repondre(texte)
            if statut in ("positif", "incompris"):
                return escalader(t["securite_positive"], "securite_examen")
            if statut == "termine":
                et["etape"] = "recapitulatif"
        elif e0 == "recapitulatif":
            yn = oui_non(texte, data)
            if yn == "oui":
                num = agenda.reserver(et["creneau"]["id"], et["exam_id"], et["nom"], et["tel"])
                if num:
                    et["etape"] = "termine"
                    et["rdv"] = num
                    return sortie(t["confirme"].format(num=num), "reservation")
                et["etape"] = "choix_creneau"
                et["creneau"] = None
                if not self._charger_creneaux():
                    return escalader(t["aucun_creneau"], "aucun_creneau")
                prefixe = t["creneau_pris"] + " "
            elif yn == "non":
                et["etape"] = "choix_creneau"
                et["creneau"] = None
                if not self._charger_creneaux():
                    return escalader(t["aucun_creneau"], "aucun_creneau")

        if ((et["etape"] == "choix_creneau" and not et["creneaux"])
                or (et["etape"] == "choix_jour" and not et["jour_propose"])):
            return escalader(t["aucun_creneau"], "aucun_creneau")

        # garde-fou : si le patient ne progresse pas pendant 4 tours, on passe à un humain
        apres = (et["etape"], et["manque"], et["exam_id"], et["exam_en_attente"],
                 et["creneau"]["id"] if et["creneau"] else None, et["nom"], et["tel"],
                 et["jour_propose"], modalite_citee(et["texte_exam"], "fr"))
        salut = e0 == "accueil" and self._salut_seul(texte)      # un « bonjour » n'est pas un échec
        # une nouvelle question de sécurité signifie que la réponse a été comprise
        secu_avance = (e0 == "securite" and et["etape"] == "securite"
                       and et["securite"].question() != question_secu)
        if apres == avant and not refiltre and not salut and not secu_avance:
            et["essais"] += 1
            if et["essais"] >= 4:
                return escalader(t["escalade"], "incomprehension")
        else:
            et["essais"] = 0

        # l'agent ne progresse pas : expliquer ce qui n'a pas été compris, puis reposer la question
        if et["essais"] >= 1 and not directe:
            n = len(re.sub(r"\D", "", texte))
            suite = self._question()
            aide = t.get("aide_" + et["etape"], "")
            fixe = (aide.format(n=n) + " " + suite) if aide else suite
            brief = (f"Le patient n'a pas été compris (tentative {et['essais'] + 1}). Dis-le-lui simplement, "
                     f"explique ce que tu attends à l'étape « {et['etape']} » avec un exemple de réponse"
                     + (f" ({n} chiffres entendus sur 8)" if et["etape"] == "collecte_tel" else "")
                     + ", puis repose cette question : " + suite)
            if et["etape"] == "accueil" and et["manque"] == "exam" and modalite_citee(et["texte_exam"], L):
                brief += (" Le type d'examen est connu : ce qui manque, c'est la PARTIE DU CORPS "
                          "(genou, thorax, épaule...). Demande-la, sans redemander le type d'examen.")
            return sortie(self._dire(brief, texte, repli=fixe), "aide")

        return sortie(self._dire(directe or (prefixe + self._question()), texte))