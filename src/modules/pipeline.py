import time
import uuid

from modules import audio, intent, journal, rag, tts
from modules.agent import Agent, RE_SALUT, TXT, oui_non

MESSAGES = {
    "fr": {
        "redemander": "Excusez-moi, je n'ai pas bien entendu. Pouvez-vous répéter, s'il vous plaît ?",
        "transfert": "Je n'arrive pas à vous entendre correctement. Je vous transfère vers un conseiller humain, merci de patienter quelques instants.",
        "confirmer": "J'ai compris : « {texte} ». Est-ce correct ?",
        "reconfirmer": "D'accord. Pouvez-vous répéter plus clairement, s'il vous plaît ?",
    },
    "en": {
        "redemander": "Sorry, I did not hear you well. Could you repeat, please?",
        "transfert": "I cannot hear you properly. I am transferring you to a human advisor, please hold for a moment.",
        "confirmer": "I understood: \"{texte}\". Is that correct?",
        "reconfirmer": "Okay. Could you please repeat more clearly?",
    },
}


def precharger():
    """Charge les modèles une fois (Whisper, XLM-R, e5, Piper) pour ne pas fausser les mesures de latence."""
    intent.classer("bonjour je voudrais un rendez-vous")
    rag.chercher("horaires", "fr")
    audio._modele_whisper()
    tts.synthetiser("Bonjour", "fr", "data/audio_out/_chauffe_fr")
    tts.synthetiser("Hello", "en", "data/audio_out/_chauffe_en")


class Appel:
    """Un appel téléphonique simulé : appeler tour(chemin_audio) à chaque réplique du patient."""

    def __init__(self, backend="ollama:qwen2.5:3b", moteur_stt="whisper", moteur_tts="piper"):
        self.agent = Agent(backend)
        self.id = uuid.uuid4().hex[:8]
        self.moteur_stt = moteur_stt
        self.moteur_tts = moteur_tts
        self.relances = 0
        self.texte_en_attente = None
        self.tour_n = 0

    def _decider(self, texte, langue):
        """Filtre d'intention au premier tour, puis agent. Retourne (message, escalade, motif)."""
        if self.agent.tours == 0 and len(texte.split()) >= 4 and not RE_SALUT.match(texte.strip()):
            intention, _ = intent.classer(texte)
            if intention == "hors_perimetre":
                return TXT[langue]["escalade"], True, "hors_perimetre"
        rep = self.agent.repondre(texte, langue=langue)
        return rep["reponse"], rep["escalade"], rep["motif"]

    def tour(self, chemin_audio):
        self.tour_n += 1
        debut = time.perf_counter()
        temps = {}

        r = audio.transcrire(chemin_audio, langue=self.agent.etat["langue"], moteur=self.moteur_stt)
        if self.tour_n == 1 and r["langue"] == "en" and len(r["texte"].split()) < 4:
            r = audio.transcrire(chemin_audio, langue="fr", moteur=self.moteur_stt)
        temps["stt"] = r["secondes"]
        langue = self.agent.etat["langue"] or r["langue"] or "fr"
        texte, action = r["texte"], r["action"]
        message, escalade, motif = None, False, ""

        if action in ("redemander", "redemander_ou_transferer"):
            self.relances += 1
            if self.relances >= 2:
                message, escalade, motif = MESSAGES[langue]["transfert"], True, "audio_inexploitable"
            else:
                message = MESSAGES[langue]["redemander"]
        else:
            self.relances = 0
            a_traiter = texte
            if self.texte_en_attente is not None:            # réponse à « est-ce correct ? »
                yn = oui_non(texte, {})
                if yn == "oui":
                    a_traiter = self.texte_en_attente
                elif yn == "non":
                    a_traiter = None
                    message = MESSAGES[langue]["reconfirmer"]
                self.texte_en_attente = None
            elif action == "confirmer":                      # audio dégradé : faire confirmer
                self.texte_en_attente = texte
                a_traiter = None
                message = MESSAGES[langue]["confirmer"].format(texte=texte)
            if a_traiter is not None:
                t0 = time.perf_counter()
                message, escalade, motif = self._decider(a_traiter, langue)
                temps["agent"] = round(time.perf_counter() - t0, 2)

        t0 = time.perf_counter()
        fichier = tts.synthetiser(message, langue, moteur=self.moteur_tts)
        temps["tts"] = round(time.perf_counter() - t0, 2)
        temps["total"] = round(time.perf_counter() - debut, 2)

        et = self.agent.etat
        journal.ecrire(self.id, {
            "tour": self.tour_n, "patient": texte, "agent": message, "etape": et["etape"],
            "action_audio": action, "snr": r["qualite"]["snr"], "escalade": escalade,
            "motif": motif, "secondes": temps["total"]}, noms=[et.get("nom")])
        return {"texte_patient": texte, "reponse": message, "audio_reponse": fichier,
                "escalade": escalade, "motif": motif, "etape": et["etape"],
                "action_audio": action, "temps": temps}