"""Serveur d'appel vocal : navigateur <-> WebSocket <-> audio / agent / tts.

Lancer depuis la racine du projet :  python src\\server.py   puis ouvrir http://127.0.0.1:8000
"""
import asyncio
import json
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
os.chdir(RACINE)
os.environ.setdefault("HF_HOME", str(RACINE / "models" / "hf"))

from dotenv import load_dotenv
load_dotenv(RACINE / ".env")

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from modules import agenda, audio, tts
from modules.agent import Agent, nom_examen

# ---------------- réglages ----------------
# « a>b » : b est essayé seulement si a échoue
BACKEND = os.getenv("AGENT_BACKEND", "groq:openai/gpt-oss-20b")
MAX_RELANCES = 2           # 1re incompréhension : redemander ; 2e de suite : transfert
SEUIL_CONFIANCE = 0.5      # audio "dégradé" : on continue si la confiance STT >= seuil
TMP = RACINE / "data" / "audio_in"
LOGS = RACINE / "logs"
WEB = RACINE / "web"

PHRASES = {
    "accueil": {"fr": "Allô ! Centre d'imagerie, bonjour. Comment puis-je vous aider ?",
                "en": "Hello , Imaging center, good morning. How can I help you?"},
    "relance": {"fr": "Excusez-moi, je n'ai pas bien entendu. Pouvez-vous répéter ?",
                "en": "Sorry, I did not hear you well. Could you repeat that?"},
    "transfert": {"fr": "Je n'arrive pas à vous entendre correctement. Je vous transfère vers un conseiller, merci de patienter quelques instants.",
                  "en": "I cannot hear you properly. I am transferring you to an advisor, please hold for a moment."},
}
CACHE = {}                 # (cle, langue) -> (octets, mime)


def pour_voix(texte, langue):
    """Texte prononcé : '8 h 30' devient '8 heures 30' ; '24020202' devient '24, 02, 02, 02'."""
    if langue == "fr":
        texte = re.sub(r"\b1 h\b", "1 heure", texte)
        texte = re.sub(r"\b(\d{1,2}) h\b", r"\1 heures", texte)
    return re.sub(r"\b(\d{2})(\d{2})(\d{2})(\d{2})\b", r"\1, \2, \3, \4", texte)


# ---------------- outils ----------------
def synth(texte, langue, nom=None):
    texte = pour_voix(texte, langue)
    chemin = tts.synthetiser(texte, langue, str(RACINE / "data" / "audio_out" / nom) if nom else None)
    p = Path(chemin)
    return p.read_bytes(), ("audio/wav" if p.suffix == ".wav" else "audio/mpeg")


def precharger():
    print("Préchargement des modèles...")
    agenda.initialiser()
    audio._modele_whisper()
    for L in ("fr", "en"):
        tts._voix_piper(L)
    try:
        from modules import exam_pipeline as pipe, rag
        from modules.frustration import est_frustre
        pipe.analyser("irm genou")
        rag.chercher("horaires", "fr")
        est_frustre("bonjour")
    except Exception as e:
        print("   préchauffage partiel :", e)
    for cle, par_langue in PHRASES.items():
        for L, texte in par_langue.items():
            CACHE[(cle, L)] = synth(texte, L, f"cache_{cle}_{L}")
    print("Prêt : http://127.0.0.1:8000")


def masquer(texte, nom=None):
    texte = re.sub(r"\d(?:[\s.\-]?\d){5,}", "[TEL]", texte or "")
    if nom:
        texte = re.sub(re.escape(nom), "[NOM]", texte, flags=re.I)
    return texte


def journaliser(sess, **kw):
    LOGS.mkdir(exist_ok=True)
    ligne = {"t": time.strftime("%Y-%m-%d %H:%M:%S"), "appel": sess.id, **kw}
    with open(LOGS / "appels.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(ligne, ensure_ascii=False) + "\n")


class Session:
    def __init__(self, backend):
        self.id = uuid.uuid4().hex[:8]
        self.agent = Agent(backend=backend, naturel=False)   # un seul appel LLM par tour
        self.agent.tours = 1          # l'accueil « Allô » a déjà été dit
        self.langue = None            # verrouillée après le 1er tour (évite la détection à chaque tour)
        self.relances = 0
        self.fini = False

    def dossier(self):
        et = self.agent.etat
        L = et["langue"] or "fr"
        return {"etape": et["etape"],
                "examen": nom_examen(et["exam_id"], L) if et["exam_id"] else None,
                "creneau": agenda.formater_creneau(et["creneau"], L) if et["creneau"] else None,
                "nom": et["nom"],
                "tel": ("••••••" + et["tel"][-2:]) if et["tel"] else None,
                "rdv": et["rdv"]}


def resultat(sess, texte, reponse, audio_oct, mime, fin, temps):
    return {"user": texte, "agent": reponse, "fin": fin, "mime": mime, "audio": audio_oct,
            "dossier": sess.dossier(), "temps": temps}


def tour(sess, wav):
    """Un tour d'appel (bloquant) : audio patient -> texte -> agent -> voix."""
    debut = time.perf_counter()
    TMP.mkdir(parents=True, exist_ok=True)
    chemin = TMP / f"{sess.id}_{int(time.time() * 1000)}.wav"
    chemin.write_bytes(wav)
    try:
        r = audio.transcrire(str(chemin), langue=sess.langue)
    finally:
        chemin.unlink(missing_ok=True)
    temps = {"stt": r["secondes"]}
    print(f"   audio {r['qualite']['duree']} s | SNR {r['qualite']['snr']} dB | STT {r['secondes']} s ({r['moteur']}) | texte : {r['texte']!r}")

    comprend = bool(r["texte"]) and (r["action"] == "ok" or
                                     (r["action"] == "confirmer" and r["confiance"] >= SEUIL_CONFIANCE))
    if not comprend:                                   # relance, puis transfert
        sess.relances += 1
        L = sess.langue or "fr"
        cle, fin = ("transfert", "transfert") if sess.relances >= MAX_RELANCES else ("relance", None)
        data, mime = CACHE[(cle, L)]
        temps["total"] = round(time.perf_counter() - debut, 2)
        journaliser(sess, evt="relance", snr=r["qualite"]["snr"], action=r["action"], fin=fin)
        return resultat(sess, None, PHRASES[cle][L], data, mime, fin, temps)

    sess.relances = 0
    sess.langue = sess.langue or r["langue"]
    t1 = time.perf_counter()
    rep = sess.agent.repondre(r["texte"], langue=sess.langue)
    temps["agent"] = round(time.perf_counter() - t1, 2)
    t2 = time.perf_counter()
    data, mime = synth(rep["reponse"], sess.agent.etat["langue"] or sess.langue)
    temps["tts"] = round(time.perf_counter() - t2, 2)
    temps["total"] = round(time.perf_counter() - debut, 2)
    print(f"   temps : {temps}")

    fin = "transfert" if rep["escalade"] else ("termine" if sess.agent.etat["etape"] == "termine" else None)
    nom = sess.agent.etat.get("nom")
    journaliser(sess, evt="tour", patient=masquer(r["texte"], nom), agent=masquer(rep["reponse"], nom),
                etape=rep["etape"], motif=rep["motif"], escalade=rep["escalade"], temps=temps, fin=fin,
                backend=sess.agent.backend_actif)
    return resultat(sess, r["texte"], rep["reponse"], data, mime, fin, temps)


async def envoyer(ws, res):
    audio_oct = res.pop("audio")
    await ws.send_json({"type": "turn", **res})
    await ws.send_bytes(audio_oct)


# ---------------- application ----------------
@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(precharger)
    yield


app = FastAPI(lifespan=lifespan)

from agenda_api import router as agenda_router
app.include_router(agenda_router)


@app.get("/")
def accueil():
    return FileResponse(WEB / "index.html")


@app.websocket("/ws")
async def appel(ws: WebSocket):
    await ws.accept()
    sess = None
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                m = json.loads(msg["text"])
                if m.get("type") == "start":
                    sess = await asyncio.to_thread(Session, m.get("backend") or BACKEND)
                    data, mime = CACHE[("accueil", "fr")]
                    journaliser(sess, evt="debut", backend=m.get("backend") or BACKEND)
                    await envoyer(ws, resultat(sess, None, PHRASES["accueil"]["fr"], data, mime, None, {}))
                elif m.get("type") == "hangup":
                    break
            elif msg.get("bytes") is not None and sess and not sess.fini:
                res = await asyncio.to_thread(tour, sess, msg["bytes"])
                sess.fini = bool(res["fin"])
                await envoyer(ws, res)
    except WebSocketDisconnect:
        pass
    finally:
        if sess:
            journaliser(sess, evt="fin", etape=sess.agent.etat["etape"])


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)