import os
import tempfile
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(RACINE / "models" / "hf"))

import librosa
import numpy as np
import soundfile as sf

SR = 16000
SEUIL_BON = 15.0       # SNR >= 15 dB : audio bon
SEUIL_DEGRADE = 8.0    # 8 à 15 dB : dégradé (confirmer) ; en dessous : inexploitable
_whisper = {}


def analyser_audio(chemin):
    """Qualité d'un audio : {'snr': dB estimé, 'duree': secondes, 'qualite': bon / dégradé / inexploitable}."""
    y, _ = librosa.load(str(chemin), sr=SR, mono=True)
    duree = len(y) / SR
    if duree < 0.3:
        snr = 0.0
    else:
        rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
        p = rms ** 2
        snr = float(np.clip(10 * np.log10((np.percentile(p, 90) + 1e-12) /
                                          (np.percentile(p, 10) + 1e-12)), 0, 60))
    if snr >= SEUIL_BON:
        qualite = "bon"
    elif snr >= SEUIL_DEGRADE:
        qualite = "dégradé"
    else:
        qualite = "inexploitable"
    return {"snr": round(snr, 1), "duree": round(duree, 2), "qualite": qualite}


def _modele_whisper():
    if "m" not in _whisper:
        import whisper
        _whisper["m"] = whisper.load_model("base", device="cpu",
                                           download_root=str(RACINE / "models" / "whisper"))
    return _whisper["m"]


def detecter_langue_audio(chemin):
    """'fr' ou 'en', détectée sur l'audio par Whisper base (100 % sur les audios acceptés à l'étape 3)."""
    import whisper
    m = _modele_whisper()
    signal = whisper.pad_or_trim(whisper.load_audio(str(chemin)))
    mel = whisper.log_mel_spectrogram(signal, n_mels=m.dims.n_mels).to(m.device)
    _, probas = m.detect_language(mel)
    return "fr" if probas.get("fr", 0.0) >= probas.get("en", 0.0) else "en"


def _transcrire_google(chemin, langue):
    import speech_recognition as sr
    y, _ = librosa.load(str(chemin), sr=SR, mono=True)
    with tempfile.TemporaryDirectory() as dossier:
        tmp = Path(dossier) / "tmp.wav"
        sf.write(str(tmp), y, SR, subtype="PCM_16")
        reco = sr.Recognizer()
        reco.operation_timeout = 6          # abandonne Google après 6 s et passe à Whisper
        with sr.AudioFile(str(tmp)) as source:
            audio = reco.record(source)
        res = reco.recognize_google(audio, language={"fr": "fr-FR", "en": "en-US"}[langue],
                                    show_all=True)
    if not res or "alternative" not in res:
        return "", 0.0
    alt = res["alternative"][0]
    return alt.get("transcript", "").strip(), float(alt.get("confidence", 0.0))


def _transcrire_whisper(chemin, langue):
    r = _modele_whisper().transcribe(str(chemin), fp16=False, language=langue)
    segs = r["segments"]
    conf = float(np.exp(np.mean([s["avg_logprob"] for s in segs]))) if segs else 0.0
    return r["text"].strip(), conf


def transcrire(chemin, langue=None, moteur="google"):
    """Audio -> texte, avec contrôle de qualité avant transcription.

    Retourne {'texte', 'langue', 'confiance', 'moteur', 'qualite', 'action', 'secondes'}.
    action : 'ok', 'confirmer' (audio dégradé : faire confirmer le texte au patient),
             'redemander' (rien compris), 'redemander_ou_transferer' (audio inexploitable).
    """
    debut = time.perf_counter()
    qualite = analyser_audio(chemin)
    if qualite["qualite"] == "inexploitable":
        return {"texte": "", "langue": langue, "confiance": 0.0, "moteur": None, "qualite": qualite,
                "action": "redemander_ou_transferer", "secondes": round(time.perf_counter() - debut, 2)}

    if langue is None:
        langue = detecter_langue_audio(chemin)

    texte, conf, source = "", 0.0, moteur
    if moteur == "google":
        try:
            texte, conf = _transcrire_google(chemin, langue)
        except Exception as e:                       # pas d'Internet, quota... : repli local
            print("   Google indisponible :", e)
        if not texte:
            texte, conf = _transcrire_whisper(chemin, langue)
            source = "whisper"
    else:
        texte, conf = _transcrire_whisper(chemin, langue)
        source = "whisper"

    if not texte:
        action = "redemander"
    elif qualite["qualite"] == "dégradé":
        action = "confirmer"
    else:
        action = "ok"
    return {"texte": texte, "langue": langue, "confiance": round(conf, 3), "moteur": source,
            "qualite": qualite, "action": action, "secondes": round(time.perf_counter() - debut, 2)}