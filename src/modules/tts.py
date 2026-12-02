import asyncio
import os
import time
import wave
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(RACINE / "models" / "hf"))

SORTIE = RACINE / "data" / "audio_out"
PIPER_DOSSIER = RACINE / "models" / "piper"
MODELES_PIPER = {
    "fr": "fr/fr_FR/siwis/medium/fr_FR-siwis-medium",
    "en": "en/en_US/lessac/medium/en_US-lessac-medium",
}
VOIX_EDGE = {"fr": "fr-FR-DeniseNeural", "en": "en-US-JennyNeural"}
_voix = {}


def _voix_piper(langue):
    if langue not in _voix:
        from piper import PiperVoice
        chemin = MODELES_PIPER[langue]
        for ext in (".onnx", ".onnx.json"):
            if not (PIPER_DOSSIER / (chemin + ext)).exists():      # téléchargé une seule fois
                from huggingface_hub import hf_hub_download
                hf_hub_download("rhasspy/piper-voices", chemin + ext, local_dir=str(PIPER_DOSSIER))
        _voix[langue] = PiperVoice.load(str(PIPER_DOSSIER / (chemin + ".onnx")))
    return _voix[langue]


def synthetiser(texte, langue, chemin=None, moteur="piper"):
    """Texte -> fichier audio. Retourne le chemin du fichier (.wav pour Piper, .mp3 pour edge-tts).

    chemin : chemin de sortie sans extension (sinon data/audio_out/reponse_<horodatage>).
    moteur : 'piper' (local, retenu) ou 'edge' (en ligne, plus naturel mais plus lent).
    """
    SORTIE.mkdir(parents=True, exist_ok=True)
    base = Path(chemin) if chemin else SORTIE / f"reponse_{int(time.time() * 1000)}"
    base.parent.mkdir(parents=True, exist_ok=True)

    if moteur == "piper":
        try:
            sortie = base.with_suffix(".wav")
            voix = _voix_piper(langue)
            with wave.open(str(sortie), "wb") as w:
                try:
                    voix.synthesize_wav(texte, w)
                except AttributeError:
                    voix.synthesize(texte, w)
            return str(sortie)
        except Exception as e:
            print("   Piper indisponible, repli sur edge-tts :", e)

    import edge_tts
    sortie = base.with_suffix(".mp3")
    asyncio.run(edge_tts.Communicate(texte, VOIX_EDGE[langue]).save(str(sortie)))
    return str(sortie)