import hashlib
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parents[2]
load_dotenv(RACINE / ".env")
CACHE_FICHIER = RACINE / "data" / "cache_llm.json"
OLLAMA_URL = "http://localhost:11434"

# compteurs demandés par le cahier des charges : appels et jetons
STATS = {"appels": 0, "cache": 0, "tokens_in": 0, "tokens_out": 0, "secondes": 0.0, "erreurs": 0}

_cache = {}
if CACHE_FICHIER.exists():
    _cache = json.loads(CACHE_FICHIER.read_text(encoding="utf-8"))


def reinitialiser_stats():
    STATS.update(appels=0, cache=0, tokens_in=0, tokens_out=0, secondes=0.0, erreurs=0)


def appeler_llm(prompt, backend="ollama:qwen2.5:3b", max_tokens=80):
    """Envoie le prompt au LLM et renvoie le texte JSON ('' en cas d'erreur).

    backend : 'ollama:<modèle>' (local) ou 'gemini:<modèle>' (API, clé GEMINI_API_KEY dans .env).
    """
    cle = hashlib.sha256((backend + "\n" + prompt).encode("utf-8")).hexdigest()
    if cle in _cache:
        STATS["cache"] += 1
        return _cache[cle]

    fournisseur, _, modele = backend.partition(":")
    debut = time.perf_counter()
    try:
        if fournisseur == "ollama":
            rep = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json={"model": modele, "stream": False, "format": "json", "keep_alive": "30m",
                      "options": {"temperature": 0, "num_predict": max_tokens},
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=600)
            rep.raise_for_status()
            data = rep.json()
            texte = data["message"]["content"]
            tin, tout = data.get("prompt_eval_count", 0), data.get("eval_count", 0)
        elif fournisseur == "gemini":
            cle_api = os.getenv("GEMINI_API_KEY")
            if not cle_api:
                raise RuntimeError("GEMINI_API_KEY absente du fichier .env")
            rep = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{modele}:generateContent",
                headers={"x-goog-api-key": cle_api, "Content-Type": "application/json"},
                json={"contents": [{"parts": [{"text": prompt}]}],
                      "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}},
                timeout=60)
            rep.raise_for_status()
            data = rep.json()
            texte = data["candidates"][0]["content"]["parts"][0]["text"]
            meta = data.get("usageMetadata", {})
            tin, tout = meta.get("promptTokenCount", 0), meta.get("candidatesTokenCount", 0)
            time.sleep(1.0)   # évite de dépasser le quota gratuit
        else:
            raise ValueError(f"fournisseur inconnu : {fournisseur}")
    except Exception as e:
        STATS["erreurs"] += 1
        print("   erreur LLM :", e)
        return ""

    STATS["appels"] += 1
    STATS["tokens_in"] += tin
    STATS["tokens_out"] += tout
    STATS["secondes"] += time.perf_counter() - debut
    _cache[cle] = texte
    CACHE_FICHIER.write_text(json.dumps(_cache, ensure_ascii=False), encoding="utf-8")
    return texte