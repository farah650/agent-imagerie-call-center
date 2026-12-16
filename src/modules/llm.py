import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parents[2]
load_dotenv(RACINE / ".env")
CACHE_FICHIER = RACINE / "data" / "cache_llm.json"
OLLAMA_URL = "http://localhost:11434"

# Réglages par variables d'environnement
LLM_CACHE = os.getenv("LLM_CACHE", "1") == "1"         # 0 = pas de cache (appel en direct, vraie latence)
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "6"))          # secondes d'attente de la réponse (appel vocal : court)
RETRIES = int(os.getenv("LLM_RETRIES", "1"))            # nouvelles tentatives rapides sur 429 / 5xx (pas sur timeout)
PAUSE_GEMINI = float(os.getenv("GEMINI_PAUSE", "0"))    # mettre 1 pour les gros tests (quota gratuit)
NIVEAU_REFLEXION = os.getenv("GEMINI_THINKING")         # ex. minimal : réponses plus rapides (modèles Gemini 3)
DISJONCTEUR_S = float(os.getenv("LLM_BREAKER_S", "45")) # un modèle en panne est ignoré pendant ce délai
_reflexion = {"ok": True}
_panne = {}                                             # backend -> {"n": échecs de suite, "jusqu_a": instant}
_session = requests.Session()                           # connexion réutilisée : pas de nouvelle poignée de main TLS

# compteurs demandés par le cahier des charges : appels et jetons
STATS = {"appels": 0, "cache": 0, "tokens_in": 0, "tokens_out": 0, "secondes": 0.0, "erreurs": 0}

_cache = {}
if LLM_CACHE and CACHE_FICHIER.exists():
    _cache = json.loads(CACHE_FICHIER.read_text(encoding="utf-8"))


def reinitialiser_stats():
    STATS.update(appels=0, cache=0, tokens_in=0, tokens_out=0, secondes=0.0, erreurs=0)


# ---------- disjoncteur : après 2 échecs de suite, on n'attend plus ce modèle pendant un moment ----------
def _disponible(backend):
    p = _panne.get(backend)
    return not p or time.time() >= p["jusqu_a"]


def _echec(backend):
    p = _panne.setdefault(backend, {"n": 0, "jusqu_a": 0.0})
    p["n"] += 1
    if p["n"] >= 2:
        p["n"] = 0
        p["jusqu_a"] = time.time() + DISJONCTEUR_S
        print(f"   {backend} : en panne, ignoré pendant {DISJONCTEUR_S:.0f} s")


def _succes(backend):
    _panne.pop(backend, None)


def _gemini(modele, prompt):
    cle_api = os.getenv("GEMINI_API_KEY")
    if not cle_api:
        raise RuntimeError("GEMINI_API_KEY absente du fichier .env")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{modele}:generateContent"

    def envoyer(config):
        return _session.post(url, headers={"x-goog-api-key": cle_api, "Content-Type": "application/json"},
                             json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": config},
                             timeout=(3, TIMEOUT))

    config = {"temperature": 0, "responseMimeType": "application/json"}
    if NIVEAU_REFLEXION and _reflexion["ok"]:
        config["thinkingConfig"] = {"thinkingLevel": NIVEAU_REFLEXION}
    for essai in range(RETRIES + 1):
        rep = envoyer(config)
        if rep.status_code == 400 and "thinkingConfig" in config:   # modèle sans ce réglage : on n'insiste plus
            _reflexion["ok"] = False
            config.pop("thinkingConfig")
            rep = envoyer(config)
        if rep.status_code in (429, 500, 502, 503, 504) and essai < RETRIES:
            time.sleep(0.4)                                         # surcharge passagère : un 2e essai rapide
            continue
        break
    rep.raise_for_status()
    data = rep.json()
    parts = data["candidates"][0]["content"]["parts"]
    meta = data.get("usageMetadata", {})
    return ("".join(p.get("text", "") for p in parts),
            meta.get("promptTokenCount", 0), meta.get("candidatesTokenCount", 0))


def _groq(modele, prompt, max_tokens):
    """Groq : inférence très rapide de modèles ouverts (API compatible OpenAI). Clé GROQ_API_KEY dans .env."""
    cle_api = os.getenv("GROQ_API_KEY")
    if not cle_api:
        raise RuntimeError("GROQ_API_KEY absente du fichier .env")
    corps = {"model": modele, "temperature": 0, "response_format": {"type": "json_object"},
             "messages": [{"role": "user", "content": prompt}]}
    if modele.startswith("openai/gpt-oss"):
        corps["reasoning_effort"] = "low"                  # peu de réflexion : réponse plus rapide
        corps["max_completion_tokens"] = 800               # la réflexion compte dans la limite
    else:
        corps["max_completion_tokens"] = max(max_tokens, 300)
    for essai in range(RETRIES + 1):
        rep = _session.post("https://api.groq.com/openai/v1/chat/completions",
                            headers={"Authorization": "Bearer " + cle_api, "Content-Type": "application/json"},
                            json=corps, timeout=(3, TIMEOUT))
        if rep.status_code in (429, 500, 502, 503, 504) and essai < RETRIES:
            time.sleep(0.4)
            continue
        break
    rep.raise_for_status()
    data = rep.json()
    usage = data.get("usage", {})
    return (data["choices"][0]["message"]["content"] or "",
            usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


def _course(prompt, backends, max_tokens):
    """Interroge plusieurs modèles en parallèle (« a|b ») et garde la première réponse JSON valide."""
    pool = ThreadPoolExecutor(max_workers=len(backends))
    futures = [pool.submit(appeler_llm, prompt, b, max_tokens) for b in backends]
    gagnant = ""
    for f in as_completed(futures):
        if "{" in (f.result() or ""):
            gagnant = f.result()
            break
    pool.shutdown(wait=False, cancel_futures=True)
    return gagnant


def appeler_llm(prompt, backend="ollama:qwen2.5:3b", max_tokens=80):
    """Envoie le prompt au LLM et renvoie le texte JSON ('' en cas d'erreur).

    backend : 'ollama:<modèle>' (local), 'gemini:<modèle>' (clé GEMINI_API_KEY) ou 'groq:<modèle>' (clé GROQ_API_KEY).
    « a|b » interroge a et b en parallèle (la 1re réponse valide gagne) ; « a>b » essaie b seulement si a échoue.
    """
    if ">" in backend:                      # repli en cascade : « a>b » essaie a, puis b seulement si a échoue
        for b in backend.split(">"):
            rep = appeler_llm(prompt, b.strip(), max_tokens)
            if "{" in (rep or ""):
                return rep
        return ""
    if "|" in backend:
        return _course(prompt, [b.strip() for b in backend.split("|")], max_tokens)

    cle = hashlib.sha256((backend + "\n" + prompt).encode("utf-8")).hexdigest()
    if LLM_CACHE and cle in _cache:
        STATS["cache"] += 1
        return _cache[cle]
    if not _disponible(backend):
        return ""

    fournisseur, _, modele = backend.partition(":")
    debut = time.perf_counter()
    try:
        if fournisseur == "ollama":
            rep = _session.post(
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
            texte, tin, tout = _gemini(modele, prompt)
            if PAUSE_GEMINI:
                time.sleep(PAUSE_GEMINI)
        elif fournisseur == "groq":
            texte, tin, tout = _groq(modele, prompt, max_tokens)
        else:
            raise ValueError(f"fournisseur inconnu : {fournisseur}")
    except Exception as e:
        STATS["erreurs"] += 1
        _echec(backend)
        print("   erreur LLM :", e)
        return ""

    _succes(backend)
    STATS["appels"] += 1
    STATS["tokens_in"] += tin
    STATS["tokens_out"] += tout
    STATS["secondes"] += time.perf_counter() - debut
    if LLM_CACHE:
        _cache[cle] = texte
        CACHE_FICHIER.write_text(json.dumps(_cache, ensure_ascii=False), encoding="utf-8")
    return texte