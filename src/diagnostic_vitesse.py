import sys
import time

from modules import llm
from modules.agent import PROMPT

BACKENDS = sys.argv[1].split(",") if len(sys.argv) > 1 else [
    "groq:openai/gpt-oss-20b", "groq:llama-3.1-8b-instant", "gemini:gemini-3.1-flash-lite"]

for b in BACKENDS:
    temps, reussis = [], 0
    for _ in range(3):
        prompt = PROMPT.format(etape="accueil", creneaux="aucun",
                               texte="Bonjour, je voudrais une IRM du genou gauche.")
        prompt += f"\n(test {time.time()})"          # change la clé du cache : vraie requête
        debut = time.perf_counter()
        brut = llm.appeler_llm(prompt, b, max_tokens=100)
        temps.append(time.perf_counter() - debut)
        reussis += bool(brut and brut.strip().startswith("{"))
    print(f"{b:34s} temps : {', '.join(f'{x:.1f}' for x in temps)} s | JSON valides : {reussis}/3")