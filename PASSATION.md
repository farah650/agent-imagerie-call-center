# Passation : où en est le projet et ce qui reste à faire

Projet 3 : agent conversationnel pour centre d'appel d'imagerie médicale (FR / EN). Ce document explique ce qui est fait, comment l'utiliser et ce qu'il reste à réaliser. Les chiffres détaillés sont dans le `README.md` et dans le dossier `evaluation/`.

## 1. Ce qui est fait

| Étape | Décision retenue | Fichier à regarder |
|---|---|---|
| Données simulées | Catalogue de 185 examens, 248 phrases, 24 audios (+72 bruités), FAQ, agenda SQLite | `data/`, `evaluation/jeux_de_test/` |
| Qualité audio | SNR estimé : au moins 15 dB bon, 8 à 15 dB dégradé, en dessous inexploitable | `src/modules/audio.py` |
| STT | Google en principal, Whisper `base` en secours local | `src/modules/audio.py` |
| Langue | Whisper `base` sur l'audio ; XLM-RoBERTa sur le texte si besoin | `src/modules/audio.py` |
| Intention | XLM-RoBERTa multilingue entraîné, **sans traduction** | `src/modules/intent.py`, `models/intent_xlmr` |
| Sécurité médicale | Mots-clés qui forcent le transfert humain | `src/modules/securite.py` |
| Identification de l'examen | Pipeline gazetteer + RapidFuzz, confiance, questions de précision | `src/modules/exam_pipeline.py` |
| LLM en secours | Testé, non retenu (le pipeline fait mieux) ; code et cache disponibles | `src/modules/llm.py` |
| RAG | e5-small multilingue + FAISS, seuil de refus 0.842 | `src/modules/rag.py` |
| Agenda | SQLite : créneaux, réservation sûre, annulation | `src/modules/agenda.py` |
| Agent virtuel | Un appel LLM par tour, JSON, examen revalidé, réservation, transferts | `src/modules/agent.py` |
| TTS | Piper en principal, edge-tts en option | `src/modules/tts.py` |

## 2. Utiliser les modules (exemple de pipeline)

À lancer depuis la racine du projet, avec `src` dans le chemin de Python (par exemple un script placé dans `src/`).

```python
from modules import audio, tts
from modules.agent import Agent

agent = Agent(backend="gemini:gemini-2.5-flash")      # ou "ollama:qwen2.5:3b" (lent)

r = audio.transcrire("appel.wav")                     # contrôle SNR, langue, STT
if r["action"] in ("redemander", "redemander_ou_transferer"):
    ...                                               # redemander, puis transférer après 2 essais
else:
    # r["action"] == "confirmer" : faire confirmer le texte au patient
    rep = agent.repondre(r["texte"], langue=r["langue"])
    fichier = tts.synthetiser(rep["reponse"], r["langue"])
    if rep["escalade"]:
        ...                                           # transférer à un humain
```

`rep` contient aussi `etape`, `motif`, `intention`, `sentiment`, `json_valide` et `exam_id`. `modules/intent.py` (`classer`) classe une phrase en 6 intentions et peut servir de première porte avant l'agent.

## 3. Ce qu'il reste à faire

| # | Étape | À réaliser | Barème |
|---|---|---|---|
| 10 | **Détecteur de frustration** | Lexique et règles, puis **MLP entraîné** sur des embeddings multilingues (par exemple e5-small, déjà téléchargé). Cible : F1 au moins 0,80. Il doit remplacer l'étiquette « sentiment » du LLM dans `agent.py`, qui est peu fiable avec un petit modèle. Des phrases de frustration annotées existent déjà dans `data/phrases.csv` (colonne `frustre`) : en écrire davantage. | 4 pts |
| 11 | **Escalade et sécurité** | Script fixe de questions avant examen (stimulateur cardiaque, grossesse, allergie) : toute réponse positive va à un humain. Point d'insertion : juste avant `agenda.reserver(...)`, dans l'étape « recapitulatif » de `agent.py` (un commentaire l'indique). Journaux avec masquage des données (noms, téléphones). Compter les relances : redemander une fois, puis transférer. | 3 pts |
| 13 | **Assemblage** | Un script audio → audio qui relie `audio`, `agent`, `tts`, avec la gestion des relances. Mesurer la latence par tour (cible moins de 5 s). | niveau minimal |
| 14 | **Démo** | Interface Gradio (micro et lecteur audio), échantillons d'entrée et de sortie. | livrable |
| 15 | **Évaluation finale** | Tableaux comparatifs de toutes les variantes, taux de clarification et d'escalade, latence. De nouveaux dialogues non vus par le code (ceux de `src/test_agent.py` ont servi à corriger l'agent). | 3 pts |
| 16 | **Rendu** | Rapport PDF (15 pages maximum), vidéo de 2 à 3 minutes, soutenance de 15 minutes. | livrable |

Non implémenté dans l'agent : modifier ou annuler un rendez-vous existant (`agenda.annuler` et `agenda.rdv_du_patient` existent, il manque le dialogue), et la disponibilité réelle d'un médecin (la FAQ donne seulement les jours).

Options si le temps le permet : test d'écoute TTS avec 5 auditeurs (il n'y en a eu qu'un), voix arabe (edge-tts propose des voix tunisiennes), téléphonie en direct, diarisation.

## 4. Mise en route

1. Installer Python 3.11 et ffmpeg, puis `python -m venv venv`, activer, `pip install -r requirements.txt`.
2. **Version de `regex` :** garder `regex==2025.10.22`. Les versions plus récentes ont été bloquées par la protection d'application de Windows sur le PC de développement, et `transformers` exige au moins 2025.10.22. Si une autre bibliothèque est bloquée par un message « stratégie de contrôle d'application », c'est le même phénomène : essayer une autre version.
3. **Modèles :** le dossier `models/` n'est pas dans Git. Récupérer `models/intent_xlmr` (1 Go) auprès de la personne qui l'a entraîné, ou relancer `python src\train_intent_final.py` (10 à 15 minutes). Les autres modèles (Whisper, e5, Piper) se téléchargent au premier lancement.
4. **LLM :** créer **sa propre** clé Gemini sur aistudio.google.com et la mettre dans un fichier `.env` à la racine (`GEMINI_API_KEY=...`), jamais dans le code ni dans un message. Ollama avec `qwen2.5:3b` fonctionne aussi, mais met 15 à 19 s par tour sur un processeur : trop lent pour la cible de 5 s. Le test `python src\test_gemini.py` vérifie la clé.
5. Données et agenda : `python src\make_catalogue.py`, `make_phrases.py`, `make_audio.py`, `make_faq.py`, etc. recréent les jeux ; `agenda.initialiser(force=True)` recrée l'agenda.
6. Les réponses du LLM sont mises en cache dans `data/cache_llm.json` : relancer un test ne refait pas les appels déjà faits. Penser à vider ce fichier pour mesurer une vraie latence.

## 5. Limites à écrire dans le rapport

- Données simulées et petites ; les règles de l'identification d'examen ont été ajustées sur les jeux de test.
- La latence de l'agent n'a été mesurée qu'avec un LLM local (15 à 19 s par tour) ; la mesure avec Gemini est à faire.
- Test d'écoute TTS limité à un auditeur.
- Le petit LLM local confond souvent intention et sentiment : c'est pourquoi les décisions sont prises par des règles et que le LLM n'intervient qu'en appoint.
- La confiance du classifieur d'intention est toujours proche de 1 : ne pas l'utiliser comme seuil.
- Les mots-clés médicaux provoquent parfois des transferts inutiles (par exemple « is the parking safe? ») : choix assumé, un transfert de trop vaut mieux qu'une réponse de trop.