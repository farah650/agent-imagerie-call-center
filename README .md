# Agent conversationnel pour centre d'appel d'imagerie médicale

Mini Projet Data Science, Polytech INTL, département IRM, 2026-2027 (projet 3).
Niveau : ingénieur 3e année. Domaine : NLP, parole, LLM. Langues gérées : français et anglais.

## 1. Contexte et problématique

Un centre d'imagerie médicale reçoit de nombreux appels pour la prise de rendez-vous. Le projet vise un prototype de système qui reçoit l'appel, identifie l'examen demandé parmi un catalogue d'environ 185 examens fictifs et oriente le patient :

- réponse directe (information non médicale) ;
- poursuite avec un agent conversationnel virtuel (logistique du rendez-vous) ;
- transfert vers un humain.

**Principe directeur :** le système n'évalue jamais un contenu médical (gravité, urgence, symptômes, risques d'un examen). Toute sortie de ce périmètre déclenche un transfert humain.

**Entrée :** audio, voix du patient (fichier ou micro).
**Sortie :** audio, réponse vocale de l'agent, ou transfert humain signalé.

**Données :** aucune donnée réelle de patient. Tout est simulé (catalogue, phrases, audios, agenda, FAQ, noms et numéros de téléphone), conformément à la loi organique n° 2004-63.

## 2. Objectifs

- Construire le pipeline audio → audio : filtrage de la qualité, transcription, qualification, identification de l'examen, agent virtuel, synthèse vocale, avec escalade et journalisation.
- Maîtriser coûts et latence : règles et recherche floue d'abord, LLM en secours ; entraîner au moins un modèle neuronal.

## 3. Méthode

Pour chaque composant, plusieurs outils sont testés sur les mêmes données avant de choisir. Le choix final se fait d'après les mesures (WER, accuracy, F1, temps de réponse), pas à l'intuition. Les jeux de test sont fournis avec des résultats reproductibles (scripts dans `src/`).

## 4. Architecture retenue

```
Voix patient
   │
   ▼  Qualité audio (SNR) : bon / dégradé / inexploitable
   ▼  Détection de la langue (Whisper base) puis STT (Google, repli Whisper base)
Texte + langue (FR / EN)
   │
   ▼  Classification d'intention (XLM-RoBERTa multilingue, sans traduction)
   │  + filet de sécurité par mots-clés médicaux
   │
   ├── Infos générales / disponibilité médecin / disponibilité d'examen ──► RAG sur la FAQ (e5 + FAISS)
   ├── Prise de rendez-vous ──► Agent virtuel : examen (gazetteer + RapidFuzz) ─► agenda SQLite ─► confirmation
   └── Hors périmètre, frustration, demande d'un humain ──► transfert humain
   │
   ▼  TTS (Piper, repli edge-tts)
Voix de l'agent
```

**Écart avec le schéma du tableau :** l'étape « traduction vers l'anglais » a été testée puis retirée. La classification directe en français et en anglais est plus précise sur le jeu difficile (0,875 contre 0,833) et évite 474 ms de traduction par phrase.

En parallèle : un détecteur de frustration à chaque tour, et une escalade vers un humain possible à toute étape (demande du patient, hors périmètre, audio inexploitable, frustration, ambiguïté). Les questions de sécurité avant examen (par exemple stimulateur cardiaque) suivent un script fixe : toute réponse positive est transmise à un humain.

## 5. Travail demandé et outils retenus

| Lot | Contenu | Outils testés | Outil retenu |
|---|---|---|---|
| WP1 Données simulées | Catalogue, confusions, phrases annotées, audios | Excel / CSV, gTTS | CSV + gTTS |
| WP2 Parole | STT avec confiance et WER, qualité audio avant transcription, TTS FR/EN | Whisper tiny, base, small ; Google STT ; gTTS, edge-tts, Piper | Google STT (repli Whisper base), filtre SNR, Piper |
| WP3 Qualification et filtrage | Intention, filtrage rapide sans LLM, RAG sur FAQ | Règles, TF-IDF, embeddings, XLM-RoBERTa ; TF-IDF, MiniLM, e5-small | XLM-RoBERTa ; e5-small + FAISS |
| WP4 Bot niveau 1 | Modalité, examen, confiance, LLM en secours | RapidFuzz simple ou pipeline structuré ; Ollama qwen2.5 | Pipeline gazetteer + RapidFuzz |
| WP5 Détecteur de frustration | Règles puis modèle neuronal entraîné | MLP, fine-tuning léger | à réaliser |
| WP6 Agent virtuel niveau 2 | Un appel LLM par tour, JSON, agenda SQLite, confirmation | Ollama qwen2.5:3b, Gemini | Agent à règles + LLM en appoint |
| WP7 Escalade et journaux | Transfert humain, journaux anonymisés | Règles, mots-clés | partiellement réalisé |

## 6. Données simulées

| Jeu de données | Contenu |
|---|---|
| Catalogue | Environ 185 examens : modalité, région, latéralité, injection, mots-clés FR/EN |
| Confusions | 222 paires d'examens confondables : 111 de modalité, 63 de latéralité, 48 d'injection |
| Phrases patient | 248 phrases FR/EN annotées (intention, examen, frustration), plus 48 phrases d'entraînement supplémentaires et 24 phrases médicales |
| Jeu difficile d'intention | 48 phrases écrites à la main, jamais utilisées pour l'entraînement |
| Jeu de test des examens | 356 phrases : propres, avec fautes de frappe, écrites à la main |
| Audios | 24 audios de test (12 FR, 12 EN) et 72 versions bruitées (SNR 20, 10, 0 dB) |
| FAQ | 10 thèmes en FR et EN, 52 questions de test dont 12 hors FAQ |
| Agenda | Créneaux de 30 minutes sur 14 jours, générés en SQLite |

## 7. Résultats

### 7.1 Transcription (STT) sur audios propres

| Moteur | Taille | Langue | WER moyen | Confiance | Temps moyen (s) | Langue détectée |
|---|---|---|---|---|---|---|
| Google | api | en | 0.000 | 0.976 | 2.01 | non applicable |
| Google | api | fr | 0.000 | 0.924 | 3.63 | non applicable |
| Whisper | base | en | 0.000 | 0.828 | 1.56 | 100 % |
| Whisper | base | fr | 0.064 | 0.699 | 1.85 | 100 % |
| Whisper | small | en | 0.000 | 0.800 | 5.90 | 100 % |
| Whisper | small | fr | 0.024 | 0.799 | 5.83 | 100 % |
| Whisper | tiny | en | 0.033 | 0.741 | 0.93 | 100 % |
| Whisper | tiny | fr | 0.188 | 0.658 | 1.03 | 100 % |

`faster-whisper` a été écarté : Windows bloque ses bibliothèques (`ctranslate2`, `av`).

### 7.2 Transcription avec bruit et filtre de qualité

Le SNR estimé sépare bien les audios : propre 46 dB, bruit à 20 dB estimé à 24 dB, à 10 dB estimé à 14 dB, à 0 dB estimé à 6 dB. Seuils retenus : au moins 15 dB bon, de 8 à 15 dB dégradé (faire confirmer), en dessous inexploitable (redemander, puis transférer).

WER sur les audios acceptés par le filtre :

| Moteur | Français « bon » | Français « dégradé » | Anglais |
|---|---|---|---|
| Google | 0.000 | 0.032 | 0.000 |
| Whisper small | 0.028 | 0.159 | 0.015 à 0.018 |
| Whisper base | 0.084 | 0.399 | 0.020 à 0.035 |
| Whisper tiny | 0.239 | 0.942 | 0.05 à 0.06 |

Décision : Google en principal, Whisper base en secours local. Limites : les audios de test sont des voix gTTS (Google), ce qui peut avantager Google STT, et le bruit ajouté est un bruit blanc artificiel.

### 7.3 Détection de la langue (texte)

| Outil | Phrases propres | Transcriptions bruitées | Temps |
|---|---|---|---|
| XLM-RoBERTa | 1.000 | 0.920 | 45 ms |
| langid | 1.000 | 0.903 | 0.1 ms |
| langdetect | 0.992 | 0.892 | 4 ms |

Les erreurs sur les transcriptions viennent de bruit transcrit dans d'autres écritures (japonais, coréen), que le filtre de qualité refuse en amont.

### 7.4 Traduction FR vers EN (testée, non retenue)

| Variante | Examen conservé | BLEU | Temps |
|---|---|---|---|
| MarianMT avec normalisation de « radio » | 0.85 | 60.5 | 0.58 s |
| MarianMT seul | 0.662 | 60.5 | 0.44 s |
| NLLB-200 (600M) | 0.625 | 59.6 | 3.74 s |

Google Translate (via `deep-translator`) a été écarté : blocage pour trop de requêtes.

### 7.5 Classification d'intention

Six classes : prise de rendez-vous, disponibilité d'examen, disponibilité du médecin, information générale, rendez-vous existant, hors périmètre.

| Méthode | Test (75 phrases) | Jeu difficile (48 phrases) | Temps |
|---|---|---|---|
| Règles à mots-clés | 0.827 | 0.646 | 0.1 ms |
| TF-IDF + régression | 0.813 | 0.688 | 0.3 ms |
| Embeddings multilingues + régression | 0.893 | 0.854 | 6 ms |
| XLM-RoBERTa, voie directe (retenue) | 0.933 | 0.875 | 38 ms |
| XLM-RoBERTa, voie avec traduction | 0.947 | 0.833 | 24 ms + 474 ms de traduction |

Modèle final, entraîné sur 320 phrases (jeu difficile jamais vu) : précision 0.958, F1 macro 0.958. Un filet de mots-clés médicaux (`modules/securite.py`) force le transfert humain pour les questions de santé. La confiance du modèle est toujours proche de 1 (surconfiance) : elle ne doit pas servir de seuil.

### 7.6 Identification de l'examen (bot niveau 1)

| Méthode | Propre | Bruité | Manuel |
|---|---|---|---|
| Recherche floue simple (meilleur scorer) | 0.662 | 0.394 | 0.806 |
| Pipeline gazetteer + RapidFuzz, précision globale | 1.000 | 0.869 | 0.944 |
| Pipeline, précision quand il répond | 1.000 | 1.000 | 1.000 |
| Part envoyée à la clarification ou au LLM | 0 % | 13.1 % | 5.6 % |

Objectif du cahier des charges : au moins 85 %, atteint. Précaution : les règles ont été ajustées en lisant les erreurs de ces mêmes jeux.

### 7.7 LLM en secours (testé, non retenu par défaut)

Avec `qwen2.5:3b` local (23 appels, 5300 jetons en entrée, 9 s par appel) : précision bruitée de 0.869 à 0.962, mais sur les 21 cas confiés au LLM il en réussit 15, alors que la meilleure réponse du pipeline en réussit 21. À la place, le système pose une question de confirmation au patient. Temps mesurés sur le PC de développement : Mistral 8.0 s, qwen2.5:3b 3.7 s, qwen2.5:1.5b 2.9 s (mauvais choix).

### 7.8 RAG sur la FAQ

| Moteur | Bonne réponse en 1er (même langue) | Précision avec refus | Faux acceptés / faux refusés | Temps |
|---|---|---|---|---|
| TF-IDF | 0.925 | 0.808 | 7 / 0 | 0.1 ms |
| MiniLM multilingue | 0.900 | 0.846 | 0 / 8 | 16 ms |
| e5-small multilingue (retenu) | 0.950 | 0.865 | 3 / 2 | 7.6 ms |

### 7.9 Synthèse vocale (TTS)

| Moteur | Temps de synthèse | Intelligibilité (1 à 5) | Naturel FR / EN | Moyenne |
|---|---|---|---|---|
| Piper (retenu, local) | 0.26 s | 5.0 / 4.33 | 3.67 / 2.33 | 3.83 |
| edge-tts (en ligne) | 1.4 s | 5.0 | 4.0 / 3.67 | 4.42 |
| gTTS (en ligne) | 0.5 s | 5.0 | 1.0 / 2.33 | 3.33 |

Limite : test d'écoute réalisé par une seule auditrice (le cahier des charges demande au moins cinq), sur 3 échantillons par cellule.

### 7.10 Agent virtuel

Huit dialogues scriptés (réservations en français, en anglais et avec fautes de frappe, question d'information en plein dialogue, transfert pour frustration, transfert pour question médicale, hors périmètre) : 8 réussis sur 8, JSON toujours valide. Le LLM comprend, le code décide : le créneau, le téléphone, le nom et le oui/non sont lus par des règles, l'examen est revalidé par le gazetteer, les réponses d'information viennent mot pour mot de la FAQ.

Limites : dialogues corrigés après les premiers échecs (résultat optimiste), et latence mesurée de 15 à 19 s par tour avec un LLM local sur processeur, très au-dessus de la cible de 5 s. Un LLM en ligne est nécessaire pour s'en approcher.

## 8. Évaluation visée

| Composant | Métrique | Cible | Obtenu |
|---|---|---|---|
| STT | WER sur les audios de test | comparer 2 moteurs | Google 0.000, Whisper base 0.064 (FR, audios propres) |
| TTS | écoute 1 à 5, au moins 5 auditeurs | moyenne ≥ 3.5 | Piper 3.83, edge-tts 4.42 (1 auditrice) |
| Identification de l'examen | top-1 accuracy | ≥ 85 % | 100 % propre, 86.9 % bruité, 94.4 % manuel |
| Détecteur de frustration | F1 | ≥ 0.80 | à réaliser |
| Agent et pipeline | latence audio → audio par tour | < 5 s | non atteinte avec un LLM local (15 à 19 s) |

## 9. Limites

- Données simulées et de petite taille (par exemple 48 phrases pour le jeu difficile d'intention, 52 questions pour le RAG).
- Voix de test synthétiques et bruit blanc artificiel.
- Un seul auditeur pour le test d'écoute TTS.
- Plusieurs bibliothèques sont bloquées par la protection d'application de Windows selon leur version (`faster-whisper`, `regex` récent) : la version `regex==2025.10.22` a été fixée.