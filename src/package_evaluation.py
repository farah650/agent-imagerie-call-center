import shutil
from pathlib import Path

RACINE = Path("evaluation")
TESTS = RACINE / "jeux_de_test"
RESULTATS = RACINE / "resultats"

# (fichier source, description, script qui le produit)
JEUX = [
    ("data/catalogue.csv", "Catalogue fictif d'environ 185 examens : modalité, région, latéralité, injection, mots-clés FR/EN", "make_catalogue.py"),
    ("data/catalogue.xlsx", "Même catalogue au format Excel", "make_catalogue.py"),
    ("data/confusions.csv", "Paires d'examens facilement confondus (modalité, latéralité, injection)", "make_catalogue.py"),
    ("data/phrases.csv", "Phrases patient FR/EN annotées : intention, examen visé, indicateur de frustration", "make_phrases.py"),
    ("data/phrases.xlsx", "Mêmes phrases au format Excel", "make_phrases.py"),
    ("data/split_intentions.csv", "Découpage entraînement / test des phrases pour l'étape 6", "intent_baselines.py"),
    ("data/phrases_test_difficile.csv", "48 phrases écrites à la main : test d'intention jamais utilisé pour l'entraînement", "make_test_difficile.py"),
    ("data/phrases_supplement.csv", "48 phrases d'entraînement supplémentaires pour l'intention", "make_supplement.py"),
    ("data/phrases_supplement_medical.csv", "24 phrases médicales (hors périmètre) pour l'entraînement", "make_supplement_medical.py"),
    ("data/test_examens.csv", "356 phrases avec l'examen attendu : propres, bruitées (fautes) et manuelles", "make_test_examens.py"),
    ("data/faq.csv", "FAQ fictive du centre : 10 thèmes en FR et EN (base du RAG)", "make_faq.py"),
    ("data/faq_test.csv", "52 questions de test du RAG, dont 12 hors FAQ", "make_faq.py"),
    ("data/audio_tests.csv", "24 audios de test propres avec le texte de référence", "make_audio.py"),
    ("data/audio_tests_noisy.csv", "72 audios bruités (SNR 20, 10 et 0 dB) avec le texte de référence", "make_noisy.py"),
    ("data/traductions_fr_en.csv", "Cache des traductions FR vers EN (Marian)", "intent_xlmr.py"),
]

DOSSIERS_AUDIO = [
    ("data/audio_in", "audio_propre", "24 audios propres (gTTS)"),
    ("data/audio_noisy", "audio_bruite", "72 audios bruités"),
    ("data/tts_ecoute", "tts_ecoute", "18 échantillons anonymes du test d'écoute TTS"),
]

RESULTATS_DESC = {
    "audio_quality.csv": ("SNR estimé et verdict (bon / dégradé / inexploitable) de chaque audio", "audio_quality.py"),
    "stt_details_clean.csv": ("Transcription de chaque audio propre par chaque moteur", "compare_stt.py clean"),
    "stt_resume_clean.csv": ("Résumé STT sur audios propres", "compare_stt.py clean"),
    "stt_details_noisy.csv": ("Transcription de chaque audio bruité par chaque moteur", "compare_stt.py noisy"),
    "stt_resume_noisy.csv": ("Résumé STT sur audios bruités", "compare_stt.py noisy"),
    "stt_par_snr.csv": ("WER par niveau de bruit (0, 10, 20 dB)", "resume_par_snr.py"),
    "stt_langue_par_snr.csv": ("Langue détectée par Whisper selon le bruit", "resume_par_snr.py"),
    "stt_par_qualite.csv": ("WER selon la qualité estimée", "resume_par_snr.py"),
    "langdetect_details.csv": ("Détection de langue : prédiction de chaque détecteur", "compare_langdetect.py"),
    "langdetect_resume.csv": ("Détection de langue : accuracy et temps", "compare_langdetect.py"),
    "translation_details.csv": ("Traductions FR vers EN de chaque moteur", "compare_translation.py"),
    "translation_resume.csv": ("Traduction : BLEU, chrF, examen conservé, temps", "compare_translation.py"),
    "intent_baselines_details.csv": ("Intention : méthodes simples, détail", "intent_baselines.py"),
    "intent_baselines_resume.csv": ("Intention : règles, TF-IDF, embeddings", "intent_baselines.py"),
    "intent_xlmr_details.csv": ("Intention : XLM-RoBERTa voies A et B, détail", "intent_xlmr.py"),
    "intent_xlmr_resume.csv": ("Intention : XLM-RoBERTa voies A et B", "intent_xlmr.py"),
    "intent_comparaison.csv": ("Intention : comparaison globale", "intent_xlmr.py"),
    "intent_final_resume.csv": ("Intention : modèle final sur le jeu difficile", "train_intent_final.py"),
    "exam_identification_details.csv": ("Identification de l'examen : détail par phrase", "exam_identification.py"),
    "exam_identification_resume.csv": ("Identification de l'examen : pipeline contre recherche floue", "exam_identification.py"),
    "exam_llm_details.csv": ("LLM en secours : détail par phrase", "exam_llm_fallback.py"),
    "exam_llm_resume.csv": ("LLM en secours : pipeline seul ou avec LLM", "exam_llm_fallback.py"),
    "rag_details.csv": ("RAG : détail par question", "compare_retrieval.py"),
    "rag_resume.csv": ("RAG : TF-IDF, MiniLM, e5-small", "compare_retrieval.py"),
    "tts_details.csv": ("TTS : détail par audio synthétisé (WER de contrôle, temps)", "compare_tts.py"),
    "tts_resume.csv": ("TTS : mesures objectives par moteur", "compare_tts.py"),
    "tts_ecoute_resume.csv": ("TTS : notes d'écoute (1 auditrice)", "tts_score_ecoute.py"),
    "tts_cle_secrete.csv": ("TTS : correspondance échantillon anonyme et moteur", "compare_tts.py"),
    "tts_grille_ecoute.xlsx": ("TTS : grille d'écoute remplie", "compare_tts.py"),
    "agent_resume.csv": ("Agent : résultat de chaque dialogue de test", "test_agent.py"),
    "agent_dialogues.txt": ("Agent : transcription des dialogues de test", "test_agent.py"),
}


def copier_fichier(src, dest_dir):
    p = Path(src)
    if not p.is_file():
        return False
    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, dest_dir / p.name)
    return True


manquants, copies = [], 0
lignes_jeux, lignes_audio, lignes_res = [], [], []

for src, desc, script in JEUX:
    if copier_fichier(src, TESTS):
        copies += 1
        lignes_jeux.append(f"| `{Path(src).name}` | {desc} | `{script}` |")
    else:
        manquants.append(src)

for src, nom, desc in DOSSIERS_AUDIO:
    if Path(src).is_dir():
        shutil.copytree(src, TESTS / nom, dirs_exist_ok=True)
        n = len([f for f in (TESTS / nom).glob("*") if f.is_file()])
        copies += n
        lignes_audio.append(f"| `{nom}/` | {desc} ({n} fichiers) |")
    else:
        manquants.append(src)

if Path("results").is_dir():
    fichiers = []
    for motif in ("*.csv", "*.txt", "*.xlsx"):
        fichiers += sorted(Path("results").glob(motif))
    RESULTATS.mkdir(parents=True, exist_ok=True)
    for p in fichiers:
        shutil.copy2(p, RESULTATS / p.name)
        copies += 1
        desc, script = RESULTATS_DESC.get(p.name, ("Résultat (voir le script correspondant)", "voir src/"))
        lignes_res.append(f"| `{p.name}` | {desc} | `{script}` |")

texte = ["# Évaluation et jeux de test", "",
         "Ce dossier regroupe les jeux de test et les résultats d'évaluation du projet. "
         "Il est généré par `python src\\package_evaluation.py` : les fichiers sont **copiés** depuis "
         "`data/` et `results/` (les originaux restent là où les scripts les lisent). "
         "Relancer le script met le dossier à jour.", "",
         "## Jeux de test (`jeux_de_test/`)", "",
         "| Fichier | Contenu | Produit par |", "|---|---|---|"] + lignes_jeux + [
         "", "| Dossier | Contenu |", "|---|---|"] + lignes_audio + [
         "", "## Résultats (`resultats/`)", "",
         "| Fichier | Contenu | Produit par |", "|---|---|---|"] + lignes_res + [
         "", "## Lire les fichiers", "",
         "- Avec pandas, lire les CSV avec `encoding=\"utf-8-sig\"` et `keep_default_na=False` : "
         "la latéralité `NA` (aucun côté) serait sinon lue comme valeur manquante.",
         "- **WER** : taux d'erreur de mots, 0 = transcription parfaite.",
         "- **Accuracy** : part de bonnes réponses. **F1 macro** : moyenne des F1 par classe.",
         "- **SNR** : rapport signal sur bruit en dB. Seuils : au moins 15 dB bon, de 8 à 15 dB dégradé, "
         "moins de 8 dB inexploitable.",
         "- Les réponses du LLM sont mises en cache (`data/cache_llm.json`) : la latence mesurée "
         "est fausse tant que le cache répond.", "",
         "## Ajouter de nouveaux tests ou résultats", "",
         "1. Les scripts écrivent les jeux dans `data/` et les résultats dans `results/`.",
         "2. Pour décrire un nouveau fichier ici, ajouter sa ligne dans `JEUX` ou `RESULTATS_DESC` de "
         "`src/package_evaluation.py`, puis relancer le script."]

RACINE.mkdir(exist_ok=True)
(RACINE / "LISEZMOI.md").write_text("\n".join(texte) + "\n", encoding="utf-8")

print("Fichiers copiés :", copies)
print("Index créé : evaluation/LISEZMOI.md")
if manquants:
    print("\nFichiers ou dossiers absents :")
    for m in manquants:
        print("  -", m)