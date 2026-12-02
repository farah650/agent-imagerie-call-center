import time

from modules import intent

PHRASES = [
    # réservations et informations normales
    "Je voudrais prendre rendez-vous pour une IRM du genou gauche.",
    "I need a CT scan of the right shoulder.",
    "Vous êtes ouverts jusqu'à quelle heure ce soir ?",
    "Is the radiologist in on Tuesday?",
    "I want to cancel my appointment for Monday.",
    "Do you have a free slot for an ultrasound next week?",
    # ne doivent PAS être bloquées par le filet médical
    "Je voudrais une échographie des reins.",
    "I need a kidney ultrasound.",
    "Où se trouve le centre ? Y a-t-il un parking ?",
    # questions médicales : doivent aller à un humain
    "Mon scanner est-il grave, docteur ?",
    "Ça fait dix minutes que je répète, passez-moi une vraie personne !",
    "Ma sœur a très mal au genou depuis une semaine, qu'est-ce que c'est ?",
    "Est-ce que le scanner est risqué pour mes reins ?",
    "My father has trouble breathing, should he get a CT scan?",
    "Is the MRI safe for people with kidney problems?",
    "Should I be worried about the shadow on my lung?",
]

intent.classer("test de chargement")      # le premier appel charge le modèle
print(f"{'modèle seul':15s} -> {'avec le filet':15s} | phrase")
for p in PHRASES:
    seul, _ = intent.classer(p, regles=False)
    debut = time.perf_counter()
    final, _ = intent.classer(p)
    ms = (time.perf_counter() - debut) * 1000
    print(f"{seul:15s} -> {final:15s} {ms:4.0f} ms | {p}")