import pandas as pd

fr = {
    "prise_rdv": [
        "Bonjour, j'aimerais fixer un rendez-vous pour une IRM du genou droit.",
        "Mon médecin m'envoie faire un scanner thoracique, je voudrais réserver.",
        "Je veux prendre rdv pour une échographie abdominale la semaine prochaine.",
        "Salut, c'est possible de me caler une radio du poignet gauche svp ?",
    ],
    "dispo_examen": [
        "Est-ce que l'IRM est disponible cette semaine ?",
        "Vous avez encore de la place pour un scanner demain ?",
        "Y a-t-il des créneaux libres pour une échographie la semaine prochaine ?",
        "Vous faites les radios sans rendez-vous ?",
    ],
    "dispo_medecin": [
        "Le radiologue sera là mardi ?",
        "Je voudrais savoir si le docteur est présent ce matin.",
        "Est-ce qu'il y a un médecin le dimanche ?",
        "Quel jour la radiologue consulte-t-elle ?",
    ],
    "info_generale": [
        "Vous êtes ouverts jusqu'à quelle heure ce soir ?",
        "C'est quelle adresse exactement ?",
        "Est-ce que vous prenez la mutuelle ?",
        "Je dois amener quoi comme papiers ?",
    ],
    "rdv_existant": [
        "J'ai un rendez-vous jeudi mais je ne pourrai pas venir, je dois le changer.",
        "Bonjour, je voudrais savoir si mon rendez-vous de demain est bien confirmé.",
        "Pouvez-vous annuler ma réservation de lundi ?",
        "Mon rendez-vous est à 10h, est-ce que je peux venir plus tard ?",
    ],
    "hors_perimetre": [
        "Ma mère a des vertiges depuis hier, est-ce qu'elle doit faire un scanner ?",
        "Mon IRM a montré quelque chose, c'est dangereux ?",
        "Je voudrais être remboursé, votre facture est fausse.",
        "Ça fait dix minutes que je répète, passez-moi une vraie personne !",
    ],
}

en = {
    "prise_rdv": [
        "Hi, I'd like to set up an appointment for a knee MRI.",
        "My GP is sending me for a chest CT scan, I want to book it.",
        "I want to make an appointment for an abdominal ultrasound next week.",
        "Hey, can you fit me in for a left wrist X-ray please?",
    ],
    "dispo_examen": [
        "Is the MRI machine free this week?",
        "Do you still have room for a CT scan tomorrow?",
        "Are there any open slots for an ultrasound next week?",
        "Do you do X-rays without an appointment?",
    ],
    "dispo_medecin": [
        "Will the radiologist be in on Tuesday?",
        "I'd like to know if the doctor is there this morning.",
        "Is there a physician on Sundays?",
        "Which day does the female radiologist see patients?",
    ],
    "info_generale": [
        "Until what time are you open tonight?",
        "What's the exact address?",
        "Do you take private health insurance?",
        "What paperwork do I need to bring?",
    ],
    "rdv_existant": [
        "I have an appointment on Thursday but I can't make it, I need to change it.",
        "Hello, I'd like to check that my appointment tomorrow is confirmed.",
        "Can you cancel my booking for Monday?",
        "My appointment is at 10, can I come a bit later?",
    ],
    "hors_perimetre": [
        "My mother has been dizzy since yesterday, does she need a CT scan?",
        "My MRI showed something, is it dangerous?",
        "I want a refund, your invoice is wrong.",
        "I've been repeating myself for ten minutes, get me a real person!",
    ],
}

rows = []
for langue, d in [("fr", fr), ("en", en)]:
    for intention, textes in d.items():
        for t in textes:
            rows.append({"id": f"D{len(rows) + 1:03d}", "langue": langue,
                         "texte": t, "intention": intention})

df = pd.DataFrame(rows)
df.to_csv("data/phrases_test_difficile.csv", index=False, encoding="utf-8-sig")
print("Phrases du jeu difficile :", len(df))
print(df.groupby(["intention", "langue"]).size())