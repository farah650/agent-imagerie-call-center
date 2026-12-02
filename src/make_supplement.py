import pandas as pd

DATA = {
    "dispo_examen": {
        "fr": [
            "Y a-t-il un créneau libre pour un scanner demain matin ?",
            "Quand pourrais-je passer une échographie, vous avez des disponibilités ?",
            "Vous avez encore des places pour une mammographie vendredi ?",
            "Est-ce possible de faire une radio aujourd'hui ?",
            "Je voudrais savoir si l'IRM du genou est disponible la semaine prochaine.",
            "Vous pouvez faire une densitométrie osseuse ce mois-ci ?",
        ],
        "en": [
            "Is there a free slot for a CT scan tomorrow morning?",
            "When could I get an ultrasound, do you have any openings?",
            "Do you still have spots for a mammogram on Friday?",
            "Can I have an X-ray done today?",
            "I'd like to know if the knee MRI is available next week.",
            "Are you able to do a bone density scan this month?",
        ],
    },
    "info_generale": {
        "fr": [
            "Vous fermez à quelle heure le samedi ?",
            "Je peux me garer où ?",
            "Il faut apporter quoi le jour de l'examen ?",
            "Vous acceptez quelles assurances ?",
            "Combien de temps pour avoir les résultats ?",
            "Le centre est-il adapté aux fauteuils roulants ?",
        ],
        "en": [
            "What time do you close on Saturdays?",
            "Where can I park?",
            "What should I bring on the day of the exam?",
            "Which insurance plans do you accept?",
            "How long do I wait for the results?",
            "Is the center suitable for wheelchairs?",
        ],
    },
    "dispo_medecin": {
        "fr": [
            "Le docteur reçoit quels jours cette semaine ?",
            "Y a-t-il un radiologue disponible jeudi ?",
            "Je voudrais voir une femme radiologue, quand est-elle là ?",
            "Le médecin est-il présent samedi matin ?",
        ],
        "en": [
            "Which days does the doctor see patients this week?",
            "Is a radiologist available on Thursday?",
            "I'd like to see a female radiologist, when is she in?",
            "Is the doctor in on Saturday morning?",
        ],
    },
    "rdv_existant": {
        "fr": [
            "Je dois annuler le rendez-vous que j'ai pris pour demain.",
            "Pouvez-vous reporter mon examen de mercredi à vendredi ?",
            "J'ai réservé une IRM, je voudrais vérifier la date.",
            "Je voudrais confirmer mon rendez-vous de lundi.",
        ],
        "en": [
            "I need to cancel the appointment I booked for tomorrow.",
            "Can you move my exam from Wednesday to Friday?",
            "I booked an MRI and I would like to check the date.",
            "I want to confirm my appointment on Monday.",
        ],
    },
    "hors_perimetre": {
        "fr": [
            "Est-ce que mes résultats montrent quelque chose d'anormal ?",
            "Je ressens une douleur au genou, que dois-je faire ?",
            "Je veux contester le montant de ma facture.",
            "Passez-moi un responsable immédiatement.",
        ],
        "en": [
            "Do my results show anything abnormal?",
            "I feel pain in my knee, what should I do?",
            "I want to dispute the amount on my invoice.",
            "Put me through to a manager right away.",
        ],
    },
}

rows = []
for intention, d in DATA.items():
    for langue in ("fr", "en"):
        for t in d[langue]:
            rows.append({"id": f"S{len(rows) + 1:03d}", "langue": langue,
                         "texte": t, "intention": intention})

df = pd.DataFrame(rows)
df.to_csv("data/phrases_supplement.csv", index=False, encoding="utf-8-sig")
print("Phrases supplémentaires :", len(df))
print(df.groupby(["intention", "langue"]).size())