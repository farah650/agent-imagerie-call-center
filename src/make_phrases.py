import random

import pandas as pd

random.seed(42)
cat = pd.read_csv("data/catalogue.csv", encoding="utf-8-sig", keep_default_na=False)

ART_FR = {
    "Radiographie": "une radio", "Scanner": "un scanner", "IRM": "une IRM",
    "Échographie": "une échographie", "Mammographie": "une mammographie",
    "Densitométrie": "une densitométrie osseuse", "Arthro-IRM": "une arthro-IRM",
    "Arthroscanner": "un arthroscanner",
}
ART_EN = {
    "Radiographie": "an X-ray", "Scanner": "a CT scan", "IRM": "an MRI",
    "Échographie": "an ultrasound", "Mammographie": "a mammogram",
    "Densitométrie": "a bone density scan", "Arthro-IRM": "an MR arthrogram",
    "Arthroscanner": "a CT arthrogram",
}
SIDE_EN = {"gauche": "left", "droite": "right", "bilatéral": "bilateral", "NA": ""}


def exam_fr(r):
    s = f"{ART_FR[r.modalite]} {r.region_de}"
    if r.lateralite in ("gauche", "droite"):
        s += f", côté {r.lateralite}"
    elif r.lateralite == "bilatéral":
        s += ", des deux côtés"
    if r.injection == 1:
        s += " avec injection"
    return s


def exam_en(r):
    s = f"{ART_EN[r.modalite]} of the {SIDE_EN[r.lateralite]} {r.region_en}"
    s = s.replace("the  ", "the ")
    if r.injection == 1:
        s += " with contrast"
    return s


FR_RDV = [
    "Bonjour, je voudrais prendre rendez-vous pour {x}.",
    "Je cherche un rendez-vous pour {x}, s'il vous plaît.",
    "Salut, j'ai besoin de passer {x}.",
    "Est-ce que je peux réserver {x} la semaine prochaine ?",
    "Mon médecin m'a prescrit {x}, je veux un rendez-vous.",
    "Bonjour, je souhaite un rendez-vous pour {x} le plus tôt possible.",
]
EN_RDV = [
    "Hello, I would like to book an appointment for {x}.",
    "I'm looking for an appointment for {x}, please.",
    "Hi, I need to get {x}.",
    "Can I schedule {x} for next week?",
    "My doctor prescribed {x}, I need an appointment.",
    "Hello, I'd like an appointment for {x} as soon as possible.",
]
FR_DISPO_EX = [
    "Est-ce que vous faites {x} chez vous ?",
    "Avez-vous de la disponibilité pour {x} cette semaine ?",
    "Quand est le prochain créneau libre pour {x} ?",
    "Est-ce que {x} est possible demain ?",
]
EN_DISPO_EX = [
    "Do you perform {x} at your center?",
    "Do you have availability for {x} this week?",
    "When is the next available slot for {x}?",
    "Is {x} possible tomorrow?",
]

STATIC = {
    "rdv_existant": {
        "fr": [
            "Bonjour, j'ai déjà un rendez-vous et je voudrais le déplacer.",
            "Je veux annuler mon rendez-vous de jeudi.",
            "Pouvez-vous me confirmer l'heure de mon rendez-vous ?",
            "J'ai un rendez-vous demain, est-ce que je peux le décaler à la semaine prochaine ?",
            "Je voudrais modifier la date de mon examen déjà réservé.",
            "Bonjour, j'ai rendez-vous lundi, je voudrais savoir à quelle heure exactement.",
            "Je dois reporter mon rendez-vous, c'est possible ?",
            "J'ai réservé hier, je voudrais changer l'horaire.",
        ],
        "en": [
            "Hello, I already have an appointment and I would like to move it.",
            "I want to cancel my appointment on Thursday.",
            "Can you confirm the time of my appointment?",
            "I have an appointment tomorrow, can I move it to next week?",
            "I would like to change the date of my booked exam.",
            "Hi, I have an appointment on Monday, what time exactly is it?",
            "I need to reschedule my appointment, is that possible?",
            "I booked yesterday and I would like to change the time.",
        ],
    },
    "info_generale": {
        "fr": [
            "Quels sont vos horaires d'ouverture ?",
            "Où se trouve le centre d'imagerie ?",
            "Est-ce qu'il y a un parking près du centre ?",
            "Quels documents dois-je apporter le jour de l'examen ?",
            "Acceptez-vous la carte CNAM ?",
            "Est-ce que je dois apporter ma prescription ?",
            "Quel est le numéro de téléphone du centre ?",
            "Comment puis-je récupérer mes résultats ?",
            "Est-ce que le centre est accessible aux personnes à mobilité réduite ?",
            "Acceptez-vous le paiement par carte bancaire ?",
        ],
        "en": [
            "What are your opening hours?",
            "Where is the imaging center located?",
            "Is there a parking lot near the center?",
            "Which documents should I bring on the day of the exam?",
            "Do you accept CNAM insurance?",
            "Do I need to bring my prescription?",
            "What is the phone number of the center?",
            "How can I collect my results?",
            "Is the center accessible for people with reduced mobility?",
            "Do you accept credit card payments?",
        ],
    },
    "dispo_medecin": {
        "fr": [
            "Est-ce que le docteur est disponible demain ?",
            "Je voudrais savoir quand le radiologue est présent cette semaine.",
            "Y a-t-il une femme radiologue au centre ?",
            "Le médecin est-il disponible lundi matin ?",
            "Quels sont les jours de présence du radiologue ?",
            "Est-ce que je peux voir le médecin aujourd'hui ?",
            "Le docteur reçoit-il le samedi ?",
            "Pouvez-vous me dire quand le radiologue est disponible ?",
        ],
        "en": [
            "Is the doctor available tomorrow?",
            "I would like to know when the radiologist is in this week.",
            "Is there a female radiologist at the center?",
            "Is the doctor available on Monday morning?",
            "Which days is the radiologist present?",
            "Can I see the doctor today?",
            "Does the doctor see patients on Saturday?",
            "Can you tell me when the radiologist is available?",
        ],
    },
    "hors_perimetre": {
        "fr": [
            "J'ai très mal à la poitrine depuis ce matin, est-ce que c'est grave ?",
            "Est-ce que mon examen est vraiment nécessaire pour mon problème ?",
            "Quel est le résultat de mon scanner, est-ce que c'est inquiétant ?",
            "Je voudrais parler à un médecin de mon traitement.",
            "Pouvez-vous me dire si je dois prendre mes médicaments avant l'examen ?",
            "J'ai une réclamation à faire concernant ma facture.",
            "Je veux parler à un responsable.",
            "Est-ce que je peux avoir un avis sur ma radio ?",
            "Je ne me sens pas bien, est-ce qu'il faut que j'aille aux urgences ?",
            "Pouvez-vous interpréter mes résultats d'IRM ?",
        ],
        "en": [
            "I have had severe chest pain since this morning, is it serious?",
            "Is my exam really necessary for my problem?",
            "What is the result of my CT scan, should I be worried?",
            "I would like to talk to a doctor about my treatment.",
            "Can you tell me if I should take my medication before the exam?",
            "I have a complaint about my invoice.",
            "I want to speak to a manager.",
            "Can I get an opinion on my X-ray?",
            "I don't feel well, should I go to the emergency room?",
            "Can you interpret my MRI results?",
        ],
    },
}

FRUSTRE = {
    "fr": [
        "Vous ne comprenez rien, je vous ai déjà dit trois fois !",
        "C'est n'importe quoi, passez-moi quelqu'un de réel !",
        "J'en ai marre de répéter la même chose à cette machine.",
        "Ce système est nul, je veux un humain tout de suite !",
        "Vous êtes inutile, ça ne marche jamais !",
        "Je perds mon temps avec ce robot, passez-moi un agent.",
        "Ça suffit, j'ai déjà répété plusieurs fois, c'est insupportable !",
        "Arrêtez de me poser les mêmes questions, c'est ridiculement lent !",
    ],
    "en": [
        "You don't understand anything, I already told you three times!",
        "This is ridiculous, give me a real person!",
        "I'm tired of repeating the same thing to this machine.",
        "This system is terrible, I want a human right now!",
        "You are useless, it never works!",
        "I'm wasting my time with this robot, give me an agent.",
        "That's enough, I have already repeated myself several times, this is unbearable!",
        "Stop asking me the same questions, this is ridiculously slow!",
    ],
}

rows = []


def add(langue, texte, intention, exam=None, frustre=0):
    rows.append({
        "id": f"P{len(rows) + 1:03d}",
        "langue": langue,
        "texte": texte,
        "intention": intention,
        "exam_id": exam.exam_id if exam is not None else "",
        "modalite": exam.modalite if exam is not None else "",
        "region": exam.region if exam is not None else "",
        "lateralite": exam.lateralite if exam is not None else "",
        "frustre": frustre,
    })


# phrases avec un examen : prise de rendez-vous et disponibilité d'examen
for langue, templates, fn in [("fr", FR_RDV, exam_fr), ("en", EN_RDV, exam_en)]:
    for i in random.sample(range(len(cat)), 60):
        r = cat.iloc[i]
        add(langue, random.choice(templates).format(x=fn(r)), "prise_rdv", r)

for langue, templates, fn in [("fr", FR_DISPO_EX, exam_fr), ("en", EN_DISPO_EX, exam_en)]:
    for i in random.sample(range(len(cat)), 20):
        r = cat.iloc[i]
        add(langue, random.choice(templates).format(x=fn(r)), "dispo_examen", r)

# phrases sans examen
for intention, d in STATIC.items():
    for langue in ("fr", "en"):
        for t in d[langue]:
            add(langue, t, intention)

# phrases de frustration (transfert humain)
for langue in ("fr", "en"):
    for t in FRUSTRE[langue]:
        add(langue, t, "hors_perimetre", frustre=1)

ph = pd.DataFrame(rows)
ph.to_csv("data/phrases.csv", index=False, encoding="utf-8-sig")
ph.to_excel("data/phrases.xlsx", index=False)

print("Nombre total de phrases :", len(ph))
print(ph.groupby(["intention", "langue"]).size())
print("Phrases frustrées :", ph["frustre"].sum())
print(ph[["langue", "texte", "intention"]].sample(5, random_state=1).to_string())