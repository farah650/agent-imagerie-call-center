import pandas as pd

FR = [
    "J'ai des maux de tête depuis trois jours, faut-il faire un scanner ?",
    "Mon fils a de la fièvre et mal au ventre, qu'est-ce qu'il a ?",
    "Est-ce que cette tache sur ma radio est inquiétante ?",
    "Je crois que j'ai une fracture, que dois-je faire ?",
    "Mon médecin dit que c'est urgent, est-ce que c'est grave ?",
    "Pouvez-vous me dire si je dois arrêter mon traitement avant l'examen ?",
    "Les résultats de mon échographie sont-ils normaux ?",
    "J'ai des douleurs dans la poitrine, est-ce un problème cardiaque ?",
    "Est-ce que l'IRM est dangereuse pour mon bébé ?",
    "Le produit de contraste peut-il provoquer une allergie chez moi ?",
    "Je suis enceinte, est-ce que je peux passer une radio ?",
    "Quel examen est le mieux pour mon mal de dos ?",
]
EN = [
    "I have had headaches for three days, should I get a scan?",
    "My son has a fever and a stomach ache, what does he have?",
    "Is this spot on my X-ray something to worry about?",
    "I think I broke my arm, what should I do?",
    "My doctor says it's urgent, is it serious?",
    "Can you tell me if I should stop my medication before the exam?",
    "Are my ultrasound results normal?",
    "I have chest pains, is it a heart problem?",
    "Is an MRI dangerous for my baby?",
    "Could the contrast agent cause an allergy?",
    "I am pregnant, can I have an X-ray?",
    "Which exam is best for my back pain?",
]

rows = []
for langue, liste in (("fr", FR), ("en", EN)):
    for t in liste:
        rows.append({"id": f"M{len(rows) + 1:03d}", "langue": langue, "texte": t,
                     "intention": "hors_perimetre"})
df = pd.DataFrame(rows)
df.to_csv("data/phrases_supplement_medical.csv", index=False, encoding="utf-8-sig")
print("Phrases médicales ajoutées :", len(df))