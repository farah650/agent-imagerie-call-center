import pandas as pd

FR_POS = [
    "Vous ne comprenez rien, je vous l'ai déjà dit trois fois !", "C'est la quatrième fois que je répète la même chose.",
    "Mais écoutez-moi enfin, ce n'est pas ce que j'ai demandé !", "Ce système est complètement nul.",
    "Vous êtes inutile, passez-moi quelqu'un de réel.", "J'en ai marre de parler à une machine.",
    "Ça ne marche jamais avec vous, c'est insupportable !", "Vous tournez en rond depuis dix minutes.",
    "Arrêtez de me poser toujours la même question !", "Je perds mon temps avec ce robot.",
    "Non non non, ce n'est pas du tout ça, vous n'écoutez pas !", "C'est ridicule, une simple réservation et vous n'y arrivez pas.",
    "Franchement, votre assistant ne sert à rien.", "Ça suffit, je veux parler à un humain tout de suite !",
    "Je me répète depuis le début et vous ne comprenez toujours pas.", "Quelle perte de temps, ce service automatique est lamentable.",
    "Vous êtes complètement à côté de la plaque.", "J'ai dit gauche, pas droite, vous le faites exprès ?",
    "Mais c'est pas possible, vous êtes sourd ou quoi ?", "Je vais raccrocher, ce truc ne comprend rien.",
    "C'est exaspérant, personne ne m'écoute.", "Votre robot est une catastrophe.",
    "Vous répondez n'importe quoi à chaque fois !", "Pourquoi vous ne comprenez jamais ce que je dis ?",
]
EN_POS = [
    "You don't understand anything, I already told you three times!", "This is the fourth time I'm repeating the same thing.",
    "Listen to me, that is not what I asked for!", "This system is completely useless.",
    "You are useless, give me a real person.", "I'm sick of talking to a machine.",
    "It never works with you, this is unbearable!", "We have been going in circles for ten minutes.",
    "Stop asking me the same question over and over!", "I'm wasting my time with this robot.",
    "No no no, that's not it at all, you're not listening!", "This is ridiculous, a simple booking and you can't manage it.",
    "Honestly, your assistant is good for nothing.", "That's enough, I want to talk to a human right now!",
    "I have been repeating myself since the start and you still don't get it.", "What a waste of time, this automated service is terrible.",
    "You are completely missing the point.", "I said left, not right, are you doing this on purpose?",
    "This is impossible, are you deaf or what?", "I'm hanging up, this thing understands nothing.",
    "This is infuriating, nobody listens to me.", "Your bot is a disaster.",
    "You answer nonsense every single time!", "Why do you never understand what I say?",
]
# négatifs difficiles : jamais frustré envers le système
FR_NEG = ["Pourriez-vous répéter, je n'ai pas compris ?", "Je préférerais parler à une personne si possible.",
          "Merci, c'est parfait.", "Non, pas ce créneau, le suivant.", "La facture est erronée, pouvez-vous la corriger ?",
          "Je suis pressé, avez-vous plus tôt ?", "Désolé, pouvez-vous parler plus lentement ?", "Je suis ravi, merci pour votre aide."]
EN_NEG = ["Could you repeat that, I did not understand?", "I would prefer to speak to a person if possible.",
          "Thanks, that's perfect.", "No, not that slot, the next one.", "The invoice is wrong, can you correct it?",
          "I'm in a hurry, anything sooner?", "Sorry, could you speak more slowly?", "I'm delighted, thank you for your help."]

TEST_POS_FR = [
    "Je vous ai donné mon nom deux fois déjà, vous êtes sérieux ?", "Ce n'est pas possible d'être aussi mauvais, comment ça peut être si compliqué ?",
    "Vous ne m'écoutez absolument pas, c'est agaçant.", "Bon, ce robot est une blague, je veux un vrai conseiller.",
    "Encore une erreur, vous le faites exprès ou quoi ?", "Depuis le début vous comprenez de travers, c'est épuisant.",
    "Quel service lamentable, une machine incapable de noter un rendez-vous.", "Je répète pour la cinquième fois, écoutez-moi !",
    "Vous êtes nul, franchement.", "C'est n'importe quoi, ça n'avance pas du tout !",
    "Ça m'énerve, vous posez toujours les mêmes questions.", "Arrêtez de me faire perdre mon temps avec vos réponses idiotes !"]
TEST_POS_EN = [
    "I've given you my name twice already, are you serious?", "How can it be this complicated, you keep getting it wrong?",
    "You are not listening to me at all, it's annoying.", "Okay, this bot is a joke, I want a real advisor.",
    "Another mistake, are you doing this on purpose?", "You have misunderstood me from the start, this is exhausting.",
    "What a terrible service, a machine that can't write down an appointment.", "I'm repeating this for the fifth time, listen to me!",
    "You are rubbish, honestly.", "This is nonsense, nothing is moving forward!",
    "It drives me crazy, you keep asking the same questions.", "Stop wasting my time with your stupid answers!"]
TEST_NEG_FR = [
    "Bonjour, je voudrais un rendez-vous pour une IRM du genou.", "Pouvez-vous répéter la date, s'il vous plaît ?",
    "Merci beaucoup, c'est très clair.", "Je voudrais parler à un conseiller, s'il vous plaît.", "Non, plutôt le deuxième créneau.",
    "Votre facture me semble trop élevée, pouvez-vous vérifier ?", "Je suis un peu pressé, vous avez quelque chose plus tôt ?",
    "Excusez-moi, je n'ai pas bien entendu.", "Ça me va, parfait.", "Je suis très content du service, merci.",
    "Il y a un parking près du centre ?", "Non merci, ce sera tout."]
TEST_NEG_EN = [
    "Hello, I would like an appointment for a knee MRI.", "Could you repeat the date, please?",
    "Thank you very much, that's very clear.", "I would like to speak to an advisor, please.", "No, the second slot instead.",
    "My invoice seems too high, could you check it?", "I'm in a bit of a hurry, do you have anything earlier?",
    "Sorry, I didn't hear that properly.", "That works for me, perfect.", "I'm very happy with the service, thanks.",
    "Is there a parking lot near the center?", "No thank you, that will be all."]


def varier(phrase, prefixes):
    """Multiplie les exemples positifs avec des débuts de phrase."""
    out = []
    for p in prefixes:
        mot = phrase.split()[0]
        corps = phrase if mot == "I" or mot.startswith("I'") else phrase[0].lower() + phrase[1:]
        out.append(p + corps if p else phrase)
    return out


rows = [{"texte": v, "langue": "fr", "frustre": 1} for t in FR_POS for v in varier(t, ["", "Écoutez, ", "Franchement, "])]
rows += [{"texte": v, "langue": "en", "frustre": 1} for t in EN_POS for v in varier(t, ["", "Listen, ", "Honestly, "])]
ph = pd.read_csv("data/phrases.csv", encoding="utf-8-sig", keep_default_na=False)
rows += [{"texte": r.texte, "langue": r.langue, "frustre": int(r.frustre)} for r in ph.itertuples()]
rows += [{"texte": t, "langue": "fr", "frustre": 0} for t in FR_NEG]
rows += [{"texte": t, "langue": "en", "frustre": 0} for t in EN_NEG]
train = pd.DataFrame(rows).drop_duplicates("texte").reset_index(drop=True)

test = pd.DataFrame([{"texte": t, "langue": l, "frustre": y} for l, y, L in
                     [("fr", 1, TEST_POS_FR), ("en", 1, TEST_POS_EN), ("fr", 0, TEST_NEG_FR), ("en", 0, TEST_NEG_EN)] for t in L])

doublons = set(train["texte"]) & set(test["texte"])
if doublons:
    print("Retirées de l'entraînement (présentes dans le test) :", len(doublons))
    train = train[~train["texte"].isin(doublons)].reset_index(drop=True)
train.to_csv("data/frustration_train.csv", index=False, encoding="utf-8-sig")
test.to_csv("data/frustration_test.csv", index=False, encoding="utf-8-sig")
print("Train :", len(train), "dont", int(train.frustre.sum()), "frustrées | Test :", len(test), "dont", int(test.frustre.sum()))