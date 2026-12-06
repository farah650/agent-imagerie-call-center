from modules import frustration

for p in ["Vous ne comprenez rien, c'est la troisième fois que je répète !", "This is useless, put me through to a real person.",
          "Bonjour, je voudrais un rendez-vous pour une IRM.", "20123456", "Oui, c'est correct.",
          "Le deuxième s'il vous plaît.", "Is the center open on Saturdays?"]:
    print(f"{frustration.score(p):.2f}  {'FRUSTRÉ' if frustration.est_frustre(p) else 'ok     '} | {p}")