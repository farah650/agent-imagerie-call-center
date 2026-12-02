import re

# Le système n'évalue jamais un contenu médical (gravité, urgence, symptômes, risques d'un examen).
# Un mot-clé de cette liste suffit à transférer la conversation à un humain.
RE_MEDICAL = re.compile(
    r"douleur|vertige|dizzy|\bpains?\b|\bdanger\w*|\bgrave\b|serious|médicament|medication|"
    r"symptôm|symptom|mal au|mal à|maux de|fièvre|fever|enceinte|pregnan|allergi|breathing|"
    r"respir|anormal|abnormal|urgent|urgence|emergency|\bsafe\b|\bsafety\b|\brisk\w*|risqu\w*|"
    r"health problem|kidney problem|heart problem|problème de santé|problèmes? (rénaux|cardiaques)|"
    r"pacemaker|stimulateur|claustrophob", re.I)


def contenu_medical(texte):
    """True si la phrase contient un mot lié à la santé : à transférer à un humain."""
    return bool(RE_MEDICAL.search(texte))