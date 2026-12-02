import re

import pandas as pd

g = pd.read_excel("results/tts_grille_ecoute.xlsx")
cle = pd.read_csv("results/tts_cle_secrete.csv", encoding="utf-8-sig", keep_default_na=False)

colonnes = [c for c in g.columns if re.match(r"a\d+_(intelligibilite|naturel)$", c)]
longue = g.melt(id_vars=["echantillon", "langue"], value_vars=colonnes,
                var_name="col", value_name="note")
longue["note"] = pd.to_numeric(longue["note"], errors="coerce")
longue = longue.dropna(subset=["note"])
if longue.empty:
    raise SystemExit("La grille est vide : faites-la remplir avant de lancer ce script.")

longue["auditeur"] = longue["col"].str.extract(r"a(\d+)_")[0]
longue["critere"] = longue["col"].str.extract(r"_(\w+)$")[0]
longue = longue.merge(cle[["echantillon", "moteur"]], on="echantillon")

resume = (longue.groupby(["moteur", "langue", "critere"])
          .agg(note_moyenne=("note", "mean"), nb_notes=("note", "count"),
               nb_auditeurs=("auditeur", "nunique"))
          .round(2).reset_index())
resume.to_csv("results/tts_ecoute_resume.csv", index=False, encoding="utf-8-sig")

print("===== NOTES D'ÉCOUTE (1 à 5) =====")
print(resume.to_string(index=False))

global_moteur = longue.groupby("moteur")["note"].mean().round(2)
print("\nMoyenne globale par moteur (cible : 3,5 ou plus) :")
print(global_moteur.to_string())
print("\nNombre d'auditeurs :", longue["auditeur"].nunique(), "(cible : 5 ou plus)")