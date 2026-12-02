import sqlite3

from modules import agenda

agenda.initialiser(force=True)

con = sqlite3.connect(agenda.DB)
print("Créneaux par modalité (libres / total) :")
for mod, libres, total in con.execute(
        "SELECT modalite, SUM(statut='libre'), COUNT(*) FROM creneaux GROUP BY modalite"):
    print(f"  {mod:15s} {libres:4d} / {total:4d}")
con.close()

libres = agenda.creneaux_libres("IRM", limite=3)
print("\nTrois prochains créneaux IRM libres :")
for c in libres:
    print("  FR :", agenda.formater_creneau(c, "fr"), "| EN :", agenda.formater_creneau(c, "en"))

c = libres[0]
rdv = agenda.reserver(c["id"], "EX094", "Patient Fictif", "20000000")
print("\nRéservation du premier créneau :", rdv)
print("Même créneau réservé une 2e fois (doit être None) :",
      agenda.reserver(c["id"], "EX094", "Autre Fictif", "21111111"))
print("Créneau encore libre après réservation (doit être False) :",
      c["id"] in [x["id"] for x in agenda.creneaux_libres("IRM", limite=100)])
print("Rendez-vous du patient :", agenda.rdv_du_patient("20000000"))
print("Annulation :", agenda.annuler(rdv))
print("Créneau libre à nouveau (doit être True) :",
      c["id"] in [x["id"] for x in agenda.creneaux_libres("IRM", limite=100)])
print("Matin seulement :", [x["heure"] for x in agenda.creneaux_libres("IRM", limite=3, periode="matin")])