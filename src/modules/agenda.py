import random
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
DB = RACINE / "data" / "agenda.db"

MODALITES = ["Radiographie", "Scanner", "IRM", "Échographie", "Mammographie",
             "Densitométrie", "Arthro-IRM", "Arthroscanner"]
LUNDI_VENDREDI = {0, 1, 2, 3, 4}
LUNDI_SAMEDI = {0, 1, 2, 3, 4, 5}
JOURS_OUVERTS = {"IRM": LUNDI_VENDREDI, "Arthro-IRM": LUNDI_VENDREDI}
HEURES = [f"{h:02d}:{m:02d}" for h in range(8, 18) for m in (0, 30)]   # 08:00 à 17:30

JOURS_FR = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"]
MOIS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
           "septembre", "octobre", "novembre", "décembre"]
JOURS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MOIS_EN = ["January", "February", "March", "April", "May", "June", "July", "August",
           "September", "October", "November", "December"]


def _connexion():
    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con


def initialiser(jours=14, taux_occupe=0.4, seed=42, force=False):
    """Crée l'agenda simulé (tables + créneaux). force=True le recrée de zéro."""
    con = _connexion()
    if force:
        con.executescript("DROP TABLE IF EXISTS rendez_vous; DROP TABLE IF EXISTS creneaux;")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS creneaux (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            modalite TEXT NOT NULL, date TEXT NOT NULL, heure TEXT NOT NULL,
            statut TEXT NOT NULL DEFAULT 'libre');
        CREATE TABLE IF NOT EXISTS rendez_vous (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            creneau_id INTEGER NOT NULL REFERENCES creneaux(id),
            exam_id TEXT NOT NULL, patient_nom TEXT, patient_tel TEXT,
            statut TEXT NOT NULL DEFAULT 'confirme', cree_le TEXT NOT NULL);
    """)
    if con.execute("SELECT COUNT(*) FROM creneaux").fetchone()[0] == 0:
        rng = random.Random(seed)
        debut = date.today() + timedelta(days=1)
        lignes = []
        for d in range(jours):
            jour = debut + timedelta(days=d)
            for mod in MODALITES:
                if jour.weekday() not in JOURS_OUVERTS.get(mod, LUNDI_SAMEDI):
                    continue
                for h in HEURES:
                    statut = "reserve" if rng.random() < taux_occupe else "libre"
                    lignes.append((mod, jour.isoformat(), h, statut))
        con.executemany("INSERT INTO creneaux (modalite, date, heure, statut) VALUES (?,?,?,?)",
                        lignes)
    con.commit()
    con.close()


def prochaine_date(jour_semaine):
    """Date ISO de la prochaine occurrence d'un jour (0 = lundi ... 6 = dimanche), à partir de demain."""
    d = date.today() + timedelta(days=1)
    while d.weekday() != jour_semaine:
        d += timedelta(days=1)
    return d.isoformat()


def creneaux_libres(modalite, a_partir_du=None, limite=3, jour=None, periode=None):
    """Prochains créneaux libres d'une modalité. periode : 'matin' ou 'apres_midi'."""
    sql = ("SELECT id, modalite, date, heure FROM creneaux "
           "WHERE modalite=? AND statut='libre' AND date>=?")
    params = [modalite, a_partir_du or (date.today() + timedelta(days=1)).isoformat()]
    if jour:
        sql += " AND date=?"
        params.append(jour)
    if periode == "matin":
        sql += " AND heure < '12:00'"
    elif periode == "apres_midi":
        sql += " AND heure >= '12:00'"
    sql += " ORDER BY date, heure LIMIT ?"
    params.append(limite)
    con = _connexion()
    res = [dict(r) for r in con.execute(sql, params)]
    con.close()
    return res


def reserver(creneau_id, exam_id, nom, telephone):
    """Réserve un créneau. Retourne l'identifiant du rendez-vous, ou None si le créneau est déjà pris."""
    con = _connexion()
    try:
        cur = con.execute("UPDATE creneaux SET statut='reserve' WHERE id=? AND statut='libre'",
                          (creneau_id,))
        if cur.rowcount != 1:
            con.rollback()
            return None
        cur = con.execute(
            "INSERT INTO rendez_vous (creneau_id, exam_id, patient_nom, patient_tel, cree_le) "
            "VALUES (?,?,?,?,?)",
            (creneau_id, exam_id, nom, telephone, datetime.now().isoformat(timespec="seconds")))
        con.commit()
        return cur.lastrowid
    finally:
        con.close()


def annuler(rdv_id):
    """Annule un rendez-vous confirmé et libère son créneau."""
    con = _connexion()
    try:
        r = con.execute("SELECT creneau_id FROM rendez_vous WHERE id=? AND statut='confirme'",
                        (rdv_id,)).fetchone()
        if not r:
            return False
        con.execute("UPDATE rendez_vous SET statut='annule' WHERE id=?", (rdv_id,))
        con.execute("UPDATE creneaux SET statut='libre' WHERE id=?", (r["creneau_id"],))
        con.commit()
        return True
    finally:
        con.close()


def rdv_du_patient(telephone):
    """Rendez-vous confirmés d'un patient (retrouvés par son numéro, fictif)."""
    con = _connexion()
    res = [dict(r) for r in con.execute(
        "SELECT r.id, r.exam_id, c.modalite, c.date, c.heure FROM rendez_vous r "
        "JOIN creneaux c ON c.id = r.creneau_id "
        "WHERE r.patient_tel=? AND r.statut='confirme' ORDER BY c.date, c.heure", (telephone,))]
    con.close()
    return res


def formater_creneau(c, langue="fr"):
    """Texte lisible d'un créneau : 'mardi 1 décembre à 10 h 30' ou 'Tuesday, December 1 at 10:30 a.m.'"""
    d = date.fromisoformat(c["date"])
    h, m = int(c["heure"][:2]), int(c["heure"][3:])
    if langue == "fr":
        heure = f"{h} h" if m == 0 else f"{h} h {m:02d}"
        return f"{JOURS_FR[d.weekday()]} {d.day} {MOIS_FR[d.month - 1]} à {heure}"
    h12 = h if 1 <= h <= 12 else abs(h - 12)
    return (f"{JOURS_EN[d.weekday()]}, {MOIS_EN[d.month - 1]} {d.day} at "
            f"{h12}:{m:02d} {'AM' if h < 12 else 'PM'}")
def modalites():
    """Liste des modalités présentes dans l'agenda (IRM, Scanner, ...)."""
    con = _connexion()
    res = [r[0] for r in con.execute("SELECT DISTINCT modalite FROM creneaux ORDER BY modalite")]
    con.close()
    return res


def grille(modalite):
    """Tous les créneaux d'une modalité : date, heure, statut (sans aucune donnée patient)."""
    con = _connexion()
    res = [dict(r) for r in con.execute(
        "SELECT date, heure, statut FROM creneaux WHERE modalite=? ORDER BY date, heure", [modalite])]
    con.close()
    return res