from pathlib import Path

import pandas as pd
from fastapi import APIRouter
from fastapi.responses import FileResponse

from modules import agenda

WEB = Path(__file__).resolve().parents[1] / "web"
router = APIRouter()


@router.get("/api/agenda")
def api_agenda(modalite: str = ""):
    mods = [str(m) for m in agenda.modalites()]
    mod = modalite if modalite in mods else mods[0]
    df = pd.DataFrame(agenda.grille(mod))
    vide = {"modalites": mods, "modalite": mod, "jours": [], "heures": [], "cases": {},
            "total_libres": 0, "total_pris": 0}
    if df.empty:
        return vide

    jours, total_libres = [], 0
    for d in sorted(df["date"].astype(str).unique()):
        sous = df[df["date"].astype(str) == d]
        libres = int((sous["statut"] == "libre").sum())
        total_libres += libres
        label = agenda.formater_creneau({"date": d, "heure": "00:00"}, "fr").split(" à ")[0]
        jours.append({"date": d, "label": label, "libres": libres, "pris": int(len(sous)) - libres})
    cases = {f"{r.date}|{r.heure}": ("libre" if r.statut == "libre" else "pris") for r in df.itertuples()}
    return {"modalites": mods, "modalite": mod, "jours": jours,
            "heures": sorted(str(h) for h in df["heure"].unique()), "cases": cases,
            "total_libres": total_libres, "total_pris": int(len(df)) - total_libres}


@router.get("/agenda.js")
def script_agenda():
    return FileResponse(WEB / "agenda.js", media_type="application/javascript")