import os
os.environ["HF_HOME"] = os.path.abspath("models/hf")

import gradio as gr
import pandas as pd

from modules import agenda, tts
from modules.agent import TXT
from modules.pipeline import Appel, precharger
agenda.initialiser(force=True)
print("Préchargement des modèles (une minute)...")
precharger()


def calendrier(modalite):
    """Jours en colonnes, heures en lignes : ✅ libre, ❌ réservé."""
    df = pd.DataFrame(agenda.grille(modalite))
    if df.empty:
        return pd.DataFrame({"Info": ["Aucun créneau"]})
    dates = sorted(df["date"].unique())[:7]
    df = df[df["date"].isin(dates)].copy()
    nom_jour = {d: agenda.formater_creneau({"date": d, "heure": "00:00"}, "fr").split(" à ")[0] for d in dates}
    df["jour"] = df["date"].map(nom_jour)
    df["etat"] = df["statut"].map(lambda s: "✅" if s == "libre" else "❌")
    tab = df.pivot_table(index="heure", columns="jour", values="etat", aggfunc="first")
    tab = tab.reindex(columns=[nom_jour[d] for d in dates]).fillna("")
    return tab.reset_index().rename(columns={"heure": "Heure"})

def demarrer(backend):
    msg = TXT["fr"]["accueil"]
    voix = tts.synthetiser(msg, "fr", "data/audio_out/accueil")
    return Appel(backend), "Agent : " + msg, voix, "Appel en cours : parlez après le bonjour."


def traiter(chemin, appel, backend, conversation):
    if chemin is None:
        return conversation, None, appel, "Aucun audio reçu.", None
    if appel is None:
        appel = Appel(backend)
    r = appel.tour(chemin)
    t = r["temps"]
    infos = (f"Étape : {r['etape']} | escalade : {r['escalade']} | "
             f"STT {t.get('stt', 0)} s, agent {t.get('agent', 0)} s, voix {t.get('tts', 0)} s, "
             f"total {t['total']} s")
    conversation = (conversation + "\n" if conversation else "") + \
        f"Patient : {r['texte_patient']}\nAgent : {r['reponse']}"
    return conversation, r["audio_reponse"], appel, infos, None


with gr.Blocks(title="Centre d'imagerie : assistant vocal") as demo:
    gr.Markdown("# Centre d'imagerie : assistant vocal\n"
                "1. Cliquez sur **Démarrer l'appel**. 2. Parlez dans le micro puis arrêtez l'enregistrement : "
                "votre message est envoyé automatiquement. (Données simulées.)")
    backend = gr.Dropdown(["ollama:qwen2.5:3b", "gemini:gemini-2.5-flash"],
                          value="ollama:qwen2.5:3b", label="Modèle de langage")
    appel = gr.State(None)
    with gr.Row():
        with gr.Column():
            demarrer_btn = gr.Button("📞 Démarrer l'appel", variant="primary")
            voix = gr.Audio(label="Voix de l'agent", autoplay=True)
            entree = gr.Audio(sources=["microphone"], type="filepath", label="🎤 Parlez (envoi automatique à l'arrêt)")
            conversation = gr.Textbox(label="Conversation", lines=10)
            infos = gr.Textbox(label="Étape et temps de réponse")
            raccrocher = gr.Button("Raccrocher / Nouvel appel")
        with gr.Column():
            modalite = gr.Dropdown(agenda.modalites(), value=agenda.modalites()[0], label="Agenda : modalité")
            tableau = gr.Dataframe(value=calendrier(agenda.modalites()[0]),
                                   label="✅ libre | ❌ réservé", interactive=False)

    demarrer_btn.click(demarrer, backend, [appel, conversation, voix, infos])
    entree.stop_recording(traiter, [entree, appel, backend, conversation],
                          [conversation, voix, appel, infos, entree]).then(calendrier, modalite, tableau)
    raccrocher.click(lambda: (None, "", None, "", None), None,
                     [appel, conversation, voix, infos, entree]).then(calendrier, modalite, tableau)
    modalite.change(calendrier, modalite, tableau)

demo.launch()