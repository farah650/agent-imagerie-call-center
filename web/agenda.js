/* Calendrier de l'agenda : créneaux libres et réservés, mis à jour en direct.
   S'ajoute à la page avec :  <script src="/agenda.js"></script>  (avant </body>) */
(function () {
  if (window.__agenda) return;
  window.__agenda = true;

  const css = `
  #ag-open{position:fixed;right:20px;bottom:20px;z-index:50;display:flex;gap:10px;align-items:center;border:0;border-radius:999px;
    padding:12px 20px;font:600 15px "Segoe UI",system-ui,sans-serif;color:#fff;background:#10243a;cursor:pointer;box-shadow:0 4px 14px rgba(16,36,58,.35)}
  #ag-open b{background:#2f9e5f;border-radius:999px;padding:2px 9px;font-size:13px}
  #ag-panel{position:fixed;top:0;right:0;bottom:0;z-index:60;width:min(640px,100vw);background:#fff;display:none;flex-direction:column;
    box-shadow:-8px 0 30px rgba(16,36,58,.3);font:14px/1.45 "Segoe UI",system-ui,sans-serif;color:#18232e}
  #ag-panel.on{display:flex}
  #ag-panel header{background:#10243a;color:#fff;padding:14px 18px;display:flex;gap:12px;align-items:center}
  #ag-panel header h2{font-size:16px;font-weight:650;flex:1;margin:0}
  #ag-panel select{font:inherit;padding:6px 8px;border-radius:6px;border:0}
  #ag-close{background:#2b5073;color:#fff;border:0;border-radius:6px;padding:7px 12px;font:inherit;font-weight:600;cursor:pointer}
  #ag-bar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;padding:12px 18px;border-bottom:1px solid #d9e1e8}
  #ag-bar .k{display:flex;gap:6px;align-items:center;font-size:13px}
  .ag-sw{width:46px;height:22px;border-radius:4px;display:inline-grid;place-items:center;font-size:11px;font-weight:600}
  .ag-libre{background:#d7efe0;color:#14452a;border:1px solid #9fcfb2}
  .ag-pris{color:#5b2a24;border:1px solid #d6aaa4;background:repeating-linear-gradient(45deg,#f3d9d5,#f3d9d5 5px,#ecc5bf 5px,#ecc5bf 10px)}
  #ag-bar .sp{flex:1}
  #ag-bar button{border:1px solid #d9e1e8;background:#fff;border-radius:6px;padding:5px 11px;font:inherit;cursor:pointer}
  #ag-bar button:disabled{opacity:.4;cursor:default}
  #ag-grid{flex:1;overflow:auto;padding:12px 18px 18px}
  #ag-grid table{border-collapse:separate;border-spacing:4px;width:100%}
  #ag-grid th{font-weight:600;text-align:center;font-size:13px;white-space:nowrap}
  #ag-grid thead th small{display:block;font-weight:400;color:#5d6e7e}
  #ag-grid thead th em{display:block;font-style:normal;font-size:11.5px;color:#2b7a4b}
  #ag-grid tbody th{text-align:right;padding-right:6px;color:#5d6e7e;font-variant-numeric:tabular-nums}
  #ag-grid td{height:30px;border-radius:5px;text-align:center;font-size:12px;font-weight:600;min-width:62px}
  #ag-grid td.v{background:#f1f4f7;color:#9aa8b5;font-weight:400}
  #ag-grid td.flash{animation:agf 2.4s ease-out}
  @keyframes agf{0%,40%{outline:3px solid #b3362b;outline-offset:1px}100%{outline:3px solid transparent}}
  #ag-msg{padding:0 18px 12px;color:#5d6e7e;font-size:12.5px}
  @media(prefers-reduced-motion:reduce){#ag-grid td.flash{animation:none}}`;

  const st = document.createElement("style");
  st.textContent = css;
  document.head.appendChild(st);

  const btn = document.createElement("button");
  btn.id = "ag-open";
  btn.innerHTML = '<span>Agenda</span><b id="ag-badge">–</b>';
  const panel = document.createElement("aside");
  panel.id = "ag-panel";
  panel.setAttribute("aria-label", "Calendrier des rendez-vous");
  panel.innerHTML =
    '<header><h2>Agenda des rendez-vous</h2><label for="ag-mod" style="font-size:13px">Modalité</label><select id="ag-mod"></select>' +
    '<button id="ag-close">Fermer</button></header>' +
    '<div id="ag-bar"><span class="k"><span class="ag-sw ag-libre">Libre</span>créneau disponible</span>' +
    '<span class="k"><span class="ag-sw ag-pris">Pris</span>déjà réservé</span><span class="sp"></span>' +
    '<span id="ag-count"></span><button id="ag-prev" aria-label="Semaine précédente">◀</button>' +
    '<span id="ag-page"></span><button id="ag-next" aria-label="Semaine suivante">▶</button></div>' +
    '<div id="ag-grid"></div><p id="ag-msg"></p>';
  document.body.append(btn, panel);

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  let data = null, mod = "", page = 0, prev = {}, timer = 0;

  async function charger() {
    try {
      const r = await fetch("/api/agenda?modalite=" + encodeURIComponent(mod));
      if (!r.ok) throw new Error(r.status);
      data = await r.json();
      mod = data.modalite;
      $("ag-msg").textContent = "Mis à jour à " + new Date().toLocaleTimeString("fr-FR") + " · rafraîchissement automatique";
      dessiner();
    } catch (e) {
      $("ag-msg").textContent = "Agenda indisponible : vérifiez que le serveur tourne.";
    }
  }

  function dessiner() {
    const sel = $("ag-mod");
    if (sel.options.length !== data.modalites.length) {
      sel.innerHTML = data.modalites.map((m) => `<option>${esc(m)}</option>`).join("");
    }
    sel.value = mod;
    $("ag-badge").textContent = data.total_libres;
    $("ag-count").textContent = data.total_libres + " libres · " + data.total_pris + " réservés";
    const pages = Math.max(1, Math.ceil(data.jours.length / 7));
    page = Math.min(page, pages - 1);
    $("ag-prev").disabled = page === 0;
    $("ag-next").disabled = page >= pages - 1;
    $("ag-page").textContent = "Semaine " + (page + 1) + "/" + pages;
    if (!data.jours.length) { $("ag-grid").textContent = "Aucun créneau."; return; }

    const jours = data.jours.slice(page * 7, page * 7 + 7);
    let h = "<table><thead><tr><th></th>";
    jours.forEach((j) => {
      const [w, ...r] = j.label.split(" ");
      h += `<th><span>${esc(w)}</span><small>${esc(r.join(" "))}</small><em>${j.libres} libres</em></th>`;
    });
    h += "</tr></thead><tbody>";
    data.heures.forEach((hr) => {
      h += `<tr><th scope="row">${esc(hr)}</th>`;
      jours.forEach((j) => {
        const k = j.date + "|" + hr, s = data.cases[k];
        if (!s) { h += '<td class="v">–</td>'; return; }
        const nouveau = prev[k] === "libre" && s === "pris" ? " flash" : "";
        h += `<td class="ag-${s}${nouveau}">${s === "libre" ? "Libre" : "Pris"}</td>`;
      });
      h += "</tr>";
    });
    $("ag-grid").innerHTML = h + "</tbody></table>";
    prev = Object.assign({}, data.cases);       // pour faire clignoter un créneau qui vient d'être réservé
  }

  function boucle() {
    clearTimeout(timer);
    charger();
    timer = setTimeout(boucle, panel.classList.contains("on") ? 3000 : 15000);
  }

  function ouvrir(oui) {
    panel.classList.toggle("on", oui);
    btn.style.display = oui ? "none" : "flex";
    if (oui) { $("ag-close").focus(); boucle(); }
  }
  btn.onclick = () => ouvrir(true);
  $("ag-close").onclick = () => ouvrir(false);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") ouvrir(false); });
  $("ag-mod").onchange = (e) => { mod = e.target.value; page = 0; prev = {}; charger(); };
  $("ag-prev").onclick = () => { page--; dessiner(); };
  $("ag-next").onclick = () => { page++; dessiner(); };
  boucle();
})();