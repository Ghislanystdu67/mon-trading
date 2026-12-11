from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange
import yfinance as yf

PARIS_TZ = ZoneInfo("Europe/Paris")

st.set_page_config(
    page_title="Trading Live — Brent, Or, BTC & Paliers",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background-color: #0b0f17;
        color: #f1f5f9;
      }
      section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid #1f2937;
      }
      .block-container {
        padding-top: 0.8rem;
        padding-bottom: 2rem;
      }
      .box-signal {
        background: #131b2e;
        border: 1px solid #24324d;
        border-radius: 14px;
        padding: 12px 14px;
        margin: 6px 0 12px 0;
      }
      .box-liq {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 10px 14px;
        margin: 8px 0 12px 0;
        font-size: 0.9rem;
      }
      .box-closed {
        background: rgba(239, 68, 68, 0.14);
        border: 1px solid #ef4444;
        border-radius: 12px;
        padding: 10px 14px;
        margin: 6px 0 10px 0;
        color: #fca5a5;
        font-weight: 600;
      }
      .box-open {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid #10b981;
        border-radius: 12px;
        padding: 8px 14px;
        margin: 6px 0 10px 0;
        color: #6ee7b7;
        font-size: 0.9rem;
      }
      .box-inv-ok {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid #10b981;
        border-radius: 12px;
        padding: 10px 14px;
        margin: 8px 0 12px 0;
        color: #6ee7b7;
        font-size: 0.9rem;
      }
      .box-inv-hit {
        background: rgba(239, 68, 68, 0.18);
        border: 1px solid #ef4444;
        border-radius: 12px;
        padding: 10px 14px;
        margin: 8px 0 12px 0;
        color: #fca5a5;
        font-weight: 700;
        font-size: 0.92rem;
      }
      .tag-up {
        display: inline-block;
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid #10b981;
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
      }
      .tag-down {
        display: inline-block;
        background: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
      }
      .chips {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 8px;
      }
      .chip {
        background: #0b1220;
        border: 1px solid #263554;
        border-radius: 8px;
        padding: 6px 10px;
        font-size: 0.88rem;
      }
      .badge-vert {
        color: #34d399;
        font-weight: 700;
      }
      .badge-rouge {
        color: #f87171;
        font-weight: 700;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

if "etat_sens" not in st.session_state:
  st.session_state.etat_sens = {}


def maintenant_paris() -> datetime:
  return datetime.now(PARIS_TZ)


def heure_paris_maintenant() -> str:
  return maintenant_paris().strftime("%H:%M:%S")


def statut_marche_actif(symbole: str, dt_paris: datetime) -> dict:
  sym = symbole.upper().strip()
  jour = dt_paris.weekday()
  heure_t = dt_paris.time()

  if sym.endswith("-USD") or sym.endswith("-EUR") or sym in {"BTC", "ETH", "SOL"}:
    return {
        "ouvert": True,
        "label": "OUVERT (24h/24 — 7j/7)",
        "detail": "Marché crypto actif même le week-end.",
    }

  if sym in {"GC=F", "SI=F", "GOLD", "XAUUSD", "BZ=F", "CL=F", "BRENT", "OIL"}:
    if jour in (5, 6):
      return {
          "ouvert": False,
          "label": "FERMÉ (Week-end — Ne pas miser)",
          "detail": "Marché matières premières / pétrole / or fermé le week-end.",
      }
    if time(23, 0) <= heure_t or heure_t < time(0, 0):
      return {
          "ouvert": False,
          "label": "PAUSE / FERMETURE QUOTIDIENNE (23:00 - 00:00)",
          "detail": "Plage de coupure journalière (Europe/Paris).",
      }
    return {
        "ouvert": True,
        "label": "OUVERT (Semaine)",
        "detail": "Séance active (coupure quotidienne 23:00 - 00:00, fermé week-end).",
    }

  if jour in (5, 6):
    return {
        "ouvert": False,
        "label": "FERMÉ (Week-end — Ne pas miser)",
        "detail": "Bourse fermée le week-end. Ouverture lun–ven 15:30 - 22:00 (Europe/Paris).",
    }
  if not (time(15, 30) <= heure_t <= time(22, 0)):
    return {
        "ouvert": False,
        "label": "FERMÉ (Hors séance 15:30 - 22:00)",
        "detail": "Séance US fermée actuellement (horaires indicatifs 15:30 - 22:00, Europe/Paris).",
    }
  return {
      "ouvert": True,
      "label": "OUVERT (15:30 - 22:00)",
      "detail": "Séance boursière en cours (Europe/Paris).",
  }


def rafraichissement_continu_js(secondes: int) -> None:
  if secondes <= 0:
    return
  ms = secondes * 1000
  components.html(
      f"""
      <script>
        setTimeout(function() {{
          const parentDoc = window.parent.document;
          const buttons = Array.from(parentDoc.querySelectorAll('button'));
          const refreshBtn = buttons.find(b => b.innerText && b.innerText.includes('Actualiser'));
          if (refreshBtn) {{
            refreshBtn.click();
          }} else {{
            window.parent.location.reload();
          }}
        }}, {ms});
      </script>
      """,
      height=0,
      width=0,
  )


def formater_prix(val: float) -> str:
  if abs(val) >= 100:
    return f"{val:,.2f}"
  if abs(val) >= 1:
    return f"{val:,.4f}"
  return f"{val:.6f}"


@st.cache_data(ttl=2)
def charger_donnees(symbole: str, periode: str, intervalle: str) -> pd.DataFrame:
  df_tmp = yf.download(
      symbole, period=periode, interval=intervalle, progress=False, threads=False
  )
  if df_tmp is None or df_tmp.empty:
    return pd.DataFrame()
  if isinstance(df_tmp.columns, pd.MultiIndex):
    df_tmp.columns = df_tmp.columns.get_level_values(0)
  df_tmp = df_tmp.dropna().copy()
  idx = pd.to_datetime(df_tmp.index)
  if idx.tz is None:
    idx = idx.tz_localize("UTC").tz_convert("Europe/Paris")
  else:
    idx = idx.tz_convert("Europe/Paris")
  df_tmp.index = idx.tz_localize(None)
  return df_tmp


def stabiliser_direction_3_bougies(
    cle_actif: str,
    sens_brut: bool,
    rebond_net: bool,
    ema_rapide: float,
    ema_lente: float,
    rsi_val: float,
    bougie_courante_ts: str,
    filtre_rsi_tendance: bool,
    verrou_3_bougies: bool,
) -> tuple[bool, int]:
  if filtre_rsi_tendance and not rebond_net:
    if sens_brut and not (ema_rapide >= ema_lente and rsi_val >= 45.0):
      sens_brut = False
    elif not sens_brut and not (ema_rapide <= ema_lente and rsi_val <= 55.0):
      sens_brut = True

  if not verrou_3_bougies:
    return sens_brut, 0

  memoire = st.session_state.etat_sens
  if cle_actif not in memoire:
    memoire[cle_actif] = {
        "sens": sens_brut,
        "derniere_bougie": bougie_courante_ts,
        "bougies_ecoulees": 0,
    }
    return sens_brut, 0

  entry = memoire[cle_actif]
  if entry["derniere_bougie"] != bougie_courante_ts:
    entry["derniere_bougie"] = bougie_courante_ts
    entry["bougies_ecoulees"] = entry.get("bougies_ecoulees", 0) + 1

  sens_actuel = bool(entry["sens"])
  bougies_ok = int(entry.get("bougies_ecoulees", 0))

  if sens_brut == sens_actuel:
    return sens_actuel, bougies_ok

  if rebond_net or bougies_ok >= 3:
    entry["sens"] = sens_brut
    entry["bougies_ecoulees"] = 0
    return sens_brut, 0

  return sens_actuel, bougies_ok


def formater_statut_bsl(niveau: float, prix_act: float, haut_recent: float) -> str:
  franchie = prix_act >= niveau or haut_recent >= niveau
  if franchie:
    return f'<span class="badge-vert">{formater_prix(niveau)} (FRANCHI ✓)</span>'
  return f'<span class="badge-rouge">{formater_prix(niveau)} (PAS ENCORE ATTEINT)</span>'


def formater_statut_ssl(niveau: float, prix_act: float, bas_recent: float) -> str:
  franchie = prix_act <= niveau or bas_recent <= niveau
  if franchie:
    return f'<span class="badge-rouge">{formater_prix(niveau)} (CASSÉ / FRANCHI)</span>'
  return f'<span class="badge-vert">{formater_prix(niveau)} (PAS ENCORE ATTEINT)</span>'


def calculer_liquidite_et_structure(
    df: pd.DataFrame, prix_act: float, atr_v: float
) -> dict:
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  opens = df["Open"].to_numpy(dtype=float)
  n = len(df)

  fenetre = min(n, 140)
  start_i = n - fenetre
  pics_idx = []
  creux_idx = []

  for i in range(max(start_i + 1, 1), n - 1):
    if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]:
      pics_idx.append(i)
    if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]:
      creux_idx.append(i)

  marge_prix = max(atr_v * 0.25, prix_act * 0.001)
  bsl_candidats = sorted(
      [float(highs[i]) for i in pics_idx if float(highs[i]) > prix_act + marge_prix]
  )
  ssl_candidats = sorted(
      [float(lows[i]) for i in creux_idx if float(lows[i]) < prix_act - marge_prix],
      reverse=True,
  )

  def filtrer_niveaux(niveaux: list[float], ecart_min: float) -> list[float]:
    res = []
    for lv in niveaux:
      if all(abs(lv - x) >= ecart_min for x in res):
        res.append(lv)
      if len(res) == 3:
        break
    return res

  ecart_min = max(atr_v * 0.35, prix_act * 0.0012)
  bsl_3 = filtrer_niveaux(bsl_candidats, ecart_min)
  ssl_3 = filtrer_niveaux(ssl_candidats, ecart_min)

  pas_base = max(atr_v * 0.65, prix_act * 0.002)
  while len(bsl_3) < 3:
    last_b = bsl_3[-1] if bsl_3 else prix_act
    bsl_3.append(last_b + pas_base * (0.75 + 0.45 * len(bsl_3)))
  while len(ssl_3) < 3:
    last_s = ssl_3[-1] if ssl_3 else prix_act
    ssl_3.append(max(0.0001, last_s - pas_base * (0.75 + 0.45 * len(ssl_3))))

  derniers_closes = closes[-5:]
  derniers_opens = opens[-5:]
  bougies_vertes_recentes = int(np.sum(derniers_closes >= derniers_opens))
  pente_courte = float(closes[-1] - closes[-4]) if n >= 4 else 0.0
  dernier_haut_court = float(np.max(highs[-5:-1])) if n >= 5 else float(highs[-1])

  rebond_haussier = (
      bougies_vertes_recentes >= 3
      and pente_courte > 0
      and float(closes[-1]) >= dernier_haut_court
  )
  chute_baissiere = (
      bougies_vertes_recentes <= 1
      and pente_courte < 0
      and float(closes[-1]) <= float(np.min(lows[-5:-1]))
  )

  ema_court = float(
      EMAIndicator(close=df["Close"], window=9).ema_indicator().iloc[-1]
  )
  ema_21 = float(
      EMAIndicator(close=df["Close"], window=21).ema_indicator().iloc[-1]
  )
  rsi_act = float(RSIIndicator(close=df["Close"], window=14).rsi().iloc[-1])

  if rebond_haussier or (ema_court > ema_21 and pente_courte > 0 and rsi_act >= 42.0):
    sens_brut = True
    structure_txt = "Rebond haussier sur les petites bougies (reprise en cours)"
  elif chute_baissiere or (ema_21 < ema_21 and pente_courte < 0 and rsi_act <= 52.0):
    sens_brut = False
    structure_txt = "Pression baissière sur les petites bougies"
  else:
    sens_brut = bool(ema_court >= ema_21)
    structure_txt = (
        "Reprise courte (EMA 9 > EMA 21)"
        if sens_brut
        else "Repli court (EMA 9 < EMA 21)"
    )

  return {
      "bsl": bsl_3,
      "ssl": ssl_3,
      "sens_brut": sens_brut,
      "rebond_net": bool(rebond_haussier or chute_baissiere),
      "ema_21": ema_court,
      "ema_50": ema_21,
      "rsi_act": rsi_act,
      "structure_txt": structure_txt,
      "haut_recent": float(np.max(highs[-3:])),
      "bas_recent": float(np.min(lows[-3:])),
  }


st.sidebar.header("1. Actifs (Brent, Or, BTC, ETF)")
liste_brute = st.sidebar.text_area(
    "Liste (séparés par virgule)",
    value="GC=F, BZ=F, BTC-USD, SOL-USD, SPY, QQQ, GLD",
    height=72,
)
tickers = [t.strip().upper() for t in liste_brute.split(",") if t.strip()]
if not tickers:
  tickers = ["GC=F", "BZ=F", "BTC-USD"]

actif_cible = st.sidebar.selectbox("Actif affiché", options=tickers, index=0)
decalage_prix = st.sidebar.number_input(
    "Ajustement prix courtier (+/-)",
    value=7.98,
    step=0.01,
    format="%.2f",
)
bloquer_si_ferme = st.sidebar.checkbox(
    "Alerter quand le marché est fermé", value=True
)
filtre_rsi_tendance = st.sidebar.checkbox(
    "Exiger RSI (14) + Tendance alignés", value=True
)
verrou_3_bougies = st.sidebar.checkbox(
    "Verrouiller le sens sur 3 bougies clôturées", value=True
)

horizon_choix = st.sidebar.selectbox(
    "Bougies",
    options=["15m (rapide)", "1h (moyen)", "1d (swing)"],
    index=1,
)
config_horizon = {
    "15m (rapide)": {"periode": "10d", "intervalle": "15m", "mult_stop": 0.85},
    "1h (moyen)": {"periode": "2mo", "intervalle": "1h", "mult_stop": 0.95},
    "1d (swing)": {"periode": "1y", "intervalle": "1d", "mult_stop": 1.10},
}
cfg = config_horizon[horizon_choix]

st.sidebar.header("2. Capital & Risque")
reservoir = st.sidebar.number_input(
    "Fonds disponibles (€)", min_value=1.0, value=48.36, step=1.0
)
risque_pct = st.sidebar.slider(
    "Risque / trade (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5
)

st.sidebar.header("3. Direct non-stop")
vitesse_sec = st.sidebar.selectbox(
    "Rythme d'actualisation",
    options=[1, 2, 5, 0],
    format_func=lambda x: "Pause" if x == 0 else f"Toutes les {x} sec (non-stop)",
    index=0,
)
if st.sidebar.button("Actualiser"):
  st.cache_data.clear()
  st.rerun()


def calculer_actif_auto(symbole: str, offset: float = 0.0) -> dict | None:
  df_tmp = charger_donnees(symbole, cfg["periode"], cfg["intervalle"])
  if df_tmp.empty or len(df_tmp) < 30:
    return None

  df_out = df_tmp.copy()
  if offset != 0.0:
    for col in ["Open", "High", "Low", "Close"]:
      if col in df_out.columns:
        df_out[col] = df_out[col] + offset

  close_s = df_out["Close"]
  high_s = df_out["High"]
  low_s = df_out["Low"]

  df_out["EMA_21"] = EMAIndicator(close=close_s, window=21).ema_indicator()
  df_out["EMA_50"] = (
      EMAIndicator(close=close_s, window=min(50, len(df_out))).ema_indicator()
  )
  df_out["RSI_14"] = RSIIndicator(close=close_s, window=14).rsi()
  atr_s = AverageTrueRange(
      high=high_s, low=low_s, close=close_s, window=14
  ).average_true_range()

  prix_v = float(close_s.iloc[-1])
  atr_v = (
      float(atr_s.iloc[-1])
      if pd.notna(atr_s.iloc[-1]) and atr_s.iloc[-1] > 0
      else prix_v * 0.008
  )

  liq = calculer_liquidite_et_structure(df_out, prix_v, atr_v)
  cle_sens = f"{symbole}|{cfg['intervalle']}"
  bougie_ts = str(df_out.index[-1])
  hausse_b, bougies_lock = stabiliser_direction_3_bougies(
      cle_sens,
      liq["sens_brut"],
      liq["rebond_net"],
      liq["ema_21"],
      liq["ema_50"],
      liq["rsi_act"],
      bougie_ts,
      filtre_rsi_tendance,
      verrou_3_bougies,
  )

  bsl = sorted(liq["bsl"])
  ssl = sorted(liq["ssl"], reverse=True)
  dist_s = max(atr_v * cfg["mult_stop"], prix_v * 0.0018)
  pas_secours = max(atr_v * 0.65, prix_v * 0.002)

  entree_v = prix_v
  if hausse_b:
    tp1_v = max(entree_v + pas_secours, bsl[0])
    tp2_v = max(tp1_v + pas_secours * 0.7, bsl[1])
    tp3_v = max(tp2_v + pas_secours * 0.7, bsl[2])
    lim_v = tp1_v
    stop_v = max(0.0001, entree_v - dist_s)
    direction_txt = "SCÉNARIO BUY (HAUSSE) → ACHETER"
    invalidation_touchee = prix_v <= stop_v
    invalidation_txt = (
        f"INVALIDATION TOUCHÉE ({formater_prix(stop_v)}) — ARRÊTER DE MISER / COUPER"
        if invalidation_touchee
        else f"Invalidation à {formater_prix(stop_v)} (NON TOUCHÉE — continuer vers TP1/TP2/TP3 si pas de blocage)"
    )
  else:
    tp1_v = max(0.0001, min(entree_v - pas_secours, ssl[0]))
    tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.7, ssl[1]))
    tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.7, ssl[2]))
    lim_v = tp1_v
    stop_v = entree_v + dist_s
    direction_txt = "SCÉNARIO SELL (BAISSE) → VENDRE"
    invalidation_touchee = prix_v >= stop_v
    invalidation_txt = (
        f"INVALIDATION TOUCHÉE ({formater_prix(stop_v)}) — ARRÊTER DE MISER / COUPER"
        if invalidation_touchee
        else f"Invalidation à {formater_prix(stop_v)} (NON TOUCHÉE — continuer vers TP1/TP2/TP3 si pas de blocage)"
    )

  risque_v = reservoir * (risque_pct / 100.0)
  risque_u = abs(entree_v - stop_v)
  qte_v = risque_v / risque_u if risque_u > 0 else 0.0
  gain_v = risque_v * (abs(lim_v - entree_v) / max(risque_u, 1e-9))

  return {
      "df": df_out,
      "prix": prix_v,
      "entree": entree_v,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "limite": lim_v,
      "stop": stop_v,
      "qte": qte_v,
      "risque_eur": risque_v,
      "gain_eur": gain_v,
      "est_hausse": hausse_b,
      "direction": direction_txt,
      "invalidation": invalidation_txt,
      "invalidation_touchee": invalidation_touchee,
      "bougies_lock": bougies_lock,
      "liq": liq,
  }


cible_courante = calculer_actif_auto(actif_cible, decalage_prix)
if cible_courante is None:
  st.error(f"Impossible de charger les bougies pour {actif_cible}.")
  st.stop()

dt_actuel = maintenant_paris()
marche_info = statut_marche_actif(actif_cible, dt_actuel)
est_ouvert = bool(marche_info["ouvert"])

df_cible = cible_courante["df"]
liq_info = cible_courante["liq"]
est_hausse = bool(cible_courante["est_hausse"])
direction_aff = cible_courante["direction"]
prix_act = cible_courante["prix"]
entree_auto = cible_courante["entree"]
tp1_auto = cible_courante["tp1"]
tp2_auto = cible_courante["tp2"]
tp3_auto = cible_courante["tp3"]
lim_auto = cible_courante["limite"]
stop_auto = cible_courante["stop"]
rsi_valeur = float(liq_info["rsi_act"]) if pd.notna(liq_info["rsi_act"]) else 50.0
heure_exacte = heure_paris_maintenant()

if rsi_valeur >= 70:
  zone_rsi_texte = f"Surachat ({rsi_valeur:.1f})"
elif rsi_valeur <= 30:
  zone_rsi_texte = f"Survente ({rsi_valeur:.1f})"
else:
  zone_rsi_texte = f"Neutre ({rsi_valeur:.1f})"

st.markdown(f"### 📊 {actif_cible} — {formater_prix(prix_act)} | 🕒 {heure_exacte}")

if not est_ouvert and bloquer_si_ferme:
  st.markdown(
      f"""
      <div class="box-closed">
        ⛔ {marche_info['label']}<br/>
        <span style="font-weight:400;">{marche_info['detail']}</span>
      </div>
      """,
      unsafe_allow_html=True,
  )
else:
  st.markdown(
      f"""
      <div class="box-open">
        🟢 <b>{marche_info['label']}</b> — {marche_info['detail']}
      </div>
      """,
      unsafe_allow_html=True,
  )

if cible_courante["invalidation_touchee"]:
  st.markdown(
      f"""
      <div class="box-inv-hit">
        🛑 {cible_courante['invalidation']}
      </div>
      """,
      unsafe_allow_html=True,
  )
else:
  st.markdown(
      f"""
      <div class="box-inv-ok">
        🟢 {cible_courante['invalidation']}
      </div>
      """,
      unsafe_allow_html=True,
  )

tag_html = (
    f'<span class="tag-up">▲ {direction_aff}</span>'
    if est_hausse
    else f'<span class="tag-down">▼ {direction_aff}</span>'
)

st.markdown(
    f"""
    <div class="box-signal">
      {tag_html}
      <b>{liq_info['structure_txt']}</b> — <span style="color:#94a3b8;">Bougies verrou : {cible_courante['bougies_lock']}/3</span>
      <div class="chips">
        <div class="chip">🎯 <b>Entrée auto :</b> {formater_prix(entree_auto)}</div>
        <div class="chip">✅ <b>Limite auto (= TP1) :</b> {formater_prix(lim_auto)}</div>
        <div class="chip">🛑 <b>Stop auto (protecteur) :</b> {formater_prix(stop_auto)}</div>
        <div class="chip">🎯 <b>TP1 (1re clôture) :</b> {formater_prix(tp1_auto)}</div>
        <div class="chip">🔁 <b>TP2 (relance si TP1 ok) :</b> {formater_prix(tp2_auto)}</div>
        <div class="chip">⚡ <b>TP3 (extension incertaine) :</b> {formater_prix(tp3_auto)}</div>
        <div class="chip">📈 <b>RSI (14) :</b> {zone_rsi_texte}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

bsl_html = " | ".join(
    formater_statut_bsl(x, prix_act, liq_info["haut_recent"]) for x in liq_info["bsl"]
)
ssl_html = " | ".join(
    formater_statut_ssl(x, prix_act, liq_info["bas_recent"]) for x in liq_info["ssl"]
)
st.markdown(
    f"""
    <div class="box-liq">
      💧 <b>Liquidity Map (Vert / Rouge selon franchissement)</b><br/>
      🔴 <b>BSL (au-dessus) :</b> {bsl_html}<br/>
      🟢 <b>SSL (en dessous) :</b> {ssl_html}
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Prix direct",
    formater_prix(prix_act),
    delta=f"Entrée : {formater_prix(entree_auto)}",
    delta_color="off",
)
m2.metric(
    "Limite auto (TP1)",
    formater_prix(lim_auto),
    delta=f"+{cible_courante['gain_eur']:.2f} € visés",
)
m3.metric(
    "Stop auto",
    formater_prix(stop_auto),
    delta=f"-{cible_courante['risque_eur']:.2f} € max",
    delta_color="inverse",
)
m4.metric(
    "Taille auto",
    f"{cible_courante['qte']:.4f}",
    delta=f"Fonds : {reservoir:.2f} €",
    delta_color="off",
)

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.74, 0.26],
    subplot_titles=(
        f"Bougies {actif_cible} ({cfg['intervalle']}) | Prix : {formater_prix(prix_act)}",
        f"RSI (14) — {zone_rsi_texte}",
    ),
)

fig.add_trace(
    go.Candlestick(
        x=df_cible.index,
        open=df_cible["Open"],
        high=df_cible["High"],
        low=df_cible["Low"],
        close=df_cible["Close"],
        name="Bougies",
        increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"),
        decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444"),
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(
        x=df_cible.index,
        y=df_cible["EMA_21"],
        name="EMA 21",
        line=dict(width=1.5, color="#38bdf8"),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=df_cible.index,
        y=df_cible["EMA_50"],
        name="EMA 50",
        line=dict(width=1.5, color="#f59e0b"),
    ),
    row=1,
    col=1,
)

couleur_sens = "#34d399" if est_hausse else "#f87171"
offset_fin = (
    (df_cible.index[-1] - df_cible.index[-2]) * 6
    if len(df_cible) >= 2
    else pd.Timedelta(hours=6)
)
fig.add_annotation(
    x=df_cible.index[-1] + offset_fin,
    y=float(tp1_auto),
    ax=df_cible.index[-1],
    ay=prix_act,
    xref="x",
    yref="y",
    axref="x",
    ayref="y",
    showarrow=True,
    arrowhead=3,
    arrowsize=1.5,
    arrowwidth=2.6,
    arrowcolor=couleur_sens,
    text="MONTE ▲" if est_hausse else "DESCEND ▼",
    font=dict(color=couleur_sens, size=12),
    yshift=14 if est_hausse else -16,
    row=1,
    col=1,
)

fig.add_hline(
    y=entree_auto,
    line_dash="solid",
    line_color="#60a5fa",
    annotation_text=f"Entrée {formater_prix(entree_auto)}",
    annotation_position="top left",
    row=1,
    col=1,
)
fig.add_hline(
    y=lim_auto,
    line_dash="dash",
    line_color="#34d399",
    annotation_text=f"Limite (=TP1) {formater_prix(lim_auto)}",
    annotation_position="top left",
    row=1,
    col=1,
)
fig.add_hline(
    y=stop_auto,
    line_dash="dash",
    line_color="#f87171",
    annotation_text=f"Stop {formater_prix(stop_auto)}",
    annotation_position="bottom left",
    row=1,
    col=1,
)
fig.add_hline(
    y=tp2_auto,
    line_dash="dot",
    line_color="#facc15",
    annotation_text=f"TP2 (relance) {formater_prix(tp2_auto)}",
    annotation_position="bottom right",
    row=1,
    col=1,
)
fig.add_hline(
    y=tp3_auto,
    line_dash="dot",
    line_color="#fb923c",
    annotation_text=f"TP3 (incertain) {formater_prix(tp3_auto)}",
    annotation_position="bottom right",
    row=1,
    col=1,
)

fig.add_hrect(
    y0=70,
    y1=100,
    fillcolor="rgba(248, 113, 113, 0.12)",
    line_width=0,
    row=2,
    col=1,
)
fig.add_hrect(
    y0=0,
    y1=30,
    fillcolor="rgba(52, 211, 153, 0.12)",
    line_width=0,
    row=2,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=df_cible.index,
        y=df_cible["RSI_14"],
        name="RSI (14)",
        line=dict(color="#c084fc", width=1.8),
    ),
    row=2,
    col=1,
)
fig.add_hline(
    y=70,
    line_dash="dot",
    line_color="#f87171",
    annotation_text="Surachat (70)",
    annotation_position="top left",
    row=2,
    col=1,
)
fig.add_hline(
    y=50,
    line_dash="dash",
    line_color="#94a3b8",
    annotation_text="Neutre (50)",
    annotation_position="top left",
    row=2,
    col=1,
)
fig.add_hline(
    y=30,
    line_dash="dot",
    line_color="#34d399",
    annotation_text="Survente (30)",
    annotation_position="bottom left",
    row=2,
    col=1,
)

fig.update_xaxes(
    tickformat="%d/%m %H:%M",
    showgrid=True,
    gridcolor="rgba(148,163,184,0.14)",
    title_text="Date & Heure (Europe/Paris)",
    row=2,
    col=1,
)
fig.update_xaxes(
    tickformat="%d/%m %H:%M",
    showgrid=True,
    gridcolor="rgba(148,163,184,0.14)",
    row=1,
    col=1,
)
fig.update_yaxes(
    showgrid=True,
    gridcolor="rgba(148,163,184,0.14)",
    side="right",
    title_text="Prix",
    row=1,
    col=1,
)
fig.update_yaxes(
    showgrid=True,
    gridcolor="rgba(148,163,184,0.14)",
    side="right",
    range=[0, 100],
    title_text="RSI",
    row=2,
    col=1,
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#0b0f17",
    plot_bgcolor="#111827",
    height=600,
    xaxis_rangeslider_visible=False,
    hovermode="x unified",
    legend=dict(
        orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0
    ),
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Autres actifs (Or, Brent, BTC, ETF)", expanded=False):
  lignes_autres = []
  for sym in tickers:
    d = (
        cible_courante
        if sym == actif_cible
        else calculer_actif_auto(sym, decalage_prix)
    )
    st_m = statut_marche_actif(sym, dt_actuel)
    if d is not None:
      lignes_autres.append({
          "Actif": sym,
          "Marché": "OUVERT" if st_m["ouvert"] else "FERMÉ",
          "Prix": formater_prix(d["prix"]),
          "Scénario": d["direction"],
          "Invalidation": "TOUCHÉE" if d["invalidation_touchee"] else "OK",
          "Entrée": formater_prix(d["entree"]),
          "Limite (=TP1)": formater_prix(d["limite"]),
          "Stop": formater_prix(d["stop"]),
          "TP2": formater_prix(d["tp2"]),
          "TP3": formater_prix(d["tp3"]),
      })
  if lignes_autres:
    st.dataframe(
        pd.DataFrame(lignes_autres), use_container_width=True, hide_index=True
    )

rafraichissement_continu_js(vitesse_sec)
