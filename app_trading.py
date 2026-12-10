import base64
import io
import math
import re
import struct
import time
import wave

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange
import yfinance as yf

st.set_page_config(
    page_title="Trading Studio — Bougies & Retournements",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at top, #121826 0%, #090d16 65%);
      }
      .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.2rem;
      }
      .hero-card {
        background: linear-gradient(135deg, rgba(24,33,52,0.95), rgba(15,21,34,0.95));
        border: 1px solid rgba(148,163,184,0.22);
        border-radius: 16px;
        padding: 16px 18px;
        margin: 10px 0 14px 0;
        box-shadow: 0 10px 25px rgba(0,0,0,0.28);
      }
      .pill-hausse {
        display: inline-block;
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.5);
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
      }
      .pill-baisse {
        display: inline-block;
        background: rgba(239, 68, 68, 0.18);
        color: #f87171;
        border: 1px solid rgba(248, 113, 113, 0.5);
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
      }
      .niveaux-grid {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 10px;
      }
      .niveau-box {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 10px;
        padding: 8px 12px;
        font-size: 0.92rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📊 Trading Studio — Bougies, Sens du Marché & Alertes Telegram")

if "trades_enregistres" not in st.session_state:
  st.session_state.trades_enregistres = {}
if "alertes_envoyees" not in st.session_state:
  st.session_state.alertes_envoyees = set()


def generer_bip_wav_base64(frequence: int = 880, duree_sec: float = 0.25) -> str:
  sample_rate = 22050
  n_samples = int(sample_rate * duree_sec)
  buf = io.BytesIO()
  with wave.open(buf, "wb") as wav_file:
    wav_file.setnchannels(1)
    wav_file.setsampwidth(2)
    wav_file.setframerate(sample_rate)
    for i in range(n_samples):
      val = int(16000 * math.sin(2.0 * math.pi * frequence * (i / sample_rate)))
      wav_file.writeframes(struct.pack("<h", val))
  return base64.b64encode(buf.getvalue()).decode("ascii")


def jouer_bip_alerte() -> None:
  wav_b64 = generer_bip_wav_base64()
  st.markdown(
      f'<audio autoplay="true"><source src="data:audio/wav;base64,{wav_b64}" type="audio/wav"></audio>',
      unsafe_allow_html=True,
  )


def parser_signal_texte(texte: str) -> dict:
  t = texte.upper().replace(",", ".")
  sens = None
  if any(mot in t for mot in ("SELL", "VENTE", "SHORT")):
    sens = "Vente à découvert (Short)"
  elif any(mot in t for mot in ("BUY", "ACHAT", "LONG")):
    sens = "Achat (Long)"

  entree_val = None
  m_zone = re.search(r"ENTR[ÉE]E?\s*[:\-]?\s*(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)", t)
  if m_zone:
    b1, b2 = float(m_zone.group(1)), float(m_zone.group(2))
    entree_val = round((b1 + b2) / 2.0, 4)
  else:
    m_entree_simple = re.search(r"ENTR[ÉE]E?\s*[:\-]?\s*(\d+(?:\.\d+)?)", t)
    if m_entree_simple:
      entree_val = float(m_entree_simple.group(1))

  stop_val = None
  m_sl = re.search(r"STOP\s*LOSS?\s*[:\-]?\s*(\d+(?:\.\d+)?)", t)
  if m_sl:
    stop_val = float(m_sl.group(1))

  tps = []
  for idx in (1, 2, 3):
    m_tp = re.search(rf"TP\s*{idx}\s*[:\-]?\s*(\d+(?:\.\d+)?)", t)
    if m_tp:
      tps.append(float(m_tp.group(1)))

  return {"sens": sens, "entree": entree_val, "stop": stop_val, "tps": tps}


def envoyer_message_telegram(token: str, chat_id: str, texte: str) -> tuple[bool, str]:
  if not token.strip() or not chat_id.strip():
    return False, "Renseigne ton Bot Token et ton Chat ID Telegram."
  url = f"https://api.telegram.org/bot{token.strip()}/sendMessage"
  try:
    resp = requests.post(url, json={"chat_id": chat_id.strip(), "text": texte}, timeout=8)
    if resp.ok:
      return True, "Envoyé"
    return False, f"Erreur Telegram ({resp.status_code}) : {resp.text}"
  except requests.RequestException as exc:
    return False, f"Erreur réseau : {exc}"


def formater_prix(val: float) -> str:
  if abs(val) >= 100:
    return f"{val:,.2f}"
  if abs(val) >= 1:
    return f"{val:,.4f}"
  return f"{val:.6f}"


@st.cache_data(ttl=30)
def charger_donnees(symbole: str, periode: str, intervalle: str) -> pd.DataFrame:
  df_tmp = yf.download(symbole, period=periode, interval=intervalle, progress=False)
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


def detecter_patterns_retournement(df: pd.DataFrame, atr_v: float, rr: float) -> dict:
  """Détecte les 10 figures de retournement et retourne les points à tracer sur les bougies."""
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  n = len(df)
  prix_act = float(closes[-1])
  marge_stop = max(atr_v * 1.2, prix_act * 0.004)
  projection_y = max(atr_v * 1.6, prix_act * 0.008)

  fenetre = min(n, 65)
  start_i = n - fenetre
  pics_idx = []
  creux_idx = []
  for i in range(max(start_i + 1, 2), n - 1):
    if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]:
      pics_idx.append(i)
    if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]:
      creux_idx.append(i)

  patterns_trouves = []

  def tol(a: float, b: float, pct: float = 0.012) -> bool:
    denom = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / denom <= pct

  # 1. Double Top
  if len(pics_idx) >= 2:
    i1, i2 = pics_idx[-2], pics_idx[-1]
    if tol(highs[i1], highs[i2], 0.012) and i2 - i1 >= 4:
      neckline = float(np.min(lows[i1 : i2 + 1]))
      patterns_trouves.append({
          "nom": "Double Top",
          "direction": "BAISSE (MONTE PUIS DESCEND) → VENDRE",
          "action": "VENDRE (SHORT)",
          "est_hausse": False,
          "idx": i2,
          "points_idx": [i1, i2],
          "points_y": [float(highs[i1]), float(highs[i2])],
          "neckline": neckline,
          "prix_repere": float(highs[i2]),
          "cible_y": prix_act - projection_y,
          "entree": prix_act,
          "stop": float(max(highs[i1], highs[i2])) + marge_stop * 0.5,
          "limite": max(0.0001, prix_act - marge_stop * rr),
          "explication": f"Deux sommets (~{formater_prix(highs[i2])}) : le prix risque de redescendre sous {formater_prix(neckline)}.",
      })

  # 2. Double Bottom
  if len(creux_idx) >= 2:
    c1, c2 = creux_idx[-2], creux_idx[-1]
    if tol(lows[c1], lows[c2], 0.012) and c2 - c1 >= 4:
      neckline = float(np.max(highs[c1 : c2 + 1]))
      patterns_trouves.append({
          "nom": "Double Bottom",
          "direction": "HAUSSE (DESCEND PUIS MONTE) → ACHETER",
          "action": "ACHETER (LONG)",
          "est_hausse": True,
          "idx": c2,
          "points_idx": [c1, c2],
          "points_y": [float(lows[c1]), float(lows[c2])],
          "neckline": neckline,
          "prix_repere": float(lows[c2]),
          "cible_y": prix_act + projection_y,
          "entree": prix_act,
          "stop": max(0.0001, float(min(lows[c1], lows[c2])) - marge_stop * 0.5),
          "limite": prix_act + marge_stop * rr,
          "explication": f"Deux creux (~{formater_prix(lows[c2])}) : le prix risque de remonter vers {formater_prix(neckline)}.",
      })

  # 3. Triple Top
  if len(pics_idx) >= 3:
    i1, i2, i3 = pics_idx[-3], pics_idx[-2], pics_idx[-1]
    if tol(highs[i1], highs[i2], 0.015) and tol(highs[i2], highs[i3], 0.015):
      neckline = float(np.min(lows[i1 : i3 + 1]))
      patterns_trouves.append({
          "nom": "Triple Top",
          "direction": "BAISSE (DESCEND) → VENDRE",
          "action": "VENDRE (SHORT)",
          "est_hausse": False,
          "idx": i3,
          "points_idx": [i1, i2, i3],
          "points_y": [float(highs[i1]), float(highs[i2]), float(highs[i3])],
          "neckline": neckline,
          "prix_repere": float(highs[i3]),
          "cible_y": prix_act - projection_y,
          "entree": prix_act,
          "stop": float(max(highs[i1], highs[i2], highs[i3])) + marge_stop * 0.5,
          "limite": max(0.0001, prix_act - marge_stop * rr),
          "explication": f"Trois sommets autour de {formater_prix(highs[i3])} : résistance forte, baisse probable.",
      })

  # 4. Triple Bottom
  if len(creux_idx) >= 3:
    c1, c2, c3 = creux_idx[-3], creux_idx[-2], creux_idx[-1]
    if tol(lows[c1], lows[c2], 0.015) and tol(lows[c2], lows[c3], 0.015):
      neckline = float(np.max(highs[c1 : c3 + 1]))
      patterns_trouves.append({
          "nom": "Triple Bottom",
          "direction": "HAUSSE (MONTE) → ACHETER",
          "action": "ACHETER (LONG)",
          "est_hausse": True,
          "idx": c3,
          "points_idx": [c1, c2, c3],
          "points_y": [float(lows[c1]), float(lows[c2]), float(lows[c3])],
          "neckline": neckline,
          "prix_repere": float(lows[c3]),
          "cible_y": prix_act + projection_y,
          "entree": prix_act,
          "stop": max(0.0001, float(min(lows[c1], lows[c2], lows[c3])) - marge_stop * 0.5),
          "limite": prix_act + marge_stop * rr,
          "explication": f"Trois creux autour de {formater_prix(lows[c3])} : support solide, hausse probable.",
      })

  # 5. Head & Shoulders
  if len(pics_idx) >= 3:
    g, t, d = pics_idx[-3], pics_idx[-2], pics_idx[-1]
    if highs[t] > highs[g] * 1.005 and highs[t] > highs[d] * 1.005 and tol(highs[g], highs[d], 0.02):
      neckline = float(np.min(lows[g : d + 1]))
      patterns_trouves.append({
          "nom": "Head & Shoulders",
          "direction": "BAISSE (DESCEND) → VENDRE",
          "action": "VENDRE (SHORT)",
          "est_hausse": False,
          "idx": d,
          "points_idx": [g, t, d],
          "points_y": [float(highs[g]), float(highs[t]), float(highs[d])],
          "neckline": neckline,
          "prix_repere": float(highs[t]),
          "cible_y": prix_act - projection_y,
          "entree": prix_act,
          "stop": float(highs[t]) + marge_stop * 0.4,
          "limite": max(0.0001, prix_act - marge_stop * rr),
          "explication": f"Épaule-Tête-Épaule (sommet tête {formater_prix(highs[t])}) : retournement baissier.",
      })

  # 6. Inverse Head & Shoulders
  if len(creux_idx) >= 3:
    g, t, d = creux_idx[-3], creux_idx[-2], creux_idx[-1]
    if lows[t] < lows[g] * 0.995 and lows[t] < lows[d] * 0.995 and tol(lows[g], lows[d], 0.02):
      neckline = float(np.max(highs[g : d + 1]))
      patterns_trouves.append({
          "nom": "Inverse Head & Shoulders",
          "direction": "HAUSSE (MONTE) → ACHETER",
          "action": "ACHETER (LONG)",
          "est_hausse": True,
          "idx": d,
          "points_idx": [g, t, d],
          "points_y": [float(lows[g]), float(lows[t]), float(lows[d])],
          "neckline": neckline,
          "prix_repere": float(lows[t]),
          "cible_y": prix_act + projection_y,
          "entree": prix_act,
          "stop": max(0.0001, float(lows[t]) - marge_stop * 0.4),
          "limite": prix_act + marge_stop * rr,
          "explication": f"Épaule-Tête-Épaule inversée (creux {formater_prix(lows[t])}) : retournement haussier.",
      })

  # 7 & 8. Rising / Falling Wedge
  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    p1, p2 = pics_idx[-2], pics_idx[-1]
    c1, c2 = creux_idx[-2], creux_idx[-1]
    pente_haut = (highs[p2] - highs[p1]) / max(p2 - p1, 1)
    pente_bas = (lows[c2] - lows[c1]) / max(c2 - c1, 1)
    if pente_haut > 0 and pente_bas > 0 and pente_bas > pente_haut:
      patterns_trouves.append({
          "nom": "Rising Wedge",
          "direction": "BAISSE (DESCEND) → VENDRE",
          "action": "VENDRE (SHORT)",
          "est_hausse": False,
          "idx": n - 1,
          "points_idx": [p1, p2],
          "points_y": [float(highs[p1]), float(highs[p2])],
          "neckline": float(lows[c2]),
          "prix_repere": prix_act,
          "cible_y": prix_act - projection_y,
          "entree": prix_act,
          "stop": float(max(highs[p1], highs[p2])) + marge_stop * 0.4,
          "limite": max(0.0001, prix_act - marge_stop * rr),
          "explication": "Biseau ascendant : essoufflement de la hausse, risque de descente.",
      })
    elif pente_haut < 0 and pente_bas < 0 and abs(pente_bas) < abs(pente_haut):
      patterns_trouves.append({
          "nom": "Falling Wedge",
          "direction": "HAUSSE (MONTE) → ACHETER",
          "action": "ACHETER (LONG)",
          "est_hausse": True,
          "idx": n - 1,
          "points_idx": [c1, c2],
          "points_y": [float(lows[c1]), float(lows[c2])],
          "neckline": float(highs[p2]),
          "prix_repere": prix_act,
          "cible_y": prix_act + projection_y,
          "entree": prix_act,
          "stop": max(0.0001, float(min(lows[c1], lows[c2])) - marge_stop * 0.4),
          "limite": prix_act + marge_stop * rr,
          "explication": "Biseau descendant : fin de la baisse, rebond haussier probable.",
      })

  # 9. Rounding Bottom
  if n >= 20:
    zone_20 = lows[-20:]
    tiers = len(zone_20) // 3
    m_gauche = float(np.mean(zone_20[:tiers]))
    m_milieu = float(np.mean(zone_20[tiers : 2 * tiers]))
    m_droite = float(np.mean(zone_20[2 * tiers :]))
    if m_milieu < m_gauche * 0.992 and m_milieu < m_droite * 0.992 and m_droite > m_milieu * 1.005:
      idx_min_20 = int(n - 20 + np.argmin(zone_20))
      patterns_trouves.append({
          "nom": "Rounding Bottom",
          "direction": "HAUSSE (MONTE) → ACHETER",
          "action": "ACHETER (LONG)",
          "est_hausse": True,
          "idx": n - 1,
          "points_idx": [n - 20, idx_min_20, n - 1],
          "points_y": [float(lows[n - 20]), float(np.min(zone_20)), prix_act],
          "neckline": float(np.max(highs[-20:])),
          "prix_repere": prix_act,
          "cible_y": prix_act + projection_y,
          "entree": prix_act,
          "stop": max(0.0001, float(np.min(zone_20)) - marge_stop * 0.4),
          "limite": prix_act + marge_stop * rr,
          "explication": "Creux arrondi en 'U' : le marché repart vers le haut.",
      })

  # 10. Broadening Top
  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    p1, p2 = pics_idx[-2], pics_idx[-1]
    c1, c2 = creux_idx[-2], creux_idx[-1]
    if highs[p2] > highs[p1] * 1.005 and lows[c2] < lows[c1] * 0.995:
      patterns_trouves.append({
          "nom": "Broadening Top",
          "direction": "BAISSE (DESCEND) → VENDRE",
          "action": "VENDRE (SHORT)",
          "est_hausse": False,
          "idx": n - 1,
          "points_idx": [p1, p2],
          "points_y": [float(highs[p1]), float(highs[p2])],
          "neckline": float(lows[c2]),
          "prix_repere": prix_act,
          "cible_y": prix_act - projection_y,
          "entree": prix_act,
          "stop": float(highs[p2]) + marge_stop * 0.4,
          "limite": max(0.0001, prix_act - marge_stop * rr),
          "explication": "Sommet élargi : forte volatilité en haut, risque de descente.",
      })

  ema_court = float(EMAIndicator(close=df["Close"], window=9).ema_indicator().iloc[-1])
  ema_long = float(EMAIndicator(close=df["Close"], window=21).ema_indicator().iloc[-1])
  rsi_act = float(RSIIndicator(close=df["Close"], window=14).rsi().iloc[-1])

  if patterns_trouves:
    principal = patterns_trouves[-1]
  elif ema_court >= ema_long:
    principal = {
        "nom": "Tendance haussière (EMA 9 > EMA 21)",
        "direction": "MONTE (HAUSSE) → ACHETER",
        "action": "ACHETER (LONG)",
        "est_hausse": True,
        "idx": n - 1,
        "points_idx": [max(0, n - 8), n - 1],
        "points_y": [float(closes[max(0, n - 8)]), prix_act],
        "neckline": ema_long,
        "prix_repere": prix_act,
        "cible_y": prix_act + projection_y,
        "entree": prix_act,
        "stop": max(0.0001, prix_act - marge_stop),
        "limite": prix_act + marge_stop * rr,
        "explication": f"Le prix monte au-dessus de sa moyenne (RSI : {rsi_act:.1f}).",
    }
  else:
    principal = {
        "nom": "Tendance baissière (EMA 9 < EMA 21)",
        "direction": "DESCEND (BAISSE) → VENDRE",
        "action": "VENDRE (SHORT)",
        "est_hausse": False,
        "idx": n - 1,
        "points_idx": [max(0, n - 8), n - 1],
        "points_y": [float(closes[max(0, n - 8)]), prix_act],
        "neckline": ema_long,
        "prix_repere": prix_act,
        "cible_y": prix_act - projection_y,
        "entree": prix_act,
        "stop": prix_act + marge_stop,
        "limite": max(0.0001, prix_act - marge_stop * rr),
        "explication": f"Le prix descend sous sa moyenne (RSI : {rsi_act:.1f}).",
    }

  return {"principal": principal, "tous": patterns_trouves}


# --- BARRE LATÉRALE SIMPLE & DIRECTE ---
st.sidebar.header("1. Actifs & Temps")
liste_brute = st.sidebar.text_area(
    "Actifs (Or = GC=F, BTC = BTC-USD)",
    value="GC=F, BTC-USD, ETH-USD, EURUSD=X",
    height=68,
)
tickers = [t.strip().upper() for t in liste_brute.split(",") if t.strip()]
if not tickers:
  tickers = ["GC=F", "BTC-USD"]

actif_cible = st.sidebar.selectbox("Actif sur le graphique", options=tickers, index=0)

horizon_choix = st.sidebar.selectbox(
    "Intervalle des bougies",
    options=["15m (rapide)", "1h (moyen)", "1d (swing)"],
    index=1,
)
config_horizon = {
    "15m (rapide)": {"periode": "5d", "intervalle": "15m", "mult_stop": 1.2, "rr": 2.0},
    "1h (moyen)": {"periode": "1mo", "intervalle": "1h", "mult_stop": 1.5, "rr": 2.0},
    "1d (swing)": {"periode": "6mo", "intervalle": "1d", "mult_stop": 2.0, "rr": 2.5},
}
cfg = config_horizon[horizon_choix]

st.sidebar.header("2. Capital & Risque")
reservoir = st.sidebar.number_input("Capital (€)", min_value=10.0, value=56.0, step=5.0)
risque_pct = st.sidebar.slider("Risque / trade (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)

st.sidebar.header(f"3. Trade {actif_cible}")
cfg_actif = st.session_state.trades_enregistres.get(
    actif_cible,
    {"sens": "Achat (Long)", "entree": 0.0, "stop": 0.0, "tp1": 0.0, "tp2": 0.0, "tp3": 0.0},
)

with st.sidebar.expander("Coller un signal texte", expanded=False):
  texte_signal = st.text_area("Signal", value="", height=85, placeholder="BUY GC=F\nEntrée : 2650\nStop Loss : 2635\nTP1 : 2680")
  if st.button("Appliquer"):
    parsed = parser_signal_texte(texte_signal)
    st.session_state.trades_enregistres[actif_cible] = {
        "sens": parsed["sens"] or cfg_actif["sens"],
        "entree": parsed["entree"] if parsed["entree"] is not None else cfg_actif["entree"],
        "stop": parsed["stop"] if parsed["stop"] is not None else cfg_actif["stop"],
        "tp1": parsed["tps"][0] if len(parsed["tps"]) >= 1 else cfg_actif["tp1"],
        "tp2": parsed["tps"][1] if len(parsed["tps"]) >= 2 else cfg_actif["tp2"],
        "tp3": parsed["tps"][2] if len(parsed["tps"]) >= 3 else cfg_actif["tp3"],
    }
    st.rerun()

sens_input = st.sidebar.radio(
    "Sens",
    ["Achat (Long)", "Vente à découvert (Short)"],
    index=0 if cfg_actif["sens"] == "Achat (Long)" else 1,
)
entree_input = st.sidebar.number_input("Entrée (0 = auto)", min_value=0.0, value=float(cfg_actif["entree"]), step=0.01, format="%.4f")
stop_input = st.sidebar.number_input("Stop (0 = auto)", min_value=0.0, value=float(cfg_actif["stop"]), step=0.01, format="%.4f")
tp1_input = st.sidebar.number_input("Limite / TP1 (0 = auto)", min_value=0.0, value=float(cfg_actif["tp1"]), step=0.01, format="%.4f")

st.session_state.trades_enregistres[actif_cible] = {
    "sens": sens_input,
    "entree": float(entree_input),
    "stop": float(stop_input),
    "tp1": float(tp1_input),
    "tp2": float(cfg_actif["tp2"]),
    "tp3": float(cfg_actif["tp3"]),
}

st.sidebar.header("4. Telegram & Direct")
seuil_approche_pct = st.sidebar.slider("Alerte approche (%)", 5, 50, 25, 5)
alerte_sonore = st.sidebar.checkbox("Bip sonore", value=True)
telegram_actif = st.sidebar.checkbox("Alertes Telegram auto", value=True)
telegram_token = st.sidebar.text_input("Telegram Bot Token", type="password", value="")
telegram_chat_id = st.sidebar.text_input("Telegram Chat ID", value="")

if st.sidebar.button("Tester Telegram"):
  ok_t, msg_t = envoyer_message_telegram(
      telegram_token,
      telegram_chat_id,
      "✅ Telegram connecté à ton Assistant Trading !",
  )
  if ok_t:
    st.sidebar.success("Message envoyé sur Telegram !")
  else:
    st.sidebar.error(msg_t)

auto_refresh_sec = st.sidebar.selectbox(
    "Graphique en direct",
    options=[30, 60, 120, 0],
    format_func=lambda x: "Pause" if x == 0 else f"Bouge toutes les {x}s",
    index=0,
)

if st.sidebar.button("Actualiser maintenant"):
  st.cache_data.clear()
  st.rerun()


def analyser_actif(symbole: str) -> dict | None:
  df = charger_donnees(symbole, cfg["periode"], cfg["intervalle"])
  if df.empty or len(df) < 25:
    return None

  close = df["Close"]
  high = df["High"]
  low = df["Low"]

  ema12 = EMAIndicator(close=close, window=12).ema_indicator()
  ema26 = EMAIndicator(close=close, window=26).ema_indicator()
  rsi14 = RSIIndicator(close=close, window=14).rsi()
  atr14 = AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()

  df = df.copy()
  df["EMA_12"] = ema12
  df["EMA_26"] = ema26
  df["RSI_14"] = rsi14

  prix_act = float(close.iloc[-1])
  rsi_v = float(rsi14.iloc[-1])
  atr_v = float(atr14.iloc[-1]) if pd.notna(atr14.iloc[-1]) and atr14.iloc[-1] > 0 else prix_act * 0.015

  patterns_info = detecter_patterns_retournement(df, atr_v, cfg["rr"])

  reglages = st.session_state.trades_enregistres.get(
      symbole,
      {"sens": "Achat (Long)", "entree": 0.0, "stop": 0.0, "tp1": 0.0, "tp2": 0.0, "tp3": 0.0},
  )
  sens = reglages["sens"]
  mode_reel = reglages["entree"] > 0
  entree = reglages["entree"] if mode_reel else prix_act

  dist_stop_auto = atr_v * cfg["mult_stop"]
  dist_lim_auto = dist_stop_auto * cfg["rr"]

  if sens == "Achat (Long)":
    stop_auto = max(0.0001, entree - dist_stop_auto)
    lim_auto = entree + dist_lim_auto
  else:
    stop_auto = entree + dist_stop_auto
    lim_auto = max(0.0001, entree - dist_lim_auto)

  stop = reglages["stop"] if reglages["stop"] > 0 else stop_auto
  tp1 = reglages["tp1"] if reglages["tp1"] > 0 else lim_auto

  erreur_sens = (sens == "Achat (Long)" and (stop >= entree or tp1 <= entree)) or (
      sens == "Vente à découvert (Short)" and (stop <= entree or tp1 >= entree)
  )

  risque_eur = reservoir * (risque_pct / 100.0)
  risque_unit = abs(entree - stop)
  gain_unit = abs(tp1 - entree)
  qte = risque_eur / risque_unit if risque_unit > 0 else 0.0
  rr = (gain_unit / risque_unit) if risque_unit > 0 else 0.0
  gain_pot_eur = risque_eur * rr

  if sens == "Achat (Long)":
    prog_stop = ((entree - prix_act) / max(entree - stop, 1e-9)) * 100.0
    prog_lim = ((prix_act - entree) / max(tp1 - entree, 1e-9)) * 100.0
    pnl_eur = (prix_act - entree) * qte
  else:
    prog_stop = ((prix_act - entree) / max(stop - entree, 1e-9)) * 100.0
    prog_lim = ((entree - prix_act) / max(entree - tp1, 1e-9)) * 100.0
    pnl_eur = (entree - prix_act) * qte

  seuil_decl = 100.0 - seuil_approche_pct
  alerte_code, alerte_niv, alerte_txt = None, None, None

  if not erreur_sens:
    if prog_stop >= 100.0:
      alerte_code, alerte_niv = "STOP_ATTEINT", "error"
      alerte_txt = f"STOP ATTEINT ({formater_prix(stop)}) sur {symbole} — prix : {formater_prix(prix_act)}."
    elif prog_stop >= seuil_decl:
      alerte_code, alerte_niv = "APPROCHE_STOP", "warning"
      alerte_txt = f"APPROCHE STOP sur {symbole} ({prog_stop:.1f}%) — prix : {formater_prix(prix_act)}."
    elif prog_lim >= 100.0:
      alerte_code, alerte_niv = "LIMITE_ATTEINTE", "success"
      alerte_txt = f"LIMITE ATTEINTE ({formater_prix(tp1)}) sur {symbole} — prix : {formater_prix(prix_act)}."
    elif prog_lim >= seuil_decl:
      alerte_code, alerte_niv = "APPROCHE_LIMITE", "success"
      alerte_txt = f"APPROCHE LIMITE sur {symbole} ({prog_lim:.1f}%) — prix : {formater_prix(prix_act)}."

  return {
      "df": df,
      "symbole": symbole,
      "sens": sens,
      "prix_actuel": prix_act,
      "entree": entree,
      "mode_reel": mode_reel,
      "stop": stop,
      "tp1": tp1,
      "quantite": qte,
      "risque_eur": risque_eur,
      "gain_pot_eur": gain_pot_eur,
      "rr": rr,
      "pnl_eur": pnl_eur,
      "rsi": rsi_v,
      "erreur_sens": erreur_sens,
      "alerte_code": alerte_code,
      "alerte_niv": alerte_niv,
      "alerte_txt": alerte_txt,
      "patterns": patterns_info,
  }


analyses = {}
for sym in tickers:
  res = analyser_actif(sym)
  if res is not None:
    analyses[sym] = res

if not analyses:
  st.error("Aucun actif trouvé. Vérifie les symboles (ex: GC=F pour l'or, BTC-USD pour le bitcoin).")
  st.stop()

# --- ALERTES TELEGRAM ---
alertes_actives = []
cles_actives = set()

for sym, data in analyses.items():
  if data["alerte_code"] is not None and data["alerte_txt"] is not None:
    alertes_actives.append(data)
    cle = f"{sym}|{data['sens']}|{data['alerte_code']}|{round(data['entree'], 4)}|{round(data['stop'], 4)}|{round(data['tp1'], 4)}"
    cles_actives.add(cle)

    if telegram_actif and cle not in st.session_state.alertes_envoyees:
      msg_tg = (
          f"🚨 {sym} ({data['sens']})\n"
          f"{data['alerte_txt']}\n"
          f"Entrée : {formater_prix(data['entree'])} | Stop : {formater_prix(data['stop'])} | Limite : {formater_prix(data['tp1'])}\n"
          f"P&L : {data['pnl_eur']:+.2f} €"
      )
      ok_tg, _ = envoyer_message_telegram(telegram_token, telegram_chat_id, msg_tg)
      if ok_tg:
        st.session_state.alertes_envoyees.add(cle)

st.session_state.alertes_envoyees = {c for c in st.session_state.alertes_envoyees if c in cles_actives}

if alertes_actives:
  if alerte_sonore:
    jouer_bip_alerte()
  for al in alertes_actives:
    if al["alerte_niv"] == "warning":
      st.warning(al["alerte_txt"])
    elif al["alerte_niv"] == "error":
      st.error(al["alerte_txt"])
    else:
      st.success(al["alerte_txt"])

# --- ACTIF SÉLECTIONNÉ ---
cible = actif_cible if actif_cible in analyses else next(iter(analyses.keys()))
courant = analyses[cible]
df_cible = courant["df"]
pat_princ = courant["patterns"]["principal"]
est_hausse = bool(pat_princ["est_hausse"])

pill_html = (
    f'<span class="pill-hausse">▲ {pat_princ["direction"]}</span>'
    if est_hausse
    else f'<span class="pill-baisse">▼ {pat_princ["direction"]}</span>'
)

st.markdown(
    f"""
    <div class="hero-card">
      {pill_html}
      <h3 style="margin:10px 0 6px 0;">{cible} — {pat_princ['nom']}</h3>
      <p style="margin:0; color:#cbd5e1;">{pat_princ['explication']}</p>
      <div class="niveaux-grid">
        <div class="niveau-box">🎯 <b>Entrée :</b> {formater_prix(pat_princ['entree'])}</div>
        <div class="niveau-box">🛑 <b>Stop :</b> {formater_prix(pat_princ['stop'])}</div>
        <div class="niveau-box">✅ <b>Limite :</b> {formater_prix(pat_princ['limite'])}</div>
        <div class="niveau-box">🕒 <b>Heure :</b> {df_cible.index[-1].strftime("%d/%m %H:%M")}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.button("✈️ Envoyer ce plan sur Telegram"):
  msg_plan = (
      f"📊 {cible} ({df_cible.index[-1].strftime('%d/%m %H:%M')})\n"
      f"Figure : {pat_princ['nom']}\n"
      f"Sens : {pat_princ['direction']}\n"
      f"Entrée : {formater_prix(pat_princ['entree'])}\n"
      f"Stop : {formater_prix(pat_princ['stop'])}\n"
      f"Limite : {formater_prix(pat_princ['limite'])}"
  )
  ok_p, info_p = envoyer_message_telegram(telegram_token, telegram_chat_id, msg_plan)
  if ok_p:
    st.success("Plan envoyé sur Telegram !")
  else:
    st.error(info_p)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Prix actuel", formater_prix(courant["prix_actuel"]), delta=f"Entrée : {formater_prix(courant['entree'])}", delta_color="off")
m2.metric("Stop", formater_prix(courant["stop"]), delta=f"-{courant['risque_eur']:.2f} € max", delta_color="inverse")
m3.metric("Limite", formater_prix(courant["tp1"]), delta=f"+{courant['gain_pot_eur']:.2f} € visés")
m4.metric("P&L estimé", f"{courant['pnl_eur']:+.2f} €", delta=f"Taille : {courant['quantite']:.4f}", delta_color="off")

# --- GRAPHIQUE BOUGIES + SENS + PRIX + HEURE ---
fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.07,
    row_heights=[0.76, 0.24],
    subplot_titles=(
        f"Bougies {cible} ({cfg['intervalle']}) — {df_cible.index[-1].strftime('%d/%m/%Y %H:%M')} | Prix : {formater_prix(courant['prix_actuel'])}",
        "RSI (14)",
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
    go.Scatter(x=df_cible.index, y=df_cible["EMA_12"], name="EMA 12", line=dict(width=1.5, color="#38bdf8")),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(x=df_cible.index, y=df_cible["EMA_26"], name="EMA 26", line=dict(width=1.5, color="#f59e0b")),
    row=1,
    col=1,
)

# Tracés géométriques de la figure sur les bougies
pts_x = [df_cible.index[min(max(int(i), 0), len(df_cible) - 1)] for i in pat_princ["points_idx"]]
pts_y = pat_princ["points_y"]
couleur_sens = "#34d399" if est_hausse else "#f87171"

fig.add_trace(
    go.Scatter(
        x=pts_x,
        y=pts_y,
        mode="lines+markers",
        name=f"Tracé {pat_princ['nom']}",
        line=dict(color=couleur_sens, width=2.4, dash="dot"),
        marker=dict(size=8, color=couleur_sens, line=dict(color="#ffffff", width=1)),
    ),
    row=1,
    col=1,
)

# Flèche de sens (monte ou descend) à la dernière bougie
x_fin = df_cible.index[-1]
y_fin = courant["prix_actuel"]
y_fleche = float(pat_princ["cible_y"])

fig.add_annotation(
    x=x_fin,
    y=y_fleche,
    ax=x_fin,
    ay=y_fin,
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

# Lignes Entrée / Stop / Limite avec prix
fig.add_hline(
    y=courant["entree"],
    line_dash="solid",
    line_color="#60a5fa",
    annotation_text=f"Entrée {formater_prix(courant['entree'])}",
    annotation_position="top left",
    row=1,
    col=1,
)
fig.add_hline(
    y=courant["stop"],
    line_dash="dash",
    line_color="#f87171",
    annotation_text=f"Stop {formater_prix(courant['stop'])}",
    annotation_position="bottom left",
    row=1,
    col=1,
)
fig.add_hline(
    y=courant["tp1"],
    line_dash="dash",
    line_color="#34d399",
    annotation_text=f"Limite {formater_prix(courant['tp1'])}",
    annotation_position="top left",
    row=1,
    col=1,
)

fig.add_trace(
    go.Scatter(x=df_cible.index, y=df_cible["RSI_14"], name="RSI (14)", line=dict(color="#c084fc", width=1.6)),
    row=2,
    col=1,
)
fig.add_hline(y=70, line_dash="dot", line_color="#f87171", annotation_text="70", row=2, col=1)
fig.add_hline(y=30, line_dash="dot", line_color="#34d399", annotation_text="30", row=2, col=1)

fig.update_xaxes(
    tickformat="%d/%m %H:%M",
    showgrid=True,
    gridcolor="rgba(148,163,184,0.14)",
    title_text="Date & Heure (Europe/Paris)",
    row=2,
    col=1,
)
fig.update_xaxes(tickformat="%d/%m %H:%M", showgrid=True, gridcolor="rgba(148,163,184,0.14)", row=1, col=1)
fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.14)", side="right", title_text="Prix", row=1, col=1)
fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.14)", side="right", range=[0, 100], title_text="RSI", row=2, col=1)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.55)",
    height=640,
    xaxis_rangeslider_visible=False,
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Les 10 figures de retournement (référence)"):
  st.write(
      "- **Haussières (monte → acheter)** : Double Bottom, Inverse Head & Shoulders, "
      "Falling Wedge, Triple Bottom, Rounding Bottom.\n"
      "- **Baissières (descend → vendre)** : Double Top, Head & Shoulders, "
      "Rising Wedge, Triple Top, Broadening Top."
  )

if auto_refresh_sec > 0:
  time.sleep(auto_refresh_sec)
  st.cache_data.clear()
  st.rerun()
