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
    page_title="Assistant Trading & Patterns",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
      .carte-signal {
        background: #141923;
        border: 1px solid #263042;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
      }
      .badge-achat {
        display: inline-block;
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid #10b981;
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
      }
      .badge-vente {
        display: inline-block;
        background: rgba(239, 68, 68, 0.18);
        color: #f87171;
        border: 1px solid #ef4444;
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📈 Assistant Trading — Prix, Heure, Retournements & Alertes")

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
    return False, "Bot Token ou Chat ID manquant."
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
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  n = len(df)
  prix_act = float(closes[-1])
  marge_stop = max(atr_v * 1.2, prix_act * 0.004)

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

  if len(pics_idx) >= 2:
    i1, i2 = pics_idx[-2], pics_idx[-1]
    if tol(highs[i1], highs[i2], 0.012) and i2 - i1 >= 4:
      neckline = float(np.min(lows[i1 : i2 + 1]))
      patterns_trouves.append({
          "nom": "Double Top",
          "direction": "BAISSE → VENDRE (SHORT)",
          "idx": i2,
          "prix_repere": float(highs[i2]),
          "entree": prix_act,
          "stop": float(max(highs[i1], highs[i2])) + marge_stop * 0.5,
          "limite": max(0.0001, prix_act - marge_stop * rr),
          "explication": f"Deux sommets proches (~{formater_prix(highs[i2])}) avec ligne de cou vers {formater_prix(neckline)}.",
      })

  if len(creux_idx) >= 2:
    c1, c2 = creux_idx[-2], creux_idx[-1]
    if tol(lows[c1], lows[c2], 0.012) and c2 - c1 >= 4:
      neckline = float(np.max(highs[c1 : c2 + 1]))
      patterns_trouves.append({
          "nom": "Double Bottom",
          "direction": "HAUSSE → ACHETER (LONG)",
          "idx": c2,
          "prix_repere": float(lows[c2]),
          "entree": prix_act,
          "stop": max(0.0001, float(min(lows[c1], lows[c2])) - marge_stop * 0.5),
          "limite": prix_act + marge_stop * rr,
          "explication": f"Deux creux proches (~{formater_prix(lows[c2])}) avec ligne de cou vers {formater_prix(neckline)}.",
      })

  if len(pics_idx) >= 3:
    i1, i2, i3 = pics_idx[-3], pics_idx[-2], pics_idx[-1]
    if tol(highs[i1], highs[i2], 0.015) and tol(highs[i2], highs[i3], 0.015):
      patterns_trouves.append({
          "nom": "Triple Top",
          "direction": "BAISSE → VENDRE (SHORT)",
          "idx": i3,
          "prix_repere": float(highs[i3]),
          "entree": prix_act,
          "stop": float(max(highs[i1], highs[i2], highs[i3])) + marge_stop * 0.5,
          "limite": max(0.0001, prix_act - marge_stop * rr),
          "explication": f"Trois sommets alignés autour de {formater_prix(highs[i3])}, résistance forte.",
      })

  if len(creux_idx) >= 3:
    c1, c2, c3 = creux_idx[-3], creux_idx[-2], creux_idx[-1]
    if tol(lows[c1], lows[c2], 0.015) and tol(lows[c2], lows[c3], 0.015):
      patterns_trouves.append({
          "nom": "Triple Bottom",
          "direction": "HAUSSE → ACHETER (LONG)",
          "idx": c3,
          "prix_repere": float(lows[c3]),
          "entree": prix_act,
          "stop": max(0.0001, float(min(lows[c1], lows[c2], lows[c3])) - marge_stop * 0.5),
          "limite": prix_act + marge_stop * rr,
          "explication": f"Trois creux alignés autour de {formater_prix(lows[c3])}, support solide.",
      })

  if len(pics_idx) >= 3:
    g, t, d = pics_idx[-3], pics_idx[-2], pics_idx[-1]
    if highs[t] > highs[g] * 1.005 and highs[t] > highs[d] * 1.005 and tol(highs[g], highs[d], 0.02):
      neckline = float(np.min(lows[g : d + 1]))
      patterns_trouves.append({
          "nom": "Head & Shoulders",
          "direction": "BAISSE → VENDRE (SHORT)",
          "idx": d,
          "prix_repere": float(highs[t]),
          "entree": prix_act,
          "stop": float(highs[t]) + marge_stop * 0.4,
          "limite": max(0.0001, prix_act - marge_stop * rr),
          "explication": f"Tête à {formater_prix(highs[t])} encadrée par deux épaules ; cassure sous {formater_prix(neckline)} baissière.",
      })

  if len(creux_idx) >= 3:
    g, t, d = creux_idx[-3], creux_idx[-2], creux_idx[-1]
    if lows[t] < lows[g] * 0.995 and lows[t] < lows[d] * 0.995 and tol(lows[g], lows[d], 0.02):
      neckline = float(np.max(highs[g : d + 1]))
      patterns_trouves.append({
          "nom": "Inverse Head & Shoulders",
          "direction": "HAUSSE → ACHETER (LONG)",
          "idx": d,
          "prix_repere": float(lows[t]),
          "entree": prix_act,
          "stop": max(0.0001, float(lows[t]) - marge_stop * 0.4),
          "limite": prix_act + marge_stop * rr,
          "explication": f"Creux central à {formater_prix(lows[t])} entre deux creux plus hauts ; retournement haussier.",
      })

  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    p1, p2 = pics_idx[-2], pics_idx[-1]
    c1, c2 = creux_idx[-2], creux_idx[-1]
    pente_haut = (highs[p2] - highs[p1]) / max(p2 - p1, 1)
    pente_bas = (lows[c2] - lows[c1]) / max(c2 - c1, 1)
    if pente_haut > 0 and pente_bas > 0 and pente_bas > pente_haut:
      patterns_trouves.append({
          "nom": "Rising Wedge",
          "direction": "BAISSE → VENDRE (SHORT)",
          "idx": n - 1,
          "prix_repere": prix_act,
          "entree": prix_act,
          "stop": float(max(highs[p1], highs[p2])) + marge_stop * 0.4,
          "limite": max(0.0001, prix_act - marge_stop * rr),
          "explication": "Biseau ascendant : essoufflement haussier, risque de cassure baissière.",
      })
    elif pente_haut < 0 and pente_bas < 0 and abs(pente_bas) < abs(pente_haut):
      patterns_trouves.append({
          "nom": "Falling Wedge",
          "direction": "HAUSSE → ACHETER (LONG)",
          "idx": n - 1,
          "prix_repere": prix_act,
          "entree": prix_act,
          "stop": max(0.0001, float(min(lows[c1], lows[c2])) - marge_stop * 0.4),
          "limite": prix_act + marge_stop * rr,
          "explication": "Biseau descendant : pression vendeuse qui faiblit, rebond haussier probable.",
      })

  if n >= 20:
    zone_20 = lows[-20:]
    tiers = len(zone_20) // 3
    m_gauche = float(np.mean(zone_20[:tiers]))
    m_milieu = float(np.mean(zone_20[tiers : 2 * tiers]))
    m_droite = float(np.mean(zone_20[2 * tiers :]))
    if m_milieu < m_gauche * 0.992 and m_milieu < m_droite * 0.992 and m_droite > m_milieu * 1.005:
      patterns_trouves.append({
          "nom": "Rounding Bottom",
          "direction": "HAUSSE → ACHETER (LONG)",
          "idx": n - 1,
          "prix_repere": float(np.min(zone_20)),
          "entree": prix_act,
          "stop": max(0.0001, float(np.min(zone_20)) - marge_stop * 0.4),
          "limite": prix_act + marge_stop * rr,
          "explication": "Creux arrondi en 'U' : accumulation progressive, reprise haussière.",
      })

  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    p1, p2 = pics_idx[-2], pics_idx[-1]
    c1, c2 = creux_idx[-2], creux_idx[-1]
    if highs[p2] > highs[p1] * 1.005 and lows[c2] < lows[c1] * 0.995:
      patterns_trouves.append({
          "nom": "Broadening Top",
          "direction": "BAISSE → VENDRE (SHORT)",
          "idx": n - 1,
          "prix_repere": float(highs[p2]),
          "entree": prix_act,
          "stop": float(highs[p2]) + marge_stop * 0.4,
          "limite": max(0.0001, prix_act - marge_stop * rr),
          "explication": "Sommet élargi : forte volatilité en fin de hausse, risque de retournement baissier.",
      })

  ema_court = float(EMAIndicator(close=df["Close"], window=9).ema_indicator().iloc[-1])
  ema_long = float(EMAIndicator(close=df["Close"], window=21).ema_indicator().iloc[-1])
  rsi_act = float(RSIIndicator(close=df["Close"], window=14).rsi().iloc[-1])

  if patterns_trouves:
    principal = patterns_trouves[-1]
  elif rsi_act >= 70 and prix_act >= ema_court:
    principal = {
        "nom": "Surachat RSI (Retournement baisse possible)",
        "direction": "BAISSE POSSIBLE → VENDRE / PRUDENCE",
        "idx": n - 1,
        "prix_repere": prix_act,
        "entree": prix_act,
        "stop": prix_act + marge_stop,
        "limite": max(0.0001, prix_act - marge_stop * rr),
        "explication": f"RSI élevé ({rsi_act:.1f}) : surveille un rejet baissier.",
    }
  elif rsi_act <= 30 and prix_act <= ema_court:
    principal = {
        "nom": "Survente RSI (Rebond hausse possible)",
        "direction": "HAUSSE POSSIBLE → ACHETER / PRUDENCE",
        "idx": n - 1,
        "prix_repere": prix_act,
        "entree": prix_act,
        "stop": max(0.0001, prix_act - marge_stop),
        "limite": prix_act + marge_stop * rr,
        "explication": f"RSI bas ({rsi_act:.1f}) : surveille un rebond haussier.",
    }
  elif ema_court > ema_long:
    principal = {
        "nom": "Tendance haussière en cours",
        "direction": "HAUSSE → ACHETER SUR REPLIS",
        "idx": n - 1,
        "prix_repere": prix_act,
        "entree": prix_act,
        "stop": max(0.0001, prix_act - marge_stop),
        "limite": prix_act + marge_stop * rr,
        "explication": "Moyenne courte au-dessus de la moyenne longue : tendance haussière.",
    }
  else:
    principal = {
        "nom": "Tendance baissière en cours",
        "direction": "BAISSE → VENDRE SUR REBOND",
        "idx": n - 1,
        "prix_repere": prix_act,
        "entree": prix_act,
        "stop": prix_act + marge_stop,
        "limite": max(0.0001, prix_act - marge_stop * rr),
        "explication": "Moyenne courte sous la moyenne longue : tendance baissière.",
    }

  return {"principal": principal, "tous": patterns_trouves}


st.sidebar.header("1. Actifs & Horizon")
liste_brute = st.sidebar.text_area(
    "Actifs (Or = GC=F, ou XAUUSD=X)",
    value="GC=F, BTC-USD, ETH-USD, EURUSD=X",
    height=68,
)
tickers = [t.strip().upper() for t in liste_brute.split(",") if t.strip()]
if not tickers:
  tickers = ["GC=F", "BTC-USD"]

actif_cible = st.sidebar.selectbox("Actif à afficher", options=tickers, index=0)

horizon_choix = st.sidebar.selectbox(
    "Horizon de temps",
    options=["Court terme (15m)", "Moyen terme (1h)", "Swing (1j)"],
    index=1,
)

config_horizon = {
    "Court terme (15m)": {"periode": "5d", "intervalle": "15m", "mult_stop": 1.2, "rr": 2.0},
    "Moyen terme (1h)": {"periode": "1mo", "intervalle": "1h", "mult_stop": 1.5, "rr": 2.0},
    "Swing (1j)": {"periode": "6mo", "intervalle": "1d", "mult_stop": 2.0, "rr": 2.5},
}
cfg = config_horizon[horizon_choix]

st.sidebar.header("2. Capital & Risque")
reservoir = st.sidebar.number_input("Capital (€)", min_value=10.0, value=56.0, step=5.0)
risque_pct = st.sidebar.slider("Risque max / trade (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)

st.sidebar.header(f"3. Trade sur {actif_cible}")
cfg_actif = st.session_state.trades_enregistres.get(
    actif_cible,
    {"sens": "Achat (Long)", "entree": 0.0, "stop": 0.0, "tp1": 0.0, "tp2": 0.0, "tp3": 0.0},
)

with st.sidebar.expander("Coller un signal texte", expanded=False):
  texte_signal = st.text_area(
      "Texte du signal",
      value="",
      height=90,
      placeholder="BUY GOLD\nEntrée : 2650\nStop Loss : 2635\nTP1 : 2680",
  )
  if st.button("Appliquer signal"):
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

sens_options = ["Achat (Long)", "Vente à découvert (Short)"]
sens_index = 0 if cfg_actif["sens"] == "Achat (Long)" else 1
sens_input = st.sidebar.radio("Sens", sens_options, index=sens_index)

entree_input = st.sidebar.number_input("Entrée (0 = auto)", min_value=0.0, value=float(cfg_actif["entree"]), step=0.01, format="%.4f")
stop_input = st.sidebar.number_input("Stop (0 = auto)", min_value=0.0, value=float(cfg_actif["stop"]), step=0.01, format="%.4f")
tp1_input = st.sidebar.number_input("Limite / TP1 (0 = auto)", min_value=0.0, value=float(cfg_actif["tp1"]), step=0.01, format="%.4f")
tp2_input = st.sidebar.number_input("TP2 (optionnel)", min_value=0.0, value=float(cfg_actif["tp2"]), step=0.01, format="%.4f")
tp3_input = st.sidebar.number_input("TP3 (optionnel)", min_value=0.0, value=float(cfg_actif["tp3"]), step=0.01, format="%.4f")

col_b1, col_b2 = st.sidebar.columns(2)
if col_b1.button("Sauvegarder"):
  st.session_state.trades_enregistres[actif_cible] = {
      "sens": sens_input,
      "entree": float(entree_input),
      "stop": float(stop_input),
      "tp1": float(tp1_input),
      "tp2": float(tp2_input),
      "tp3": float(tp3_input),
  }
  st.sidebar.success("Sauvegardé.")

if col_b2.button("Effacer"):
  st.session_state.trades_enregistres.pop(actif_cible, None)
  st.rerun()

st.session_state.trades_enregistres[actif_cible] = {
    "sens": sens_input,
    "entree": float(entree_input),
    "stop": float(stop_input),
    "tp1": float(tp1_input),
    "tp2": float(tp2_input),
    "tp3": float(tp3_input),
}

st.sidebar.header("4. Alertes & Telegram")
seuil_approche_pct = st.sidebar.slider("Alerte approche (%)", 5, 50, 25, 5)
alerte_sonore = st.sidebar.checkbox("Bip sonore", value=True)
telegram_actif = st.sidebar.checkbox("Alertes Telegram", value=False)
telegram_token = st.sidebar.text_input("Telegram Bot Token", type="password", value="")
telegram_chat_id = st.sidebar.text_input("Telegram Chat ID", value="")

if st.sidebar.button("Tester Telegram"):
  ok_t, msg_t = envoyer_message_telegram(
      telegram_token,
      telegram_chat_id,
      "Test réussi : ton Assistant Trading est connecté à Telegram.",
  )
  if ok_t:
    st.sidebar.success("Message test envoyé !")
  else:
    st.sidebar.error(msg_t)

auto_refresh_sec = st.sidebar.selectbox(
    "Actualisation auto",
    options=[0, 30, 60, 120],
    format_func=lambda x: "Manuel" if x == 0 else f"Toutes les {x}s",
    index=0,
)

if st.sidebar.button("Rafraîchir"):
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
  ema_r = float(ema12.iloc[-1])
  ema_l = float(ema26.iloc[-1])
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

  erreur_sens = False
  if sens == "Achat (Long)" and (stop >= entree or tp1 <= entree):
    erreur_sens = True
  elif sens == "Vente à découvert (Short)" and (stop <= entree or tp1 >= entree):
    erreur_sens = True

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

  if sens == "Achat (Long)":
    if ema_r > ema_l and 35 <= rsi_v <= 68:
      signal_tech = "FAVORABLE ACHAT"
    elif rsi_v > 70:
      signal_tech = "PRUDENCE (SURACHAT)"
    else:
      signal_tech = "ATTENDRE"
  else:
    if ema_r < ema_l and 32 <= rsi_v <= 65:
      signal_tech = "FAVORABLE VENTE"
    elif rsi_v < 30:
      signal_tech = "PRUDENCE (SURVENTE)"
    else:
      signal_tech = "ATTENDRE"

  seuil_decl = 100.0 - seuil_approche_pct
  alerte_code, alerte_niv, alerte_txt = None, None, None

  if not erreur_sens:
    if prog_stop >= 100.0:
      alerte_code, alerte_niv = "STOP_ATTEINT", "error"
      alerte_txt = f"STOP ATTEINT ({formater_prix(stop)}) sur {symbole} — prix : {formater_prix(prix_act)}."
    elif prog_stop >= seuil_decl:
      alerte_code, alerte_niv = "APPROCHE_STOP", "warning"
      alerte_txt = f"APPROCHE STOP sur {symbole} : {prog_stop:.1f}% vers {formater_prix(stop)} (prix : {formater_prix(prix_act)})."
    elif prog_lim >= 100.0:
      alerte_code, alerte_niv = "LIMITE_ATTEINTE", "success"
      alerte_txt = f"LIMITE / TP1 ATTEINTE ({formater_prix(tp1)}) sur {symbole} — prix : {formater_prix(prix_act)}."
    elif prog_lim >= seuil_decl:
      alerte_code, alerte_niv = "APPROCHE_LIMITE", "success"
      alerte_txt = f"APPROCHE LIMITE / TP1 sur {symbole} : {prog_lim:.1f}% vers {formater_prix(tp1)} (prix : {formater_prix(prix_act)})."

  return {
      "df": df,
      "symbole": symbole,
      "sens": sens,
      "prix_actuel": prix_act,
      "entree": entree,
      "mode_reel": mode_reel,
      "stop": stop,
      "tp1": tp1,
      "tp2": reglages["tp2"],
      "tp3": reglages["tp3"],
      "quantite": qte,
      "risque_eur": risque_eur,
      "gain_pot_eur": gain_pot_eur,
      "rr": rr,
      "pnl_eur": pnl_eur,
      "signal_tech": signal_tech,
      "erreur_sens": erreur_sens,
      "alerte_code": alerte_code,
      "alerte_niv": alerte_niv,
      "alerte_txt": alerte_txt,
      "patterns": patterns_info,
  }


analyses = {}
indisponibles = []
for sym in tickers:
  res = analyser_actif(sym)
  if res is None:
    indisponibles.append(sym)
  else:
    analyses[sym] = res

if indisponibles:
  st.warning(f"Symboles introuvables ou sans données : {', '.join(indisponibles)}")

if not analyses:
  st.error("Aucun actif valide. Vérifie les symboles (ex: GC=F pour l'or, BTC-USD pour le bitcoin).")
  st.stop()

alertes_actives = []
cles_actives = set()

for sym, data in analyses.items():
  if data["alerte_code"] is not None and data["alerte_txt"] is not None:
    alertes_actives.append(data)
    cle = f"{sym}|{data['sens']}|{data['alerte_code']}|{round(data['entree'], 4)}|{round(data['stop'], 4)}|{round(data['tp1'], 4)}"
    cles_actives.add(cle)

    if telegram_actif and cle not in st.session_state.alertes_envoyees:
      msg_tg = (
          f"[{sym} — {data['sens']}]\n"
          f"{data['alerte_txt']}\n"
          f"Entrée : {formater_prix(data['entree'])} | Stop : {formater_prix(data['stop'])} | TP1 : {formater_prix(data['tp1'])}\n"
          f"P&L latent : {data['pnl_eur']:+.2f} €"
      )
      ok_tg, info_tg = envoyer_message_telegram(telegram_token, telegram_chat_id, msg_tg)
      if ok_tg:
        st.session_state.alertes_envoyees.add(cle)
        st.caption(f"Notification Telegram envoyée pour {sym}.")
      else:
        st.error(f"Telegram ({sym}) : {info_tg}")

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
else:
  st.info(
      f"Surveillance active ({len(analyses)} actif(s)) — Capital : {reservoir:.2f} € "
      f"| Risque max : {reservoir * (risque_pct / 100.0):.2f} € / trade."
  )

st.subheader("Vue d'ensemble")
lignes = []
for sym, d in analyses.items():
  pat_nom = d["patterns"]["principal"]["nom"]
  pat_dir = d["patterns"]["principal"]["direction"]
  lignes.append({
      "Actif": sym,
      "Prix": formater_prix(d["prix_actuel"]),
      "Sens": "ACHAT" if d["sens"] == "Achat (Long)" else "VENTE",
      "Figure / Lecture": f"{pat_nom} ({pat_dir})",
      "Entrée": formater_prix(d["entree"]),
      "Stop": formater_prix(d["stop"]),
      "Limite": formater_prix(d["tp1"]),
      "P&L (€)": round(d["pnl_eur"], 2),
      "Alerte": d["alerte_code"] if d["alerte_code"] else "OK",
  })
st.dataframe(pd.DataFrame(lignes), use_container_width=True, hide_index=True)

cible = actif_cible if actif_cible in analyses else next(iter(analyses.keys()))
courant = analyses[cible]
df_cible = courant["df"]
pat_princ = courant["patterns"]["principal"]

if courant["erreur_sens"]:
  st.warning(
      f"Attention sur {cible} : le Stop ({formater_prix(courant['stop'])}) ou la Limite ({formater_prix(courant['tp1'])}) "
      f"n'est pas du bon côté par rapport à l'Entrée ({formater_prix(courant['entree'])}) pour un {courant['sens']}."
  )

st.subheader(f"Lecture graphique & Retournement — {cible}")
badge_cls = "badge-achat" if "ACHAT" in pat_princ["direction"] or "HAUSSE" in pat_princ["direction"] else "badge-vente"

st.markdown(
    f"""
    <div class="carte-signal">
      <span class="{badge_cls}">{pat_princ['direction']}</span>
      <h4 style="margin:8px 0 6px 0;">Figure repérée : {pat_princ['nom']}</h4>
      <p style="margin:0 0 8px 0; color:#cbd5e1;">{pat_princ['explication']}</p>
      <p style="margin:0; font-size:0.95rem;">
        <b>Plan suggéré sur figure :</b>
        Entrée ≈ <b>{formater_prix(pat_princ['entree'])}</b> •
        Stop ≈ <b>{formater_prix(pat_princ['stop'])}</b> •
        Limite ≈ <b>{formater_prix(pat_princ['limite'])}</b>
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Entrée" + (" (réelle)" if courant["mode_reel"] else " (auto)"),
    formater_prix(courant["entree"]),
    delta=f"Prix : {formater_prix(courant['prix_actuel'])}",
    delta_color="off",
)
c2.metric("STOP LOSS", formater_prix(courant["stop"]), delta=f"-{courant['risque_eur']:.2f} € max", delta_color="inverse")
c3.metric("LIMITE (TP1)", formater_prix(courant["tp1"]), delta=f"+{courant['gain_pot_eur']:.2f} € visés")
c4.metric("Taille conseillée", f"{courant['quantite']:.4f}", delta=f"P&L : {courant['pnl_eur']:+.2f} €", delta_color="off")

dernier_horodatage = df_cible.index[-1].strftime("%d/%m/%Y à %H:%M")

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    row_heights=[0.74, 0.26],
    subplot_titles=(
        f"{cible} ({cfg['intervalle']}) — Dernière bougie : {dernier_horodatage} | Prix actuel : {formater_prix(courant['prix_actuel'])}",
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
        name="Prix",
        increasing_line_color="#10b981",
        decreasing_line_color="#ef4444",
    ),
    row=1,
    col=1,
)
fig.add_trace(go.Scatter(x=df_cible.index, y=df_cible["EMA_12"], name="EMA 12", line=dict(width=1.5, color="#38bdf8")), row=1, col=1)
fig.add_trace(go.Scatter(x=df_cible.index, y=df_cible["EMA_26"], name="EMA 26", line=dict(width=1.5, color="#f59e0b")), row=1, col=1)

idx_pat = min(max(int(pat_princ["idx"]), 0), len(df_cible) - 1)
x_pat = df_cible.index[idx_pat]
y_pat = float(pat_princ["prix_repere"])
est_haussier = "HAUSSE" in pat_princ["direction"] or "ACHAT" in pat_princ["direction"]

fig.add_trace(
    go.Scatter(
        x=[x_pat],
        y=[y_pat],
        mode="markers+text",
        name=pat_princ["nom"],
        text=[f"{pat_princ['nom']} ({formater_prix(y_pat)})"],
        textposition="top center" if est_haussier else "bottom center",
        marker=dict(
            size=13,
            symbol="triangle-up" if est_haussier else "triangle-down",
            color="#34d399" if est_haussier else "#f87171",
            line=dict(color="white", width=1),
        ),
    ),
    row=1,
    col=1,
)

fig.add_hline(
    y=courant["entree"],
    line_dash="solid",
    line_color="#60a5fa",
    annotation_text=f"Entrée : {formater_prix(courant['entree'])}",
    annotation_position="top left",
    row=1,
    col=1,
)
fig.add_hline(
    y=courant["stop"],
    line_dash="dash",
    line_color="#f87171",
    annotation_text=f"Stop : {formater_prix(courant['stop'])}",
    annotation_position="bottom left",
    row=1,
    col=1,
)
fig.add_hline(
    y=courant["tp1"],
    line_dash="dash",
    line_color="#34d399",
    annotation_text=f"Limite (TP1) : {formater_prix(courant['tp1'])}",
    annotation_position="top left",
    row=1,
    col=1,
)

for idx_tp, val_tp in enumerate([courant["tp2"], courant["tp3"]], start=2):
  if val_tp > 0:
    fig.add_hline(
        y=val_tp,
        line_dash="dot",
        line_color="#2dd4bf",
        annotation_text=f"TP{idx_tp} : {formater_prix(val_tp)}",
        annotation_position="top left",
        row=1,
        col=1,
    )

fig.add_trace(go.Scatter(x=df_cible.index, y=df_cible["RSI_14"], name="RSI (14)", line=dict(color="#c084fc", width=1.6)), row=2, col=1)
fig.add_hline(y=70, line_dash="dot", line_color="#f87171", annotation_text="70", row=2, col=1)
fig.add_hline(y=30, line_dash="dot", line_color="#34d399", annotation_text="30", row=2, col=1)

fig.update_xaxes(
    tickformat="%d/%m %H:%M",
    showgrid=True,
    gridcolor="rgba(148,163,184,0.12)",
    title_text="Date et heure (Europe/Paris)",
    row=2,
    col=1,
)
fig.update_xaxes(tickformat="%d/%m %H:%M", showgrid=True, gridcolor="rgba(148,163,184,0.12)", row=1, col=1)
fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)", side="right", title_text="Prix", row=1, col=1)
fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.12)", side="right", range=[0, 100], title_text="RSI", row=2, col=1)

fig.update_layout(
    template="plotly_dark",
    height=640,
    xaxis_rangeslider_visible=False,
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Voir les 10 figures de retournement de la fiche"):
  st.caption(
      "1. Double Top (baisse) • 2. Double Bottom (hausse) • 3. Head & Shoulders (baisse) • "
      "4. Inverse Head & Shoulders (hausse) • 5. Rising Wedge (baisse) • 6. Falling Wedge (hausse) • "
      "7. Triple Top (baisse) • 8. Triple Bottom (hausse) • 9. Rounding Bottom (hausse) • "
      "10. Broadening Top (baisse)"
  )
  if courant["patterns"]["tous"]:
    for p in courant["patterns"]["tous"]:
      st.write(f"- **{p['nom']}** → {p['direction']} : {p['explication']}")
  else:
    st.write("Aucun des 10 motifs géométriques exacts n'est déclenché sur la fenêtre actuelle ; l'encadré ci-dessus affiche la lecture de tendance/RSI en cours.")

if auto_refresh_sec > 0:
  time.sleep(auto_refresh_sec)
  st.cache_data.clear()
  st.rerun()a
