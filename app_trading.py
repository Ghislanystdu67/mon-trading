import base64
import io
import math
import re
import struct
import time
import wave

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange
import yfinance as yf

st.set_page_config(page_title="Assistant Trading Pro", layout="wide")
st.title("Assistant de Trading Temps Réel (Entrée, Stop, Limites & Telegram)")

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


@st.cache_data(ttl=30)
def charger_donnees(symbole: str, periode: str, intervalle: str) -> pd.DataFrame:
  df_tmp = yf.download(symbole, period=periode, interval=intervalle, progress=False)
  if df_tmp is None or df_tmp.empty:
    return pd.DataFrame()
  if isinstance(df_tmp.columns, pd.MultiIndex):
    df_tmp.columns = df_tmp.columns.get_level_values(0)
  return df_tmp.dropna()


st.sidebar.header("1. Actifs et horizon de temps")
liste_brute = st.sidebar.text_area(
    "Actifs à surveiller (séparés par virgule)",
    value="GC=F, BTC-USD, ETH-USD, EURUSD=X",
    height=68,
)
tickers = [t.strip().upper() for t in liste_brute.split(",") if t.strip()]
if not tickers:
  tickers = ["BTC-USD"]

actif_cible = st.sidebar.selectbox("Actif affiché sur le graphique", options=tickers, index=0)

horizon_choix = st.sidebar.selectbox(
    "En combien de temps ?",
    options=[
        "Court terme (quelques heures / 1j)",
        "Moyen terme (quelques jours / 2 semaines)",
        "Swing (1 à 3 mois)",
    ],
    index=1,
)

config_horizon = {
    "Court terme (quelques heures / 1j)": {"periode": "5d", "intervalle": "15m", "mult_stop": 1.2, "rr": 2.0},
    "Moyen terme (quelques jours / 2 semaines)": {"periode": "1mo", "intervalle": "1h", "mult_stop": 1.5, "rr": 2.0},
    "Swing (1 à 3 mois)": {"periode": "6mo", "intervalle": "1d", "mult_stop": 2.0, "rr": 2.5},
}
cfg = config_horizon[horizon_choix]

st.sidebar.header("2. Ton réservoir et ton risque")
reservoir = st.sidebar.number_input("Réservoir / Capital (€)", min_value=10.0, value=56.0, step=5.0)
risque_pct = st.sidebar.slider("Risque max par trade (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5)

st.sidebar.header(f"3. Trade réel / Signal ({actif_cible})")
cfg_actif = st.session_state.trades_enregistres.get(
    actif_cible,
    {"sens": "Achat (Long)", "entree": 0.0, "stop": 0.0, "tp1": 0.0, "tp2": 0.0, "tp3": 0.0},
)

with st.sidebar.expander("Coller un signal texte (optionnel)", expanded=False):
  texte_signal = st.text_area(
      "Texte du signal",
      value="",
      height=100,
      placeholder="BUY LIMIT XAUUSD\nZone d'entrée : 3774 - 3777\nStop Loss : 3764\nTP1 : 3784\nTP2 : 3792",
  )
  if st.button("Appliquer ce signal à l'actif"):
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
sens_input = st.sidebar.radio("Sens du trade", sens_options, index=sens_index)

entree_input = st.sidebar.number_input("Prix d'entrée (0 = prix actuel)", min_value=0.0, value=float(cfg_actif["entree"]), step=0.01, format="%.4f")
stop_input = st.sidebar.number_input("Stop-Loss (0 = auto ATR)", min_value=0.0, value=float(cfg_actif["stop"]), step=0.01, format="%.4f")
tp1_input = st.sidebar.number_input("Limite / TP1 (0 = auto R:R)", min_value=0.0, value=float(cfg_actif["tp1"]), step=0.01, format="%.4f")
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
  st.sidebar.success(f"Enregistré pour {actif_cible}.")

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
seuil_approche_pct = st.sidebar.slider("Alerter quand il reste moins de (%)", 5, 50, 25, 5)
alerte_sonore = st.sidebar.checkbox("Bip sonore sur alerte", value=True)
telegram_actif = st.sidebar.checkbox("Envoyer les alertes sur Telegram", value=False)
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
    "Actualisation auto des prix",
    options=[0, 30, 60, 120],
    format_func=lambda x: "Désactivée (manuel)" if x == 0 else f"Toutes les {x} sec",
    index=0,
)

if st.sidebar.button("Rafraîchir maintenant"):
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

  reglages = st.session_state.trades_enregistres.get(
      symbole,
      {"sens": "Achat (Long)", "entree": 0.0, "stop": 0.0, "tp1": 0.0, "tp2": 0.0
