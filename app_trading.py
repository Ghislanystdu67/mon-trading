from datetime import datetime, time
import hashlib
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

try:
  import pytesseract

  _HAS_OCR = True
except Exception:
  _HAS_OCR = False

try:
  from ta.momentum import RSIIndicator
  from ta.trend import EMAIndicator
  from ta.volatility import AverageTrueRange

  _HAS_TA = True
except ModuleNotFoundError:
  _HAS_TA = False

  class _EMA:

    def __init__(self, close: pd.Series, window: int = 14):
      self._s = close.ewm(span=max(1, int(window)), adjust=False).mean()

    def ema_indicator(self) -> pd.Series:
      return self._s

  class _RSI:

    def __init__(self, close: pd.Series, window: int = 14):
      delta = close.diff()
      gain = (
          delta.clip(lower=0.0)
          .ewm(alpha=1 / max(1, int(window)), adjust=False)
          .mean()
      )
      loss = (
          (-delta.clip(upper=0.0))
          .ewm(alpha=1 / max(1, int(window)), adjust=False)
          .mean()
      )
      rs = gain / loss.replace(0, np.nan)
      self._s = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    def rsi(self) -> pd.Series:
      return self._s

  class _ATR:

    def __init__(
        self,
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        window: int = 14,
    ):
      prev_close = close.shift(1)
      tr = pd.concat(
          [
              high - low,
              (high - prev_close).abs(),
              (low - prev_close).abs(),
          ],
          axis=1,
      ).max(axis=1)
      self._s = tr.ewm(alpha=1 / max(1, int(window)), adjust=False).mean()

    def average_true_range(self) -> pd.Series:
      return self._s

  EMAIndicator = _EMA
  RSIIndicator = _RSI
  AverageTrueRange = _ATR

PARIS_TZ = ZoneInfo("Europe/Paris")
FICHIER_MEMOIRE = Path(__file__).resolve().parent / "memoire_trading_auto.json"

FIGURES_CHEATSHEET_16 = [
    {
        "nom": "Ascending Triangle",
        "sens": 1,
        "famille": "Bullish Continuation",
        "regle": "Cassure résistance haute → Entry / SL sous dernier creux",
    },
    {
        "nom": "Bullish Wedge",
        "sens": 1,
        "famille": "Bullish Continuation",
        "regle": "Cassure biseau haut → Entry / SL sous creux",
    },
    {
        "nom": "Bullish Flag",
        "sens": 1,
        "famille": "Bullish Continuation",
        "regle": "Cassure canal descendant → Entry / SL sous drapeau",
    },
    {
        "nom": "Bullish Symmetrical Triangle",
        "sens": 1,
        "famille": "Bullish Continuation",
        "regle": "Cassure triangle haut → Entry / SL sous creux",
    },
    {
        "nom": "Descending Triangle",
        "sens": -1,
        "famille": "Bearish Continuation",
        "regle": "Cassure support bas → Entry / SL au-dessus sommet",
    },
    {
        "nom": "Bearish Wedge",
        "sens": -1,
        "famille": "Bearish Continuation",
        "regle": "Cassure biseau bas → Entry / SL au-dessus sommet",
    },
    {
        "nom": "Bearish Flag",
        "sens": -1,
        "famille": "Bearish Continuation",
        "regle": "Cassure canal montant → Entry / SL au-dessus drapeau",
    },
    {
        "nom": "Bearish Symmetrical Triangle",
        "sens": -1,
        "famille": "Bearish Continuation",
        "regle": "Cassure triangle bas → Entry / SL au-dessus sommet",
    },
    {
        "nom": "Double Bottom",
        "sens": 1,
        "famille": "Bullish Reversal",
        "regle": "Cassure ligne de cou (W) → Entry / SL sous 2e creux",
    },
    {
        "nom": "Triple Bottom",
        "sens": 1,
        "famille": "Bullish Reversal",
        "regle": "Cassure résistance (3 creux) → Entry / SL sous creux",
    },
    {
        "nom": "Inverted H&S",
        "sens": 1,
        "famille": "Bullish Reversal",
        "regle": "Cassure neckline épaule-tête-épaule inversée",
    },
    {
        "nom": "Falling Wedge",
        "sens": 1,
        "famille": "Bullish Reversal",
        "regle": "Cassure biseau descendant → Entry / SL sous creux",
    },
    {
        "nom": "Double Top",
        "sens": -1,
        "famille": "Bearish Reversal",
        "regle": "Cassure ligne de cou (M) → Entry / SL au-dessus 2e sommet",
    },
    {
        "nom": "Triple Top",
        "sens": -1,
        "famille": "Bearish Reversal",
        "regle": "Cassure support (3 sommets) → Entry / SL au-dessus sommet",
    },
    {
        "nom": "Head & Shoulders",
        "sens": -1,
        "famille": "Bearish Reversal",
        "regle": "Cassure neckline épaule-tête-épaule",
    },
    {
        "nom": "Rising Wedge",
        "sens": -1,
        "famille": "Bearish Reversal",
        "regle": "Cassure biseau ascendant → Entry / SL au-dessus sommet",
    },
]

CATALOGUE_FIGURES = FIGURES_CHEATSHEET_16 + [
    {"nom": "Symmetrical Triangle (Breakout)", "sens": 0, "famille": "Cassure", "regle": "Cassure directionnelle"},
    {"nom": "Rectangle (Continuation)", "sens": 0, "famille": "Range", "regle": "Cassure borne haute/basse"},
    {"nom": "Rounding Bottom (Bullish)", "sens": 1, "famille": "Retournement", "regle": "Cassure arrondi haussier"},
    {"nom": "Rounding Top (Bearish)", "sens": -1, "famille": "Retournement", "regle": "Cassure arrondi baissier"},
    {"nom": "Diamond Top (Bearish)", "sens": -1, "famille": "Retournement", "regle": "Cassure diamant bas"},
    {"nom": "Diamond Bottom (Bullish)", "sens": 1, "famille": "Retournement", "regle": "Cassure diamant haut"},
    {"nom": "Broadening Wedge (Volatile)", "sens": 0, "famille": "Volatilité", "regle": "Prudence / cassure"},
    {"nom": "Megaphone (Expanding)", "sens": 0, "famille": "Volatilité", "regle": "Prudence / cassure"},
    {"nom": "Channel (Continuation)", "sens": 0, "famille": "Canal", "regle": "Bornes de canal"},
]

st.set_page_config(
    page_title="Trading Direct H24 — BTC, Or & Pétrole",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp { background-color: #0b0f17; color: #f1f5f9; }
      section[data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1f2937; }
      .block-container { padding-top: 0.8rem; padding-bottom: 2rem; }
      .box-signal { background: #131b2e; border: 1px solid #24324d; border-radius: 14px; padding: 12px 14px; margin: 6px 0 12px 0; }
      .box-timing-go { background: rgba(16, 185, 129, 0.14); border: 1px solid #10b981; border-radius: 12px; padding: 11px 14px; margin: 8px 0 12px 0; color: #d1fae5; font-size: 0.92rem; }
      .box-timing-wait { background: rgba(245, 158, 11, 0.14); border: 1px solid #f59e0b; border-radius: 12px; padding: 11px 14px; margin: 8px 0 12px 0; color: #fef3c7; font-size: 0.92rem; }
      .box-dual { background: #10192b; border: 1px solid #2a3d5e; border-radius: 12px; padding: 10px 14px; margin: 8px 0 12px 0; font-size: 0.9rem; }
      .box-liq { background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 10px 14px; margin: 8px 0 12px 0; font-size: 0.9rem; }
      .box-closed { background: rgba(239, 68, 68, 0.14); border: 1px solid #ef4444; border-radius: 12px; padding: 10px 14px; margin: 6px 0 10px 0; color: #fca5a5; font-weight: 600; }
      .box-open { background: rgba(16, 185, 129, 0.12); border: 1px solid #10b981; border-radius: 12px; padding: 8px 14px; margin: 6px 0 10px 0; color: #6ee7b7; font-size: 0.9rem; }
      .box-chart-hdr { background: #111827; border: 1px solid #263554; border-radius: 12px; padding: 10px 14px; margin: 8px 0 6px 0; }
      .tag-up { display: inline-block; background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
      .tag-down { display: inline-block; background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
      .tag-wait { display: inline-block; background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #f59e0b; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
      .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
      .chip { background: #0b1220; border: 1px solid #263554; border-radius: 8px; padding: 6px 10px; font-size: 0.88rem; }
      .badge-vert { color: #34d399; font-weight: 700; }
      .badge-rouge { color: #f87171; font-weight: 700; }
      .table-lexique { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
      .table-lexique th, .table-lexique td { border: 1px solid #1e293b; padding: 8px 10px; text-align: left; }
      .table-lexique th { background-color: #131b2e; color: #93c5fd; }
      .table-lexique tr:nth-child(even) { background-color: #0f172a; }
    </style>
    """,
    unsafe_allow_html=True,
)


def charger_memoire_disque() -> dict:
  if FICHIER_MEMOIRE.exists():
    try:
      data = json.loads(FICHIER_MEMOIRE.read_text(encoding="utf-8"))
      if isinstance(data, dict):
        return data
    except Exception:
      pass
  return {"ajustements_auto": {}, "journal_virtuel": [], "calages_yahoo": {}}


def sauvegarder_memoire_disque() -> None:
  try:
    payload = {
        "ajustements_auto": st.session_state.get("ajustements_auto", {}),
        "journal_virtuel": st.session_state.get("journal_virtuel", [])[:60],
        "calages_yahoo": st.session_state.get("alignement_direct", {}),
    }
    FICHIER_MEMOIRE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
  except Exception:
    pass


def ajouter_entree_journal(entree: dict) -> None:
  st.session_state.journal_virtuel.insert(0, entree)
  st.session_state.journal_virtuel = st.session_state.journal_virtuel[:60]
  sauvegarder_memoire_disque()


memoire_init = charger_memoire_disque()

for cle_init, val_init in [
    ("plans_actifs", {}),
    ("dernier_df_valide", {}),
    ("zoom_pause_active", False),
    ("zoom_reset_seq", 0),
    ("nb_bougies_visibles", 120),
    ("dernier_calcul_actif", {}),
    ("trades_virtuels", {}),
    ("journal_virtuel", memoire_init.get("journal_virtuel", [])),
    ("ajustements_auto", memoire_init.get("ajustements_auto", {})),
    ("backtest_cache", {}),
    ("nonce_fetch", 0),
    ("alignement_direct", memoire_init.get("calages_yahoo", {})),
    ("dernier_alignement_log", memoire_init.get("calages_yahoo", {})),
]:
  if cle_init not in st.session_state:
    st.session_state[cle_init] = val_init


def maintenant_paris() -> datetime:
  return datetime.now(PARIS_TZ)


def heure_paris_maintenant() -> str:
  return maintenant_paris().strftime("%H:%M:%S")


def est_weekend_paris(dt_paris: datetime | None = None) -> bool:
  dt_ref = dt_paris if dt_paris is not None else maintenant_paris()
  return dt_ref.weekday() in (5, 6)


def actif_par_defaut_selon_jour(dt_paris: datetime | None = None) -> str:
  return "BTC-USD" if est_weekend_paris(dt_paris) else "GC=F"


def categorie_actif(symbole: str) -> str:
  sym = symbole.upper().strip()
  if sym.endswith("-USD") or sym.endswith("-EUR") or sym in {"BTC", "ETH", "SOL"}:
    return "crypto"
  if sym in {"GC=F", "SI=F", "GOLD", "XAUUSD", "XAUUSD=X"}:
    return "or"
  if sym in {"BZ=F", "CL=F", "BRENT", "OIL"}:
    return "petrole"
  return "crypto"


def profil_actif(symbole: str) -> dict:
  cat = categorie_actif(symbole)
  if cat == "crypto":
    return {"nom": "Bitcoin (BTC)"}
  if cat == "or":
    return {"nom": "Or (GC=F)"}
  return {"nom": "Pétrole Brent (BZ=F)"}


def statut_marche_actif(symbole: str, dt_paris: datetime) -> dict:
  cat = categorie_actif(symbole)
  jour = dt_paris.weekday()
  heure_t = dt_paris.time()
  if cat == "crypto":
    if time(0, 0) <= heure_t < time(4, 0):
      return {
          "ouvert": True,
          "label": "PRÉ-OUVERTURE BTC / CRYPTO (00:00 - 04:00)",
      }
    return {"ouvert": True, "label": "NÉGOCIATION STANDARD BTC / CRYPTO"}
  if jour in (5, 6):
    return {
        "ouvert": False,
        "label": f"FERMÉ (Week-end — {profil_actif(symbole)['nom']} coupé)",
    }
  if time(23, 0) <= heure_t or heure_t < time(0, 0):
    return {"ouvert": False, "label": "FERMÉ / PAUSE QUOTIDIENNE (23:00 - 00:00)"}
  return {"ouvert": True, "label": "OUVERT (Flux actif)"}


def formater_prix(val: float) -> str:
  if abs(val) >= 100:
    return f"{val:,.2f}"
  if abs(val) >= 1:
    return f"{val:,.4f}"
  return f"{val:.6f}"


def verifier_df_valide(df: pd.DataFrame, min_lignes: int = 20) -> bool:
  if df is None or df.empty or len(df) < min_lignes:
    return False
  if not {"Open", "High", "Low", "Close"}.issubset(set(df.columns)):
    return False
  closes = pd.to_numeric(df["Close"], errors="coerce")
  return not (closes.isna().all() or float(closes.iloc[-1]) <= 0)


def recuperer_dernier_tick_rapide(symbole: str) -> float | None:
  try:
    ticker = yf.Ticker(symbole)
    fi = getattr(ticker, "fast_info", None)
    if fi is not None:
      lp = fi.get("last_price") or fi.get("lastPrice")
      if lp is not None and float(lp) > 0:
        return float(lp)
  except Exception:
    pass
  return None


@st.cache_data(ttl=3)
def charger_donnees_brutes(
    symbole: str, periode: str, intervalle: str, nonce: int = 0
) -> pd.DataFrame:
  _ = nonce
  try:
    df_tmp = yf.download(
        symbole,
        period=periode,
        interval=intervalle,
        progress=False,
        threads=False,
        prepost=True,
    )
  except Exception:
    return pd.DataFrame()
  if df_tmp is None or df_tmp.empty:
    return pd.DataFrame()
  if isinstance(df_tmp.columns, pd.MultiIndex):
    df_tmp.columns = df_tmp.columns.get_level_values(0)
  df_tmp = df_tmp.dropna(subset=["Open", "High", "Low", "Close"]).copy()
  if df_tmp.empty:
    return pd.DataFrame()
  idx = pd.to_datetime(df_tmp.index)
  if idx.tz is None:
    idx = idx.tz_localize("UTC").tz_convert("Europe/Paris")
  else:
    idx = idx.tz_convert("Europe/Paris")
  df_tmp.index = idx.tz_localize(None)
  return df_tmp.sort_index()


def charger_donnees(
    symbole: str,
    periode: str,
    intervalle: str,
    min_lignes: int = 20,
    utiliser_tick_yf: bool = True,
) -> pd.DataFrame:
  cle_cache = f"{symbole}|{periode}|{intervalle}"
  nonce = int(st.session_state.get("nonce_fetch", 0))
  df_fresh = charger_donnees_brutes(symbole, periode, intervalle, nonce=nonce)
  if verifier_df_valide(df_fresh, min_lignes=min_lignes):
    df_out = df_fresh.copy()
    if utiliser_tick_yf:
      tick_rapide = recuperer_dernier_tick_rapide(symbole)
      if tick_rapide is not None and tick_rapide > 0:
        dernier_close = float(df_out["Close"].iloc[-1])
        if abs(tick_rapide - dernier_close) / max(dernier_close, 1e-9) < 0.015:
          idx_last = df_out.index[-1]
          df_out.loc[idx_last, "Close"] = tick_rapide
          df_out.loc[idx_last, "High"] = max(
              float(df_out.loc[idx_last, "High"]), tick_rapide
          )
          df_out.loc[idx_last, "Low"] = min(
              float(df_out.loc[idx_last, "Low"]), tick_rapide
          )
    st.session_state.dernier_df_valide[cle_cache] = df_out
    return df_out
  return st.session_state.dernier_df_valide.get(cle_cache, pd.DataFrame())


def extraire_texte_ocr(img: Image.Image) -> str:
  if not _HAS_OCR:
    return ""
  try:
    w, h = img.size
    crop_top = img.crop((0, 0, w, int(h * 0.14)))
    crop_right = img.crop((int(w * 0.84), int(h * 0.10), w, int(h * 0.90)))
    t1 = pytesseract.image_to_string(crop_top, config="--psm 6")
    t2 = pytesseract.image_to_string(crop_right, config="--psm 6")
    return f"{t1}\n{t2}"
  except Exception:
    return ""


def detecter_ut_depuis_texte(texte: str, nom_fichier: str = "") -> str | None:
  blob = f"{texte} {nom_fichier}".upper()
  if re.search(r"\b(D1|1D|DAILY|JOURNALIER)\b", blob):
    return "1d"
  if re.search(r"\b(H4|4H)\b", blob):
    return "4h"
  if re.search(r"\b(H1|1H|60M)\b", blob):
    return "1h"
  if re.search(r"\b(M15|15M)\b", blob):
    return "15m"
  if re.search(r"\b(M5|5M)\b", blob):
    return "5m"
  if re.search(r"\b(M1|1M)\b", blob):
    return "1m"
  return None


def extraire_prix_candidats_ocr(texte: str, prix_ref: float) -> list[float]:
  if not texte:
    return []
  bruts = re.findall(r"\d[\d\s,.]{2,12}\d", texte)
  vals = []
  for b in bruts:
    clean = b.replace(" ", "").replace(",", "")
    if clean.count(".") > 1:
      parts = clean.split(".")
      clean = "".join(parts[:-1]) + "." + parts[-1]
    try:
      v = float(clean)
      if v > 0:
        vals.append(v)
    except Exception:
      pass
  if prix_ref > 0:
    proches = [
        v for v in vals if abs(v - prix_ref) / max(prix_ref, 1e-9) < 0.15
    ]
    return proches[:1] if proches else []
  return vals[:1] if vals else []


def profil_schema_normalise(nom_figure: str) -> np.ndarray:
  x = np.linspace(0.0, 1.0, 36)
  if "Double Top" in nom_figure or "Triple Top" in nom_figure:
    return np.interp(
        x, [0.0, 0.25, 0.45, 0.72, 1.0], [0.3, 0.95, 0.55, 0.93, 0.15]
    )
  if "Head & Shoulders" in nom_figure or (
      "Head and Shoulders" in nom_figure and "Inverse" not in nom_figure
  ):
    return np.interp(
        x,
        [0.0, 0.2, 0.35, 0.55, 0.72, 0.85, 1.0],
        [0.2, 0.72, 0.45, 1.0, 0.45, 0.70, 0.1],
    )
  if "Rising Wedge" in nom_figure:
    return np.interp(x, [0.0, 0.35, 0.7, 1.0], [0.25, 0.78, 0.92, 0.35])
  if "Broadening Wedge" in nom_figure or "Megaphone" in nom_figure:
    return np.interp(
        x, [0.0, 0.25, 0.5, 0.75, 1.0], [0.45, 0.72, 0.35, 0.95, 0.15]
    )
  if "Double Bottom" in nom_figure or "Triple Bottom" in nom_figure:
    return np.interp(
        x, [0.0, 0.25, 0.48, 0.75, 1.0], [0.75, 0.1, 0.55, 0.12, 0.9]
    )
  if "Inverted H&S" in nom_figure or "Inverse Head and Shoulders" in nom_figure:
    return np.interp(
        x,
        [0.0, 0.2, 0.35, 0.55, 0.72, 0.85, 1.0],
        [0.8, 0.32, 0.55, 0.05, 0.55, 0.34, 0.92],
    )
  if "Rounding Bottom" in nom_figure:
    return 0.15 + 0.75 * ((x - 0.5) ** 2) * 4.0
  if "Falling Wedge" in nom_figure:
    return np.interp(x, [0.0, 0.35, 0.7, 1.0], [0.85, 0.32, 0.18, 0.88])
  if "Ascending Triangle" in nom_figure:
    return np.interp(x, [0.0, 0.3, 0.55, 0.8, 1.0], [0.2, 0.82, 0.45, 0.82, 0.98])
  if "Descending Triangle" in nom_figure:
    return np.interp(x, [0.0, 0.3, 0.55, 0.8, 1.0], [0.85, 0.22, 0.58, 0.22, 0.08])
  return np.interp(x, [0.0, 0.4, 0.65, 1.0], [0.15, 0.68, 0.52, 0.95])


def detecter_figure_cheatsheet_16(df: pd.DataFrame) -> dict:
  """Détecte les 16 figures de la fiche (1000028956.jpg) et calcule Entry / SL / TP."""
  vide = {
      "valide": False,
      "nom": "Aucune",
      "famille": "Neutre",
      "sens": 0,
      "entry_breakout": None,
      "sl_ref": None,
      "tp_proj": None,
      "resume": "16 figures : en attente",
  }
  if df is None or len(df) < 24:
    return vide

  fen = df.tail(36)
  highs = fen["High"].to_numpy(dtype=float)
  lows = fen["Low"].to_numpy(dtype=float)
  closes = fen["Close"].to_numpy(dtype=float)
  amp = max(float(np.max(highs) - np.min(lows)), 1e-9)

  h1, h2 = float(np.max(highs[:18])), float(np.max(highs[18:]))
  l1, l2 = float(np.min(lows[:18])), float(np.min(lows[18:]))
  prix = float(closes[-1])
  pente = float(closes[-1] - closes[0])

  # Bullish Reversal
  if abs(l1 - l2) / amp < 0.07 and prix > (h1 + l1) * 0.5:
    nom, famille, sens = "Double Bottom", "Bullish Reversal", 1
  elif float(np.min(lows[-6:])) >= l1 * 0.996 and prix > l2:
    nom, famille, sens = "Triple Bottom", "Bullish Reversal", 1
  elif l2 > l1 and prix > (h1 + h2) * 0.48 and pente > 0:
    nom, famille, sens = "Inverted H&S", "Bullish Reversal", 1
  elif h2 < h1 - amp * 0.05 and l2 < l1 and pente >= -amp * 0.15:
    nom, famille, sens = "Falling Wedge", "Bullish Reversal", 1
  # Bearish Reversal
  elif abs(h1 - h2) / amp < 0.07 and prix < (h1 + l1) * 0.5:
    nom, famille, sens = "Double Top", "Bearish Reversal", -1
  elif float(np.max(highs[-6:])) <= h1 * 1.004 and prix < h2:
    nom, famille, sens = "Triple Top", "Bearish Reversal", -1
  elif h2 < h1 and prix < (l1 + l2) * 0.52 and pente < 0:
    nom, famille, sens = "Head & Shoulders", "Bearish Reversal", -1
  elif h2 > h1 and l2 > l1 + amp * 0.05 and pente <= amp * 0.15:
    nom, famille, sens = "Rising Wedge", "Bearish Reversal", -1
  # Bullish Continuation
  elif abs(h1 - h2) / amp < 0.06 and l2 > l1 + amp * 0.04:
    nom, famille, sens = "Ascending Triangle", "Bullish Continuation", 1
  elif h2 < h1 and l2 > l1 and pente > 0:
    nom, famille, sens = "Bullish Symmetrical Triangle", "Bullish Continuation", 1
  elif h2 < h1 and l2 < l1 and pente > 0:
    nom, famille, sens = "Bullish Flag", "Bullish Continuation", 1
  elif h2 < h1 and l2 > l1 + amp * 0.02 and pente >= 0:
    nom, famille, sens = "Bullish Wedge", "Bullish Continuation", 1
  # Bearish Continuation
  elif abs(l1 - l2) / amp < 0.06 and h2 < h1 - amp * 0.04:
    nom, famille, sens = "Descending Triangle", "Bearish Continuation", -1
  elif h2 < h1 and l2 > l1 and pente < 0:
    nom, famille, sens = "Bearish Symmetrical Triangle", "Bearish Continuation", -1
  elif h2 > h1 and l2 > l1 and pente < 0:
    nom, famille, sens = "Bearish Flag", "Bearish Continuation", -1
  elif h2 > h1 and l2 < l1 - amp * 0.02 and pente <= 0:
    nom, famille, sens = "Bearish Wedge", "Bearish Continuation", -1
  else:
    return vide

  if sens == 1:
    sl_ref = min(l1, l2, float(np.min(lows[-5:])))
    tp_proj = prix + amp * 0.85
  else:
    sl_ref = max(h1, h2, float(np.max(highs[-5:])))
    tp_proj = max(0.0001, prix - amp * 0.85)

  return {
      "valide": True,
      "nom": nom,
      "famille": famille,
      "sens": sens,
      "entry_breakout": prix,
      "sl_ref": sl_ref,
      "tp_proj": tp_proj,
      "resume": f"{nom} ({famille})",
  }


def detecter_setup_ict_smc(df: pd.DataFrame) -> dict:
  vide = {
      "ssl_sweep": False,
      "bsl_sweep": False,
      "mss_bull": False,
      "mss_bear": False,
      "fvg": None,
      "ob": None,
      "setup_ict": "Aucun",
  }
  if df is None or len(df) < 12:
    return vide

  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  opens = df["Open"].to_numpy(dtype=float)

  prev_low = float(np.min(lows[-10:-3]))
  prev_high = float(np.max(highs[-10:-3]))
  ssl_sweep = bool(np.min(lows[-3:]) < prev_low and closes[-1] > prev_low)
  bsl_sweep = bool(np.max(highs[-3:]) > prev_high and closes[-1] < prev_high)

  mss_bull = bool(closes[-1] > prev_high)
  mss_bear = bool(closes[-1] < prev_low)

  fvg = None
  for i in range(len(df) - 2, max(1, len(df) - 18), -1):
    if lows[i] > highs[i - 2]:
      fvg = {
          "type": "BULL",
          "low": float(highs[i - 2]),
          "high": float(lows[i]),
      }
      break
    if highs[i] < lows[i - 2]:
      fvg = {
          "type": "BEAR",
          "low": float(highs[i]),
          "high": float(lows[i - 2]),
      }
      break

  ob = None
  for i in range(len(df) - 3, max(0, len(df) - 18), -1):
    if closes[i] < opens[i] and closes[i + 1] > highs[i]:
      ob = {"type": "BULL", "low": float(lows[i]), "high": float(highs[i])}
      break
    if closes[i] > opens[i] and closes[i + 1] < lows[i]:
      ob = {"type": "BEAR", "low": float(lows[i]), "high": float(highs[i])}
      break

  if ssl_sweep and (mss_bull or fvg is not None):
    setup_ict = "ICT Bullish (SSL Sweep + MSS/FVG)"
  elif bsl_sweep and (mss_bear or fvg is not None):
    setup_ict = "ICT Bearish (BSL Sweep + MSS/FVG)"
  elif fvg is not None:
    setup_ict = f"FVG {fvg['type']}"
  else:
    setup_ict = "Neutre"

  return {
      "ssl_sweep": ssl_sweep,
      "bsl_sweep": bsl_sweep,
      "mss_bull": mss_bull,
      "mss_bear": mss_bear,
      "fvg": fvg,
      "ob": ob,
      "setup_ict": setup_ict,
  }


def analyser_concepts_smc_video(df: pd.DataFrame) -> dict:
  """Applique les 4 concepts SMC : FVG, Liquidity Sweep, BOS/CHoCH, Order Block."""
  vide = {
      "valide": False,
      "sens": 0,
      "fvg_zone": None,
      "sweep_type": None,
      "structure_evt": "Neutre",
      "ob_zone": None,
      "reversal_ok": False,
      "resume": "SMC vidéo indisponible",
  }
  if df is None or len(df) < 16:
    return vide

  opens = df["Open"].to_numpy(dtype=float)
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  corps = np.abs(closes - opens)

  fvg_zone = None
  for i in range(len(df) - 1, max(2, len(df) - 14), -1):
    if lows[i] > highs[i - 2]:
      fvg_zone = {"sens": 1, "low": float(highs[i - 2]), "high": float(lows[i])}
      break
    if highs[i] < lows[i - 2]:
      fvg_zone = {"sens": -1, "low": float(highs[i]), "high": float(lows[i - 2])}
      break

  ref_high = float(np.max(highs[-14:-3]))
  ref_low = float(np.min(lows[-14:-3]))
  tol_h = max(abs(ref_high) * 0.0012, 1e-6)
  tol_l = max(abs(ref_low) * 0.0012, 1e-6)
  sweep_type = None
  if np.max(highs[-3:]) > ref_high + tol_h * 0.3 and closes[-1] < ref_high:
    sweep_type = "BSL_SWEEP"
  elif np.min(lows[-3:]) < ref_low - tol_l * 0.3 and closes[-1] > ref_low:
    sweep_type = "SSL_SWEEP"

  prev_high = float(np.max(highs[-12:-2]))
  prev_low = float(np.min(lows[-12:-2]))
  if closes[-1] > prev_high:
    structure_evt = "BOS_BULL"
  elif closes[-1] < prev_low:
    structure_evt = "BOS_BEAR"
  elif sweep_type == "SSL_SWEEP" and closes[-1] > closes[-2]:
    structure_evt = "CHoCH_BULL"
  elif sweep_type == "BSL_SWEEP" and closes[-1] < closes[-2]:
    structure_evt = "CHoCH_BEAR"
  else:
    structure_evt = "Neutre"

  ob_zone = None
  for i in range(len(df) - 3, max(2, len(df) - 18), -1):
    impulsion_h = float(np.max(highs[i + 1 : min(len(df), i + 5)])) - float(
        lows[i]
    )
    if (
        closes[i] < opens[i]
        and corps[i] >= float(np.median(corps[max(0, i - 4) : i])) * 0.85
        and impulsion_h > corps[i] * 1.4
    ):
      ob_zone = {"sens": 1, "low": float(lows[i]), "high": float(highs[i])}
      break
    impulsion_b = float(highs[i]) - float(
        np.min(lows[i + 1 : min(len(df), i + 5)])
    )
    if (
        closes[i] > opens[i]
        and corps[i] >= float(np.median(corps[max(0, i - 4) : i])) * 0.85
        and impulsion_b > corps[i] * 1.4
    ):
      ob_zone = {"sens": -1, "low": float(lows[i]), "high": float(highs[i])}
      break

  prix = float(closes[-1])
  rev_bull = bool(closes[-1] > opens[-1] and closes[-1] >= closes[-2])
  rev_bear = bool(closes[-1] < opens[-1] and closes[-1] <= closes[-2])

  score_h = (
      (1 if sweep_type == "SSL_SWEEP" else 0)
      + (1 if structure_evt in ("BOS_BULL", "CHoCH_BULL") else 0)
      + (
          1
          if (
              fvg_zone
              and fvg_zone["sens"] == 1
              and prix <= fvg_zone["high"] * 1.003
          )
          else 0
      )
      + (
          1
          if (ob_zone and ob_zone["sens"] == 1 and prix <= ob_zone["high"] * 1.004)
          else 0
      )
      + (1 if rev_bull else 0)
  )
  score_b = (
      (1 if sweep_type == "BSL_SWEEP" else 0)
      + (1 if structure_evt in ("BOS_BEAR", "CHoCH_BEAR") else 0)
      + (
          1
          if (
              fvg_zone
              and fvg_zone["sens"] == -1
              and prix >= fvg_zone["low"] * 0.997
          )
          else 0
      )
      + (
          1
          if (ob_zone and ob_zone["sens"] == -1 and prix >= ob_zone["low"] * 0.996)
          else 0
      )
      + (1 if rev_bear else 0)
  )

  if score_h >= 2 and score_h > score_b:
    return {
        "valide": True,
        "sens": 1,
        "fvg_zone": fvg_zone,
        "sweep_type": sweep_type,
        "structure_evt": structure_evt,
        "ob_zone": ob_zone,
        "reversal_ok": rev_bull,
        "resume": f"SMC Haussier ({structure_evt} / {sweep_type or 'OB+FVG'})",
    }
  if score_b >= 2 and score_b > score_h:
    return {
        "valide": True,
        "sens": -1,
        "fvg_zone": fvg_zone,
        "sweep_type": sweep_type,
        "structure_evt": structure_evt,
        "ob_zone": ob_zone,
        "reversal_ok": rev_bear,
        "resume": f"SMC Baissier ({structure_evt} / {sweep_type or 'OB+FVG'})",
    }

  return {
      **vide,
      "fvg_zone": fvg_zone,
      "sweep_type": sweep_type,
      "structure_evt": structure_evt,
      "ob_zone": ob_zone,
      "resume": f"SMC neutre ({structure_evt})",
  }


def analyser_setup_3_bougies(df: pd.DataFrame) -> dict:
  vide = {
      "valide": False,
      "sens": 0,
      "niveau_cle": None,
      "stop_meche": None,
      "objectif_2r": None,
      "points": [],
      "resume": "3 bougies indisponibles",
  }
  if df is None or len(df) < 10:
    return vide

  opens = df["Open"].to_numpy(dtype=float)
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  idx = df.index

  creux_ref = float(np.min(lows[-9:-3]))
  b1_low, b2_low, b3_low = float(lows[-3]), float(lows[-2]), float(lows[-1])
  b2_close, b3_close = float(closes[-2]), float(closes[-1])
  b2_open, b3_open = float(opens[-2]), float(opens[-1])
  b2_high = float(highs[-2])

  if (
      b1_low < creux_ref
      and b2_close > creux_ref
      and b3_close > b3_open
      and b3_close > b2_high
  ):
    stop_m = min(b1_low, b2_low, b3_low)
    risque = max(b3_close - stop_m, 1e-9)
    obj_2r = b3_close + 2.0 * risque
    return {
        "valide": True,
        "sens": 1,
        "niveau_cle": creux_ref,
        "stop_meche": stop_m,
        "objectif_2r": obj_2r,
        "points": [
            {"x": idx[-3], "y": b1_low, "label": "1"},
            {"x": idx[-2], "y": b2_low, "label": "2"},
            {"x": idx[-1], "y": b3_close, "label": "3"},
        ],
        "resume": "3 bougies haussier (2.0R)",
    }

  sommet_ref = float(np.max(highs[-9:-3]))
  b1_high, b2_high, b3_high = (
      float(highs[-3]),
      float(highs[-2]),
      float(highs[-1]),
  )
  b2_low = float(lows[-2])

  if (
      b1_high > sommet_ref
      and b2_close < sommet_ref
      and b3_close < b3_open
      and b3_close < b2_low
  ):
    stop_m = max(b1_high, b2_high, b3_high)
    risque = max(stop_m - b3_close, 1e-9)
    obj_2r = max(0.0001, b3_close - 2.0 * risque)
    return {
        "valide": True,
        "sens": -1,
        "niveau_cle": sommet_ref,
        "stop_meche": stop_m,
        "objectif_2r": obj_2r,
        "points": [
            {"x": idx[-3], "y": b1_high, "label": "1"},
            {"x": idx[-2], "y": b2_high, "label": "2"},
            {"x": idx[-1], "y": b3_close, "label": "3"},
        ],
        "resume": "3 bougies baissier (2.0R)",
    }

  return vide


def analyser_piege_choch_bos(df: pd.DataFrame) -> dict:
  vide = {
      "valide": False,
      "sens": 0,
      "liq_zone": None,
      "zone_protegee": None,
      "sweep_piege": False,
      "resume": "Piège CHoCH/BOS indisponible",
  }
  if df is None or len(df) < 18:
    return vide

  fen = df.tail(50)
  highs = fen["High"].to_numpy(dtype=float)
  lows = fen["Low"].to_numpy(dtype=float)
  closes = fen["Close"].to_numpy(dtype=float)

  sw_h = [
      (i, float(highs[i]))
      for i in range(1, len(fen) - 1)
      if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]
  ]
  sw_l = [
      (i, float(lows[i]))
      for i in range(1, len(fen) - 1)
      if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]
  ]
  if len(sw_h) < 2 or len(sw_l) < 2:
    return vide

  last_h_idx, last_h = sw_h[-1]
  prev_h = sw_h[-2][1]
  last_l_idx, last_l = sw_l[-1]
  prev_l = sw_l[-2][1]
  prix_act = float(closes[-1])

  if prix_act < prev_l and last_h >= prev_h * 0.998:
    liq_low = min(last_h, prev_h)
    liq_high = max(last_h, prev_h)
    prot_high = float(np.max(highs[max(0, last_h_idx - 3) : len(fen)]))
    prot_low = max(liq_high, prot_high - abs(prot_high - liq_high) * 0.35)
    sweep_piege = bool(np.max(highs[-3:]) > liq_high and prix_act < prot_high)
    return {
        "valide": True,
        "sens": -1,
        "liq_zone": {"low": liq_low, "high": liq_high},
        "zone_protegee": {
            "low": min(liq_high, prot_low),
            "high": max(liq_high, prot_high),
        },
        "sweep_piege": sweep_piege,
        "resume": (
            "Piège baissier : sweep liq $$$ → vente sommet protégé"
            if sweep_piege
            else "Piège baissier : attendre sweep liq $$$"
        ),
    }

  if prix_act > prev_h and last_l <= prev_l * 1.002:
    liq_high = max(last_l, prev_l)
    liq_low = min(last_l, prev_l)
    prot_low = float(np.min(lows[max(0, last_l_idx - 3) : len(fen)]))
    prot_high = min(liq_low, prot_low + abs(liq_low - prot_low) * 0.35)
    sweep_piege = bool(np.min(lows[-3:]) < liq_low and prix_act > prot_low)
    return {
        "valide": True,
        "sens": 1,
        "liq_zone": {"low": liq_low, "high": liq_high},
        "zone_protegee": {
            "low": min(prot_low, liq_low),
            "high": max(prot_low, liq_low),
        },
        "sweep_piege": sweep_piege,
        "resume": (
            "Piège haussier : sweep liq $$$ → achat creux protégé"
            if sweep_piege
            else "Piège haussier : attendre sweep liq $$$"
        ),
    }

  return vide


def analyser_trendline_regles(df: pd.DataFrame) -> dict:
  vide = {
      "valide": False,
      "sens": 0,
      "touches": 0,
      "rejet_3e": False,
      "cassure_corps": False,
      "wick_poke": False,
      "coupe_corps": False,
      "x": [],
      "y": [],
      "resume": "Trendline indisponible",
  }
  if df is None or len(df) < 20:
    return vide

  fen = df.tail(45).copy()
  highs = fen["High"].to_numpy(dtype=float)
  lows = fen["Low"].to_numpy(dtype=float)
  opens = fen["Open"].to_numpy(dtype=float)
  closes = fen["Close"].to_numpy(dtype=float)
  idx = fen.index

  sw_lows = [
      i
      for i in range(1, len(fen) - 1)
      if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]
  ]
  sw_highs = [
      i
      for i in range(1, len(fen) - 1)
      if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]
  ]

  def _evaluer_ligne(points_idx: list[int], est_hausse: bool) -> dict:
    if len(points_idx) < 2:
      return {**vide, "sens": 1 if est_hausse else -1}
    i1, i2 = points_idx[-2], points_idx[-1]
    if i2 == i1:
      return {**vide, "sens": 1 if est_hausse else -1}
    y1 = float(lows[i1] if est_hausse else highs[i1])
    y2 = float(lows[i2] if est_hausse else highs[i2])
    pente = (y2 - y1) / float(i2 - i1)
    xs = np.arange(len(fen), dtype=float)
    ligne = y1 + pente * (xs - i1)

    amp = max(float(np.max(highs) - np.min(lows)), 1e-9)
    tol = max(amp * 0.015, abs(closes[-1]) * 0.0008)

    if est_hausse:
      touches = int(np.sum(np.abs(lows[:-1] - ligne[:-1]) <= tol))
      coupe_corps = bool(
          np.any(np.minimum(opens[:-1], closes[:-1]) < ligne[:-1] - tol * 0.5)
      )
      body_last = min(opens[-1], closes[-1])
      cassure_corps = bool(body_last < ligne[-1] - tol * 0.5)
      wick_poke = bool(
          (not cassure_corps)
          and (lows[-1] < ligne[-1] - tol * 0.5)
          and (closes[-1] >= ligne[-1] - tol * 0.5)
      )
      corps = max(abs(closes[-1] - opens[-1]), 1e-9)
      meche_basse = min(opens[-1], closes[-1]) - lows[-1]
      rejet_3e = bool(
          (abs(lows[-1] - ligne[-1]) <= tol * 1.6 or wick_poke)
          and meche_basse >= corps * 1.3
          and closes[-1] >= opens[-1]
      )
    else:
      touches = int(np.sum(np.abs(highs[:-1] - ligne[:-1]) <= tol))
      coupe_corps = bool(
          np.any(np.maximum(opens[:-1], closes[:-1]) > ligne[:-1] + tol * 0.5)
      )
      body_last = max(opens[-1], closes[-1])
      cassure_corps = bool(body_last > ligne[-1] + tol * 0.5)
      wick_poke = bool(
          (not cassure_corps)
          and (highs[-1] > ligne[-1] + tol * 0.5)
          and (closes[-1] <= ligne[-1] + tol * 0.5)
      )
      corps = max(abs(closes[-1] - opens[-1]), 1e-9)
      meche_haute = highs[-1] - max(opens[-1], closes[-1])
      rejet_3e = bool(
          (abs(highs[-1] - ligne[-1]) <= tol * 1.6 or wick_poke)
          and meche_haute >= corps * 1.3
          and closes[-1] <= opens[-1]
      )

    valide = (touches >= 3) and (not coupe_corps)
    if cassure_corps:
      etat = "Cassure corps confirmée"
    elif wick_poke:
      etat = "Wick poke (pas de cassure)"
    elif rejet_3e and touches >= 3:
      etat = "Rejet 3e touche validé"
    elif touches == 2:
      etat = "2 touches (en attente 3e)"
    else:
      etat = f"{touches} touche(s)"

    return {
        "valide": valide,
        "sens": 1 if est_hausse else -1,
        "touches": touches,
        "rejet_3e": rejet_3e,
        "cassure_corps": cassure_corps,
        "wick_poke": wick_poke,
        "coupe_corps": coupe_corps,
        "x": list(idx),
        "y": [float(v) for v in ligne],
        "resume": f"{'Hausse' if est_hausse else 'Baisse'} — {etat}",
    }

  res_h = _evaluer_ligne(sw_lows, True)
  res_b = _evaluer_ligne(sw_highs, False)
  if res_h["touches"] >= res_b["touches"]:
    return res_h
  return res_b


def _dessiner_fleche(
    draw, x0: int, y0: int, x1: int, y1: int, color: tuple, width: int = 5
) -> None:
  draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
  angle = math.atan2(y1 - y0, x1 - x0)
  head_len = max(16, width * 3)
  for side in (-1, 1):
    hx = int(x1 - head_len * math.cos(angle + side * 0.48))
    hy = int(y1 - head_len * math.sin(angle + side * 0.48))
    draw.line([(x1, y1), (hx, hy)], fill=color, width=width)


def _clamp_y(y: int, h: int, margin_top: int, margin_bot: int = 24) -> int:
  return max(margin_top, min(h - margin_bot, int(y)))


def trancher_verdict_unique(
    cible: dict, spread_val: float = 0.0, mode_actif: bool = False
) -> dict:
  est_hausse = bool(cible["est_hausse"])
  sens_txt = "ACHETER" if est_hausse else "VENDRE"
  sv = cible.get("suivi_virtuel", {})
  statut_sv = str(sv.get("statut", ""))
  t_info = cible.get("timing_info", {})

  if cible.get("invalidation_touchee") or "PERDU" in statut_sv:
    return {
        "verdict": "PERDU / STOP",
        "short": "PERDU",
        "couleur": "#ef4444",
        "symbole_pt": "x",
        "raison": "Stop touché ou plan clôturé en perte",
    }
  if cible.get("tp3_franchi") or "GAGNÉ" in statut_sv:
    return {
        "verdict": "GAGNÉ (TP3 ✓)",
        "short": "GAGNÉ",
        "couleur": "#10b981",
        "symbole_pt": "star",
        "raison": "Objectif TP3 atteint",
    }

  gain_brut = abs(float(cible["tp1"]) - float(cible["entree"]))
  spread_ok = (
      (gain_brut > float(spread_val) * 0.4)
      if (mode_actif and spread_val > 0)
      else (gain_brut > float(spread_val) * 1.2 if spread_val > 0 else True)
  )
  aligne_1d = (
      True
      if mode_actif
      else (cible.get("alignement_txt") != "CONTRE-SENS (1j)")
  )
  timing_ok = bool(
      t_info.get("bon_moment")
      or (mode_actif and cible.get("signal_valide_prix", True))
  )

  if (
      cible.get("signal_confirme")
      and timing_ok
      and spread_ok
      and (aligne_1d or cible.get("liq", {}).get("retournement_rapide"))
  ):
    return {
        "verdict": sens_txt,
        "short": sens_txt,
        "couleur": "#10b981" if est_hausse else "#ef4444",
        "symbole_pt": "triangle-up" if est_hausse else "triangle-down",
        "raison": (
            "Mode actif : setup 16 figures / SMC / 3B détecté"
            if mode_actif
            else "Sens, timing, spread et structure alignés"
        ),
    }

  raisons = []
  if not cible.get("signal_confirme"):
    raisons.append("confirmation 16 figures / 3B / SMC / piège / trendline absente")
  if not timing_ok:
    raisons.append("timing non prêt")
  if not spread_ok:
    raisons.append("TP1 trop proche du spread")
  if not aligne_1d:
    raisons.append("conflit avec le 1d")

  return {
      "verdict": "ATTENDRE",
      "short": "ATTENDRE",
      "couleur": "#f59e0b",
      "symbole_pt": "diamond",
      "raison": " + ".join(raisons) if raisons else "pas d'avantage clair",
  }


def annoter_capture_xtb(
    img: Image.Image,
    biais: int,
    plan_visuel: dict | None = None,
) -> Image.Image:
  canvas = img.copy().convert("RGBA")
  w, h = canvas.size
  overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  draw = ImageDraw.Draw(overlay)

  verdict_fr = (
      plan_visuel.get("verdict_fr")
      if plan_visuel and plan_visuel.get("verdict_fr")
      else (
          "ACHETER" if biais == 1 else ("VENDRE" if biais == -1 else "ATTENDRE")
      )
  )
  verdict_short = (
      plan_visuel.get("verdict_short")
      if plan_visuel and plan_visuel.get("verdict_short")
      else (
          "ACHETER" if biais == 1 else ("VENDRE" if biais == -1 else "ATTENDRE")
      )
  )

  if verdict_short in ("ACHETER", "GAGNÉ"):
    col_main = (16, 185, 129, 240)
    col_zone = (16, 185, 129, 42)
  elif verdict_short in ("VENDRE", "PERDU"):
    col_main = (239, 68, 68, 240)
    col_zone = (239, 68, 68, 42)
  else:
    col_main = (245, 158, 11, 240)
    col_zone = (245, 158, 11, 38)
  sens_txt = f"VERDICT : {verdict_fr}"

  box_h = max(56, min(88, int(h * 0.12)))
  y_top_band = 8
  y_bot_band = y_top_band + box_h

  x_start = max(12, int(w * 0.50))
  x_end = max(x_start + 40, min(w - 28, int(w * 0.84)))
  x_right = min(w - 14, int(w * 0.94))

  y_zone_top = _clamp_y(int(h * 0.16), h, y_bot_band + 6)
  y_zone_bot = _clamp_y(int(h * 0.88), h, y_zone_top + 60, margin_bot=14)

  draw.rectangle(
      [x_start, y_zone_top, x_right, y_zone_bot],
      fill=col_zone,
      outline=col_main,
      width=2,
  )

  if verdict_short == "VENDRE":
    y_sl = _clamp_y(int(h * 0.24), h, y_zone_top + 10)
    y_entry = _clamp_y(int(h * 0.42), h, y_zone_top + 10)
    y_tp1 = _clamp_y(int(h * 0.58), h, y_zone_top + 10)
    y_tp2 = _clamp_y(int(h * 0.72), h, y_zone_top + 10)
    y_tp3 = _clamp_y(int(h * 0.85), h, y_zone_top + 10)
  else:
    y_tp3 = _clamp_y(int(h * 0.22), h, y_zone_top + 10)
    y_tp2 = _clamp_y(int(h * 0.34), h, y_zone_top + 10)
    y_tp1 = _clamp_y(int(h * 0.46), h, y_zone_top + 10)
    y_entry = _clamp_y(int(h * 0.62), h, y_zone_top + 10)
    y_sl = _clamp_y(int(h * 0.82), h, y_zone_top + 10)

  niveaux_dessin = [
      ("TP3", y_tp3, (16, 185, 129, 245), "tp3"),
      ("TP2", y_tp2, (52, 211, 153, 235), "tp2"),
      ("TP1", y_tp1, (110, 231, 183, 235), "tp1"),
      ("ENTRÉE", y_entry, (96, 165, 250, 245), "entree"),
      ("SL", y_sl, (248, 113, 113, 245), "stop"),
  ]

  font = ImageFont.load_default()
  for label, y_pos, col_lvl, cle_val in niveaux_dessin:
    if label in ("TP2", "TP3"):
      for x_seg in range(x_start, x_right, 16):
        draw.line(
            [(x_seg, y_pos), (min(x_right, x_seg + 9), y_pos)],
            fill=col_lvl,
            width=2,
        )
    else:
      draw.line([(x_start, y_pos), (x_right, y_pos)], fill=col_lvl, width=2)

    val_txt = (
        f" {formater_prix(plan_visuel[cle_val])}"
        if plan_visuel and cle_val in plan_visuel
        else ""
    )
    txt_lvl = f"{label}{val_txt}"
    tag_w = min(x_right - x_start - 8, max(88, len(txt_lvl) * 6 + 14))
    tag_x0 = x_start + 4
    tag_x1 = tag_x0 + tag_w
    tag_y0 = _clamp_y(y_pos - 18, h, y_zone_top + 2, margin_bot=22)
    tag_y1 = min(h - 6, tag_y0 + 15)
    draw.rectangle(
        [tag_x0, tag_y0, tag_x1, tag_y1],
        fill=(11, 15, 23, 225),
        outline=col_lvl,
        width=1,
    )
    draw.text((tag_x0 + 5, tag_y0 + 2), txt_lvl[:26], fill=col_lvl, font=font)

  fig_nom = (
      plan_visuel.get("figure_nom")
      if plan_visuel and plan_visuel.get("figure_nom")
      else "Structure libre"
  )
  schema_valide = (
      bool(plan_visuel.get("schema_valide", False)) if plan_visuel else False
  )
  afficher_sous_seuil = (
      bool(plan_visuel.get("afficher_sous_seuil", False))
      if plan_visuel
      else False
  )
  tracer_schema_photo = (schema_valide or afficher_sous_seuil) and (
      fig_nom != "Structure libre"
  )
  if tracer_schema_photo:
    prof = profil_schema_normalise(fig_nom)
    gx0, gx1 = x_start + 12, min(x_right - 12, x_start + 190)
    gy0, gy1 = y_zone_top + 10, min(y_zone_bot - 10, y_zone_top + 78)
    if gx1 - gx0 > 30 and gy1 - gy0 > 20:
      alpha_col = 255 if schema_valide else 160
      draw.rectangle(
          [gx0 - 4, gy0 - 14, gx1 + 4, gy1 + 4],
          fill=(11, 15, 23, 210),
          outline=(250, 204, 21, 220),
          width=1,
      )
      suffix_s = "" if schema_valide else " (approx.)"
      draw.text(
          (gx0, gy0 - 12),
          f"Schéma: {fig_nom[:16]}{suffix_s}",
          fill=(250, 204, 21, alpha_col),
          font=font,
      )
      pts = [
          (
              gx0 + int((k / max(1, len(prof) - 1)) * (gx1 - gx0)),
              gy1 - int(val_p * (gy1 - gy0)),
          )
          for k, val_p in enumerate(prof)
      ]
      draw.line(pts, fill=(250, 204, 21, alpha_col), width=2)

  x_mid = int((x_start + x_end) * 0.5)
  arrow_w = max(3, min(6, int(min(w, h) * 0.005)))
  if verdict_short in ("ACHETER", "VENDRE"):
    y_cible_fleche = y_tp3 if verdict_short == "ACHETER" else y_tp1
    y_mid = int((y_entry + y_cible_fleche) * 0.5)
    draw.line(
        [(x_start, y_entry), (x_mid, y_mid)], fill=col_main, width=arrow_w
    )
    _dessiner_fleche(
        draw, x_mid, y_mid, x_end, y_cible_fleche, col_main, width=arrow_w
    )

  draw.rectangle(
      [10, y_top_band, w - 10, y_bot_band],
      fill=(11, 15, 23, 235),
      outline=col_main,
      width=2,
  )

  if plan_visuel:
    ut_txt = plan_visuel.get("ut_label", "")
    raison_txt = plan_visuel.get("verdict_raison", "")
    ligne1 = (
        f"{sens_txt} [{ut_txt}] | {raison_txt} | Figure: {fig_nom} | Prix"
        f" {formater_prix(plan_visuel['prix'])}"
    )
    ligne2 = (
        f"Entrée {formater_prix(plan_visuel['entree'])} | SL"
        f" {formater_prix(plan_visuel['stop'])} | TP1"
        f" {formater_prix(plan_visuel['tp1'])} -> TP2"
        f" {formater_prix(plan_visuel['tp2'])} -> TP3"
        f" {formater_prix(plan_visuel['tp3'])}"
    )
  else:
    ligne1 = f"{sens_txt} (repère marché)"
    ligne2 = "Niveaux : ENTRÉE, SL, TP1, TP2, TP3"

  draw.text(
      (20, y_top_band + 8), ligne1[:118], fill=(241, 245, 249, 255), font=font
  )
  draw.text(
      (20, y_top_band + 28), ligne2[:118], fill=(148, 163, 184, 255), font=font
  )

  return Image.alpha_composite(canvas, overlay).convert("RGB")


def analyser_capture_locale(
    fichier_img,
    plan_visuel: dict | None = None,
    prix_ref: float = 0.0,
) -> dict | None:
  if fichier_img is None:
    return None
  nom_fich = getattr(fichier_img, "name", "")
  try:
    fichier_img.seek(0)
    raw = fichier_img.read()
    empreinte = hashlib.sha256(raw).hexdigest()[:16]
    fichier_img.seek(0)
    img = Image.open(fichier_img).convert("RGB")

    texte_ocr = extraire_texte_ocr(img)
    ut_detectee = detecter_ut_depuis_texte(texte_ocr, nom_fich)
    prix_ocr_list = extraire_prix_candidats_ocr(texte_ocr, prix_ref)
    prix_ocr = prix_ocr_list[0] if prix_ocr_list else None

    v_short = (
        plan_visuel.get("verdict_short", "ATTENDRE")
        if plan_visuel is not None
        else "ATTENDRE"
    )
    biais_visuel = (
        1
        if v_short in ("ACHETER", "GAGNÉ")
        else (-1 if v_short in ("VENDRE", "PERDU") else 0)
    )

    img_annotee = annoter_capture_xtb(img, biais_visuel, plan_visuel)
    return {
        "empreinte": empreinte,
        "nom": nom_fich,
        "biais": biais_visuel,
        "resume": f"Verdict unifié : {v_short}",
        "ut_detectee": ut_detectee,
        "prix_ocr": prix_ocr,
        "image_annotee": img_annotee,
    }
  except Exception:
    return {
        "empreinte": nom_fich,
        "nom": nom_fich,
        "biais": 0,
        "resume": "Repère OCR indisponible",
        "ut_detectee": None,
        "prix_ocr": None,
        "image_annotee": None,
    }


def detecter_figure_chartiste(df: pd.DataFrame, seuil_pct: int = 75) -> dict:
  if df is None or len(df) < 25:
    return {
        "nom": "Structure libre",
        "candidat": "Structure libre",
        "sens": 0,
        "score": 50,
        "valide": False,
        "texte": "Structure libre (50%)",
    }
  cs = detecter_figure_cheatsheet_16(df)
  if cs["valide"]:
    return {
        "nom": cs["nom"],
        "candidat": cs["nom"],
        "sens": cs["sens"],
        "score": 83,
        "valide": 83 >= int(seuil_pct),
        "texte": f"{cs['nom']} ({cs['famille']} — 83%)",
    }
  return {
      "nom": "Structure libre",
      "candidat": "Structure libre",
      "sens": 0,
      "score": 60,
      "valide": False,
      "texte": f"Structure libre (60% < {seuil_pct}%)",
  }


def obtenir_ajustement_auto(cle_mem: str) -> dict:
  if cle_mem not in st.session_state.ajustements_auto:
    st.session_state.ajustements_auto[cle_mem] = {
        "mult_stop_bonus": 0.0,
        "mult_tp1_bonus": 0.0,
        "wins": 0,
        "losses": 0,
        "bt_essais": 0,
        "bt_tp1_pct": 0.0,
        "bt_stop_pct": 0.0,
    }
  return st.session_state.ajustements_auto[cle_mem]


def executer_essais_historiques(
    cle_mem: str, df_graph: pd.DataFrame, mult_stop_base: float
) -> dict:
  if df_graph is None or len(df_graph) < 25:
    return {"essais": 0, "tp1_pct": 0.0, "stop_pct": 0.0, "marqueurs": []}
  cle_bt = (
      f"{cle_mem}|{len(df_graph)}|{str(df_graph.index[-1])}"
      f"|{round(float(df_graph['Close'].iloc[-1]), 2)}"
  )
  if cle_bt in st.session_state.backtest_cache:
    return st.session_state.backtest_cache[cle_bt]
  opens = df_graph["Open"].to_numpy(dtype=float)
  highs = df_graph["High"].to_numpy(dtype=float)
  lows = df_graph["Low"].to_numpy(dtype=float)
  closes = df_graph["Close"].to_numpy(dtype=float)
  idx_arr = df_graph.index
  aj = obtenir_ajustement_auto(cle_mem)
  mult_tp1_courant = float(
      np.clip(1.0 + float(aj.get("mult_tp1_bonus", 0.0)), 0.55, 1.35)
  )
  atr_s = AverageTrueRange(
      high=df_graph["High"],
      low=df_graph["Low"],
      close=df_graph["Close"],
      window=min(14, len(df_graph)),
  ).average_true_range()
  essais = tp1_ok_cnt = stop_ok_cnt = 0
  marqueurs = []
  debut = max(14, len(df_graph) - 90)
  for i in range(debut, len(df_graph) - 6):
    atr_i = (
        float(atr_s.iloc[i])
        if pd.notna(atr_s.iloc[i]) and atr_s.iloc[i] > 0
        else closes[i] * 0.01
    )
    hausse_i = bool(closes[i] >= opens[i])
    entree_i = float(closes[i])
    stop_dist = max(atr_i * mult_stop_base, entree_i * 0.0025)
    if hausse_i:
      haut_c = max(
          float(np.max(highs[max(0, i - 2) : i + 2])),
          entree_i + max(atr_i * 0.65, entree_i * 0.0025),
      )
      tp1_i = entree_i + (haut_c - entree_i) * mult_tp1_courant
      stop_i = max(0.0001, entree_i - stop_dist)
    else:
      bas_c = min(
          float(np.min(lows[max(0, i - 2) : i + 2])),
          entree_i - max(atr_i * 0.65, entree_i * 0.0025),
      )
      tp1_i = max(0.0001, entree_i - (entree_i - bas_c) * mult_tp1_courant)
      stop_i = entree_i + stop_dist
    essais += 1
    issue = "EN COURS"
    sortie_x = idx_arr[min(len(df_graph) - 1, i + 1)]
    sortie_y = entree_i
    for j in range(i + 1, min(len(df_graph), i + 7)):
      sortie_x = idx_arr[j]
      if hausse_i:
        if highs[j] >= tp1_i:
          tp1_ok_cnt += 1
          issue = "GAGNÉ"
          sortie_y = tp1_i
          break
        if lows[j] <= stop_i:
          stop_ok_cnt += 1
          issue = "PERDU"
          sortie_y = stop_i
          break
      else:
        if lows[j] <= tp1_i:
          tp1_ok_cnt += 1
          issue = "GAGNÉ"
          sortie_y = tp1_i
          break
        if highs[j] >= stop_i:
          stop_ok_cnt += 1
          issue = "PERDU"
          sortie_y = stop_i
          break
    if issue != "EN COURS":
      marqueurs.append({
          "x": idx_arr[i],
          "y": entree_i,
          "sortie_x": sortie_x,
          "sortie_y": sortie_y,
          "issue": issue,
      })
  tp1_pct = round((tp1_ok_cnt / essais) * 100.0, 1) if essais > 0 else 0.0
  stop_pct = round((stop_ok_cnt / essais) * 100.0, 1) if essais > 0 else 0.0
  aj["bt_essais"] = essais
  aj["bt_tp1_pct"] = tp1_pct
  aj["bt_stop_pct"] = stop_pct
  sauvegarder_memoire_disque()
  res = {
      "essais": essais,
      "tp1_pct": tp1_pct,
      "stop_pct": stop_pct,
      "marqueurs": marqueurs[-14:],
  }
  st.session_state.backtest_cache[cle_bt] = res
  return res


def calculer_vwap_serie(df: pd.DataFrame, fenetre: int = 24) -> pd.Series:
  tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
  return tp.rolling(window=min(fenetre, len(df)), min_periods=1).mean()


def calculer_zone_fib_equilibre(df: pd.DataFrame, prix_act: float) -> dict:
  if df is None or len(df) < 10:
    return {
        "eq_50": prix_act,
        "fib_618": prix_act * 0.995,
        "ote_low": prix_act * 0.99,
        "ote_high": prix_act * 0.996,
    }
  fen = df.tail(min(len(df), 60))
  swing_low, swing_high = float(fen["Low"].min()), float(fen["High"].max())
  amp = max(swing_high - swing_low, 1e-9)
  return {
      "eq_50": swing_low + 0.50 * amp,
      "fib_618": swing_high - 0.618 * amp,
      "ote_low": swing_high - 0.786 * amp,
      "ote_high": swing_high - 0.618 * amp,
  }


def analyser_structure_smc(df: pd.DataFrame) -> dict:
  highs, lows = (
      df["High"].to_numpy(dtype=float),
      df["Low"].to_numpy(dtype=float),
  )
  n = len(df)
  pics_idx = [
      i
      for i in range(max(1, n - 50), n - 1)
      if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]
  ]
  creux_idx = [
      i
      for i in range(max(1, n - 50), n - 1)
      if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]
  ]
  structure_label = "Range (sommets/creux égaux)"
  biais_structure = None
  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    h_prev, h_last = float(highs[pics_idx[-2]]), float(highs[pics_idx[-1]])
    l_prev, l_last = float(lows[creux_idx[-2]]), float(lows[creux_idx[-1]])
    if h_last > h_prev and l_last > l_prev:
      structure_label = "Haussière (sommets/creux plus hauts)"
      biais_structure = True
    elif h_last < h_prev and l_last < l_prev:
      structure_label = "Baissière (sommets/creux plus bas)"
      biais_structure = False
  return {
      "pics_idx": pics_idx,
      "creux_idx": creux_idx,
      "structure_label": structure_label,
      "biais_structure": biais_structure,
  }


def calculer_liquidite_et_structure(
    df: pd.DataFrame, prix_act: float, atr_v: float, seuil_schema_pct: int = 75
) -> dict:
  highs, lows, closes, opens = (
      df["High"].to_numpy(dtype=float),
      df["Low"].to_numpy(dtype=float),
      df["Close"].to_numpy(dtype=float),
      df["Open"].to_numpy(dtype=float),
  )
  n = len(df)
  smc = analyser_structure_smc(df)
  marge = max(atr_v * 0.25, prix_act * 0.001)
  bsl = sorted([
      float(highs[i])
      for i in smc["pics_idx"]
      if float(highs[i]) > prix_act + marge
  ])[:3]
  ssl = sorted(
      [
          float(lows[i])
          for i in smc["creux_idx"]
          if float(lows[i]) < prix_act - marge
      ],
      reverse=True,
  )[:3]
  pas = max(atr_v * 0.65, prix_act * 0.002)
  while len(bsl) < 3:
    bsl.append((bsl[-1] if bsl else prix_act) + pas * (0.75 + 0.45 * len(bsl)))
  while len(ssl) < 3:
    ssl.append(
        max(0.0001, (ssl[-1] if ssl else prix_act) - pas * (0.75 + 0.45 * len(ssl)))
    )

  vwap_serie = calculer_vwap_serie(df, fenetre=24)
  ema_21 = float(
      EMAIndicator(close=df["Close"], window=min(21, n)).ema_indicator().iloc[-1]
  )
  ema_50 = float(
      EMAIndicator(close=df["Close"], window=min(50, n)).ema_indicator().iloc[-1]
  )
  rsi_act = float(RSIIndicator(close=df["Close"], window=14).rsi().iloc[-1])

  pente_3 = float(closes[-1] - closes[-3]) if n >= 3 else 0.0
  verts_4 = int(np.sum(closes[-4:] >= opens[-4:])) if n >= 4 else 2
  score_h = (
      (2 if pente_3 > 0 else 0)
      + (2 if verts_4 >= 3 else 0)
      + (1 if ema_21 >= ema_50 else 0)
      + (1 if rsi_act >= 50 else 0)
      + (2 if smc["biais_structure"] is True else 0)
  )
  score_b = (
      (2 if pente_3 < 0 else 0)
      + (2 if verts_4 <= 1 else 0)
      + (1 if ema_21 <= ema_50 else 0)
      + (1 if rsi_act <= 50 else 0)
      + (2 if smc["biais_structure"] is False else 0)
  )
  figure_match = detecter_figure_chartiste(df, seuil_pct=seuil_schema_pct)
  schema_valide = bool(figure_match.get("valide", False))
  sens_brut = (
      (figure_match["sens"] == 1)
      if (schema_valide and figure_match["sens"] != 0)
      else (
          bool(smc["biais_structure"])
          if smc["biais_structure"] is not None
          else (score_h >= score_b)
      )
  )
  return {
      "bsl": bsl,
      "ssl": ssl,
      "fib_info": calculer_zone_fib_equilibre(df, prix_act),
      "vwap": float(vwap_serie.iloc[-1]),
      "structure_label": smc["structure_label"],
      "biais_structure": smc["biais_structure"],
      "figure_match": figure_match,
      "schema_valide": schema_valide,
      "figure_txt": figure_match["texte"],
      "sens_brut": sens_brut,
      "pente_courte": pente_3,
      "retournement_rapide": abs(score_h - score_b) >= 2,
      "structure_txt": f"{smc['structure_label']} | {figure_match['texte']}",
      "haut_recent": float(np.max(highs[-3:])),
      "bas_recent": float(np.min(lows[-3:])),
  }


def evaluer_3_bougies_persistant(df, sens_brut, forcer_3_sur_3):
  if forcer_3_sur_3:
    return sens_brut, 3, True
  if len(df) < 5:
    return sens_brut, 0, False
  c3 = df["Close"].iloc[-4:-1].to_numpy(dtype=float)
  o3 = df["Open"].iloc[-4:-1].to_numpy(dtype=float)
  val = int(np.sum(c3 >= o3)) if sens_brut else int(np.sum(c3 <= o3))
  return sens_brut, val, val >= 3


def formater_statut_bsl(niveau, prix_act, haut_recent):
  if prix_act >= niveau or haut_recent >= niveau:
    return f'<span class="badge-vert">{formater_prix(niveau)} (FRANCHI ✓)</span>'
  return f'<span class="badge-rouge">{formater_prix(niveau)}</span>'


def formater_statut_ssl(niveau, prix_act, bas_recent):
  if prix_act <= niveau or bas_recent <= niveau:
    return f'<span class="badge-rouge">{formater_prix(niveau)} (CASSÉ)</span>'
  return f'<span class="badge-vert">{formater_prix(niveau)}</span>'


def calculer_entree_et_tp1_bougie(
    hausse_b, prix_v, atr_g, spread_val, liq, df_ref
):
  highs = df_ref["High"].to_numpy(dtype=float)
  lows = df_ref["Low"].to_numpy(dtype=float)
  opens = df_ref["Open"].to_numpy(dtype=float)
  h_act = max(float(highs[-1]), float(opens[-1]), prix_v)
  l_act = min(float(lows[-1]), float(opens[-1]), prix_v)
  amp = max(h_act - l_act, atr_g * 0.25)
  if hausse_b:
    entree = max(
        0.0001, min(prix_v, float(opens[-1]), h_act - amp * 0.35) + spread_val
    )
    cibles = [x for x in liq["bsl"] if x > entree + atr_g * 0.25]
    tp1 = min(cibles) if cibles else entree + max(atr_g * 0.65, prix_v * 0.0022)
    return entree, tp1
  entree = max(0.0001, max(prix_v, float(opens[-1]), l_act + amp * 0.35))
  cibles = [x for x in liq["ssl"] if x < entree - atr_g * 0.25]
  tp1 = (
      max(0.0001, max(cibles))
      if cibles
      else max(0.0001, entree - max(atr_g * 0.65, prix_v * 0.0022))
  )
  return entree, tp1


def mettre_a_jour_trade_virtuel(
    cle_plan,
    cle_mem,
    symbole,
    horizon_txt,
    est_hausse,
    entree_v,
    stop_v,
    tp1_v,
    tp2_v,
    tp3_v,
    prix_v,
    haut_rapide,
    bas_rapide,
):
  aj = obtenir_ajustement_auto(cle_mem)
  tv = st.session_state.trades_virtuels.get(cle_plan)
  if tv is None or tv["statut"] in ("GAGNÉ (TP3)", "PERDU (STOP)"):
    tv = {
        "id": f"{symbole}-{horizon_txt}-{heure_paris_maintenant()}",
        "symbole": symbole,
        "horizon": horizon_txt,
        "sens": "ACHETER" if est_hausse else "VENDRE",
        "est_hausse": est_hausse,
        "entree": entree_v,
        "stop": stop_v,
        "tp1": tp1_v,
        "tp2": tp2_v,
        "tp3": tp3_v,
        "statut": "EN ATTENTE D'ENTRÉE",
        "entree_touchee": False,
        "maj": heure_paris_maintenant(),
    }
    st.session_state.trades_virtuels[cle_plan] = tv
  if tv["est_hausse"]:
    if not tv["entree_touchee"] and (
        prix_v <= tv["entree"] or bas_rapide <= tv["entree"]
    ):
      tv["entree_touchee"] = True
      tv["statut"] = "EN COURS"
    if tv["entree_touchee"] and (prix_v >= tv["tp3"] or haut_rapide >= tv["tp3"]):
      tv["statut"] = "GAGNÉ (TP3)"
      aj["wins"] += 1
      ajouter_entree_journal({
          "Heure": heure_paris_maintenant(),
          "Actif": symbole,
          "Sens": "ACHETER",
          "Résultat": "GAGNÉ TP3 ✓",
      })
      sauvegarder_memoire_disque()
    elif tv["entree_touchee"] and (
        prix_v <= tv["stop"] or bas_rapide <= tv["stop"]
    ):
      tv["statut"] = "PERDU (STOP)"
      aj["losses"] += 1
      ajouter_entree_journal({
          "Heure": heure_paris_maintenant(),
          "Actif": symbole,
          "Sens": "ACHETER",
          "Résultat": "PERDU STOP 🛑",
      })
      sauvegarder_memoire_disque()
  else:
    if not tv["entree_touchee"] and (
        prix_v >= tv["entree"] or haut_rapide >= tv["entree"]
    ):
      tv["entree_touchee"] = True
      tv["statut"] = "EN COURS"
    if tv["entree_touchee"] and (prix_v <= tv["tp3"] or bas_rapide <= tv["tp3"]):
      tv["statut"] = "GAGNÉ (TP3)"
      aj["wins"] += 1
      ajouter_entree_journal({
          "Heure": heure_paris_maintenant(),
          "Actif": symbole,
          "Sens": "VENDRE",
          "Résultat": "GAGNÉ TP3 ✓",
      })
      sauvegarder_memoire_disque()
    elif tv["entree_touchee"] and (
        prix_v >= tv["stop"] or haut_rapide >= tv["stop"]
    ):
      tv["statut"] = "PERDU (STOP)"
      aj["losses"] += 1
      ajouter_entree_journal({
          "Heure": heure_paris_maintenant(),
          "Actif": symbole,
          "Sens": "VENDRE",
          "Résultat": "PERDU STOP 🛑",
      })
      sauvegarder_memoire_disque()
  return {**tv, **aj}


def obtenir_calage_yahoo(symbole: str, prix_yahoo: float) -> dict | None:
  cal = st.session_state.alignement_direct.get(symbole)
  if not cal:
    return None
  offset = float(cal.get("offset", 0.0))
  prix_saisi = float(cal.get("prix", 0.0))
  if offset == 0.0 and prix_saisi <= 0.0:
    return None
  prix_ajuste = (
      float(prix_yahoo + offset) if prix_yahoo > 0.0 else prix_saisi
  )
  return {
      "prix": prix_ajuste,
      "prix_saisi": prix_saisi,
      "offset": offset,
      "heure": cal.get("heure", heure_paris_maintenant()),
  }


def _appliquer_calage_auto(
    symbole: str, prix_saisi: float, prix_yahoo: float
) -> None:
  if prix_saisi <= 0.0 or prix_yahoo <= 0.0:
    return
  offset_calc = float(prix_saisi - prix_yahoo)
  info_cal = {
      "prix": float(prix_saisi),
      "offset": offset_calc,
      "heure": heure_paris_maintenant(),
  }
  st.session_state.alignement_direct[symbole] = info_cal
  st.session_state.dernier_alignement_log[symbole] = info_cal
  st.session_state.dernier_calcul_actif.pop(symbole, None)
  sauvegarder_memoire_disque()


config_horizon = {
    "5m (scalp XTB)": {"periode": "5d", "intervalle": "5m", "mult_stop": 1.00},
    "15m (rapide)": {"periode": "10d", "intervalle": "15m", "mult_stop": 1.05},
    "1h (moyen)": {"periode": "2mo", "intervalle": "1h", "mult_stop": 1.15},
    "1d (journalier)": {"periode": "1y", "intervalle": "1d", "mult_stop": 1.25},
}
config_chiffres_rapides = {
    "1m (vérifié)": {"periode": "1d", "intervalle": "1m"},
    "5m (vérifié)": {"periode": "5d", "intervalle": "5m"},
}

dt_paris_init = maintenant_paris()
actif_defaut_init = actif_par_defaut_selon_jour(dt_paris_init)

st.sidebar.header("1. BTC, Or & Pétrole")
liste_brute = st.sidebar.text_area(
    "Actifs suivis", value="BTC-USD, GC=F, BZ=F", height=68
)
tickers_saisis = [t.strip().upper() for t in liste_brute.split(",") if t.strip()]
tickers = sorted(
    tickers_saisis or ["BTC-USD", "GC=F", "BZ=F"],
    key=lambda x: (0 if x == actif_defaut_init else 1, 0),
)
if st.session_state.get("actif_affiche") not in tickers:
  st.session_state["actif_affiche"] = tickers[0]
actif_cible = st.sidebar.selectbox(
    "Actif affiché", options=tickers, key="actif_affiche"
)
mode_lecture_journee = st.sidebar.selectbox(
    "Lecture Journée vs À l'heure",
    [
        "Option B : Côte à côte (Journée 1d + À l'heure)",
        "Option A : Journée (1d) filtre le sens",
    ],
    0,
)
mode_signaux_choix = st.sidebar.selectbox(
    "Mode signaux",
    ["Actif (plus d'entrées)", "Strict (filtré 1j + spread)"],
    0,
)
mode_actif_signaux = mode_signaux_choix.startswith("Actif")
horizon_choix = st.sidebar.selectbox(
    "Bougies graphique",
    ["5m (scalp XTB)", "15m (rapide)", "1h (moyen)", "1d (journalier)"],
    0,
)
cfg = config_horizon[horizon_choix]
chiffres_choix = st.sidebar.selectbox(
    "Bougies chiffres", ["1m (vérifié)", "5m (vérifié)"], 0
)
cfg_rapide = config_chiffres_rapides[chiffres_choix]

captures_xtb = st.sidebar.file_uploader(
    "Captures XTB (repère visuel / OCR)",
    type=["png", "jpg", "jpeg", "webp"],
    accept_multiple_files=True,
    key="captures_graph_xtb",
)
auto_ut_photo = st.sidebar.checkbox(
    "Détecter l'UT de la capture (M5/H1/1D)", value=True
)

df_rapide_apercu = charger_donnees(
    actif_cible,
    cfg_rapide["periode"],
    cfg_rapide["intervalle"],
    min_lignes=20,
    utiliser_tick_yf=True,
)
prix_brut_yahoo = (
    float(df_rapide_apercu["Close"].iloc[-1])
    if df_rapide_apercu is not None and not df_rapide_apercu.empty
    else 0.0
)

analyses_captures = []
for f_img in captures_xtb or []:
  info_c = analyser_capture_locale(f_img, None, prix_ref=prix_brut_yahoo)
  if info_c:
    analyses_captures.append(info_c)

ut_cible_courante = cfg["intervalle"]
capture_active = None
if analyses_captures:
  if auto_ut_photo:
    for c in analyses_captures:
      if c["ut_detectee"] == ut_cible_courante:
        capture_active = c
        break
  if capture_active is None:
    capture_active = analyses_captures[-1]

cle_input_prix = f"prix_direct_{actif_cible}"
cle_last_saisi = f"_last_prix_saisi_{actif_cible}"
cal_courant = st.session_state.alignement_direct.get(actif_cible)
prix_attendu = (
    float(prix_brut_yahoo + float(cal_courant.get("offset", 0.0)))
    if (cal_courant and prix_brut_yahoo > 0.0)
    else float(prix_brut_yahoo if prix_brut_yahoo > 0.0 else 0.0)
)
if cle_input_prix not in st.session_state:
  st.session_state[cle_input_prix] = prix_attendu

prix_direct_saisi = st.sidebar.number_input(
    f"Prix réel ({actif_cible})",
    min_value=0.0,
    step=0.5,
    format="%.4f" if prix_brut_yahoo < 100 else "%.2f",
    key=cle_input_prix,
)

dernier_saisi = st.session_state.get(cle_last_saisi)
tolerance = max(0.01, abs(prix_attendu) * 1e-5)
if (
    prix_direct_saisi > 0.0
    and prix_brut_yahoo > 0.0
    and abs(float(prix_direct_saisi) - prix_attendu) > tolerance
    and float(prix_direct_saisi) != dernier_saisi
):
  st.session_state[cle_last_saisi] = float(prix_direct_saisi)
  _appliquer_calage_auto(actif_cible, float(prix_direct_saisi), prix_brut_yahoo)
  st.rerun()

cal_actif = st.session_state.alignement_direct.get(actif_cible)
if cal_actif:
  st.sidebar.caption(
      f"Auto-calé ({cal_actif['heure']}) : offset {cal_actif['offset']:+.2f} "
      "→ relais Yahoo"
  )
elif capture_active and capture_active.get("prix_ocr") and prix_brut_yahoo > 0:
  ecart_ocr = float(capture_active["prix_ocr"] - prix_brut_yahoo)
  st.sidebar.caption(
      f"OCR capture : {formater_prix(capture_active['prix_ocr'])} "
      f"(écart {ecart_ocr:+.2f} vs Yahoo)"
  )

spread_points = st.sidebar.number_input(
    "Écart estimé",
    min_value=0.0,
    value=141.5 if categorie_actif(actif_cible) == "crypto" else 0.5,
    key=f"spread_{actif_cible}",
)
afficher_zones_smc = st.sidebar.checkbox(
    "Afficher zones SMC / Fib / ICT", value=True
)
afficher_schema_ref = st.sidebar.checkbox(
    "Tracer le schéma de référence", value=True
)
seuil_schema_pct = st.sidebar.slider(
    "Seuil schéma (%)", min_value=50, max_value=95, value=75, step=5
)
afficher_schema_sous_seuil = st.sidebar.checkbox(
    "Afficher le schéma même sous le seuil", value=False
)
afficher_essais_graph = st.sidebar.checkbox(
    "Afficher entrées / sorties essais", value=True
)
bloquer_si_ferme = st.sidebar.checkbox("Alerter si marché fermé", value=True)
simuler_3_3 = st.sidebar.checkbox("Test 3/3 bougies", value=False)
reservoir = st.sidebar.number_input(
    "Fonds (€)", min_value=1.0, value=48.36, step=1.0
)
risque_pct = st.sidebar.slider("Risque (%)", 0.5, 10.0, 1.5, 0.5)
vitesse_sec = st.sidebar.selectbox(
    "Vitesse direct (sec)",
    [2.0, 5.0, 10.0, 0.0],
    format_func=lambda x: "Pause" if x == 0.0 else f"{x:g}s",
    index=0,
)
if st.sidebar.button("🔍 Figer graphique"):
  st.session_state.zoom_pause_active = not st.session_state.zoom_pause_active
  st.session_state.zoom_reset_seq += 1
  st.rerun()


def analyser_journee_1d(symbole: str) -> dict:
  df_1d = charger_donnees(
      symbole, "1y", "1d", min_lignes=25, utiliser_tick_yf=True
  )
  if df_1d is None or df_1d.empty:
    return {"biais_jour": None, "sens_txt": "N/A"}
  smc_j = analyser_structure_smc(df_1d)
  b = smc_j["biais_structure"]
  return {
      "biais_jour": b,
      "sens_txt": (
          "HAUSSIER"
          if b is True
          else ("BAISSIER" if b is False else "RANGE")
      ),
  }


def calculer_actif_auto(
    symbole: str, spread_val: float, mode_journee: str
) -> dict | None:
  df_graph = charger_donnees(
      symbole,
      cfg["periode"],
      cfg["intervalle"],
      min_lignes=20,
      utiliser_tick_yf=True,
  )
  if df_graph is None or df_graph.empty:
    return None
  df_calc = charger_donnees(
      symbole,
      cfg_rapide["periode"],
      cfg_rapide["intervalle"],
      min_lignes=20,
      utiliser_tick_yf=True,
  )
  if df_calc is None or df_calc.empty:
    df_calc = df_graph

  df_base_g = df_graph.copy()
  df_base_c = df_calc.copy()
  prix_yahoo_courant = float(df_base_c["Close"].iloc[-1])

  calage = obtenir_calage_yahoo(symbole, prix_yahoo_courant)
  calage_actif = calage is not None
  offset_align = float(calage["offset"]) if calage_actif else 0.0

  df_g = df_base_g.copy()
  df_c = df_base_c.copy()
  if calage_actif:
    for col in ["Open", "High", "Low", "Close"]:
      df_g[col] = df_g[col] + offset_align
      df_c[col] = df_c[col] + offset_align

  source_prix = (
      f"Yahoo + offset {offset_align:+.2f}"
      if calage_actif
      else "Yahoo Finance direct"
  )

  df_g["EMA_21"] = EMAIndicator(
      close=df_g["Close"], window=min(21, len(df_g))
  ).ema_indicator()
  df_g["RSI_14"] = RSIIndicator(
      close=df_g["Close"], window=min(14, len(df_g))
  ).rsi()
  df_g["VWAP"] = calculer_vwap_serie(df_g, fenetre=24)

  atr_g = float(
      AverageTrueRange(
          high=df_g["High"],
          low=df_g["Low"],
          close=df_g["Close"],
          window=min(14, len(df_g)),
      )
      .average_true_range()
      .iloc[-1]
  )
  prix_v = float(df_c["Close"].iloc[-1])
  prix_g = float(df_g["Close"].iloc[-1])
  liq = calculer_liquidite_et_structure(
      df_g, prix_g, atr_g, seuil_schema_pct=seuil_schema_pct
  )
  ict = detecter_setup_ict_smc(df_g)
  smc_video = analyser_concepts_smc_video(df_g)
  fig_16 = detecter_figure_cheatsheet_16(df_g)
  setup_3b = analyser_setup_3_bougies(df_g)
  piege_ict = analyser_piege_choch_bos(df_g)
  tl = analyser_trendline_regles(df_g)
  journee_info = analyser_journee_1d(symbole)

  hausse_b, bougies_val, trois_val = evaluer_3_bougies_persistant(
      df_g, liq["sens_brut"], simuler_3_3
  )
  if mode_actif_signaux and fig_16["valide"]:
    hausse_b = fig_16["sens"] == 1
  elif mode_actif_signaux and smc_video["valide"]:
    hausse_b = smc_video["sens"] == 1
  trois_validees = bool(trois_val)
  biais_j = journee_info["biais_jour"]
  aligne_journee = True if biais_j is None else (bool(biais_j) == bool(hausse_b))
  if mode_journee.startswith("Option A") and biais_j is not None:
    if (
        not aligne_journee
        and not liq["retournement_rapide"]
        and not trois_validees
    ):
      hausse_b = bool(biais_j)
      aligne_journee = True

  cle_mem = f"{symbole}|{cfg['intervalle']}"
  cle_plan = f"{symbole}|{cfg['intervalle']}|yahoo"
  aj = obtenir_ajustement_auto(cle_mem)
  bt_info = executer_essais_historiques(cle_mem, df_g, cfg["mult_stop"])

  ut_photo = (
      capture_active.get("ut_detectee") if capture_active is not None else None
  )

  dist_s = max(
      atr_g * max(0.5, cfg["mult_stop"] + float(aj["mult_stop_bonus"])),
      prix_v * 0.0025,
  )
  entree_v, tp1_v = calculer_entree_et_tp1_bougie(
      hausse_b, prix_v, atr_g, spread_val, liq, df_c
  )
  pas = max(atr_g * 0.75, prix_v * 0.003)
  tp2_v = tp1_v + pas if hausse_b else max(0.0001, tp1_v - pas)
  tp3_v = tp2_v + pas if hausse_b else max(0.0001, tp2_v - pas)
  stop_v = max(0.0001, entree_v - dist_s) if hausse_b else entree_v + dist_s

  if fig_16["valide"] and ((fig_16["sens"] == 1) == hausse_b):
    entree_v = float(fig_16["entry_breakout"])
    stop_v = float(fig_16["sl_ref"])
    tp3_v = float(fig_16["tp_proj"])
    tp1_v = entree_v + (tp3_v - entree_v) * 0.45
    tp2_v = entree_v + (tp3_v - entree_v) * 0.75
  elif setup_3b["valide"] and ((setup_3b["sens"] == 1) == hausse_b):
    entree_v = prix_v
    stop_v = float(setup_3b["stop_meche"])
    tp3_v = float(setup_3b["objectif_2r"])
    tp1_v = entree_v + (tp3_v - entree_v) * 0.45
    tp2_v = entree_v + (tp3_v - entree_v) * 0.75

  signal_valide_prix = (stop_v < prix_v) if hausse_b else (stop_v > prix_v)
  direction_txt = "SCÉNARIO ACHETER" if hausse_b else "SCÉNARIO VENDRE"

  plan_ex = st.session_state.plans_actifs.get(cle_plan)
  tp1_atteint = (
      (prix_v >= tp1_v) if hausse_b else (prix_v <= tp1_v)
  ) and plan_ex is not None
  tp3_franchi = (
      (prix_v >= tp3_v) if hausse_b else (prix_v <= tp3_v)
  ) and plan_ex is not None
  inv_touchee = (
      (prix_v <= stop_v) if hausse_b else (prix_v >= stop_v)
  ) and plan_ex is not None

  st.session_state.plans_actifs[cle_plan] = {
      "est_hausse": hausse_b,
      "entree": entree_v,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "stop": stop_v,
  }
  suivi_virtuel = mettre_a_jour_trade_virtuel(
      cle_plan,
      cle_mem,
      symbole,
      cfg["intervalle"],
      hausse_b,
      entree_v,
      stop_v,
      tp1_v,
      tp2_v,
      tp3_v,
      prix_v,
      float(df_c["High"].iloc[-3:].max()),
      float(df_c["Low"].iloc[-3:].min()),
  )
  ict_valide = (ict["ssl_sweep"] and hausse_b) or (
      ict["bsl_sweep"] and not hausse_b
  )
  smc_video_valide = bool(
      smc_video["valide"] and ((smc_video["sens"] == 1) == hausse_b)
  )
  fig_16_valide = bool(fig_16["valide"] and ((fig_16["sens"] == 1) == hausse_b))
  setup_3b_valide = bool(
      setup_3b["valide"] and ((setup_3b["sens"] == 1) == hausse_b)
  )
  piege_valide = bool(
      piege_ict["valide"]
      and piege_ict["sweep_piege"]
      and ((piege_ict["sens"] == 1) == hausse_b)
  )
  tl_aligne = ((tl["sens"] == 1) and hausse_b) or (
      (tl["sens"] == -1) and not hausse_b
  )
  tl_valide = bool(
      tl["valide"] and tl_aligne and (tl["rejet_3e"] or tl["cassure_corps"])
  )
  signal_confirme = bool(
      signal_valide_prix
      and (
          trois_validees
          or setup_3b_valide
          or smc_video_valide
          or fig_16_valide
          or liq["retournement_rapide"]
          or ict_valide
          or piege_valide
          or tl_valide
          or mode_actif_signaux
      )
  )
  risque_v = reservoir * (risque_pct / 100.0)
  risque_u = max(abs(entree_v - stop_v), 1e-9)
  resultat = {
      "df": df_g,
      "journee_info": journee_info,
      "alignement_txt": "ALIGNÉ (1j)" if aligne_journee else "CONTRE-SENS (1j)",
      "calage_actif": calage_actif,
      "ut_photo": ut_photo or "auto",
      "source_prix": source_prix,
      "prix": prix_v,
      "prix_yahoo": prix_yahoo_courant,
      "entree": entree_v,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "stop": stop_v,
      "qte": risque_v / risque_u,
      "risque_eur": risque_v,
      "gain_eur": risque_v
      * (max(0.0, abs(tp1_v - entree_v) - spread_val) / risque_u),
      "est_hausse": hausse_b,
      "direction": direction_txt,
      "signal_confirme": signal_confirme,
      "signal_valide_prix": signal_valide_prix,
      "invalidation_touchee": inv_touchee,
      "tp1_atteint": tp1_atteint,
      "tp3_franchi": tp3_franchi,
      "bougies_validees": bougies_val,
      "trois_validees": trois_validees,
      "liq": liq,
      "ict": ict,
      "smc_video": smc_video,
      "fig_16": fig_16,
      "setup_3b": setup_3b,
      "piege_ict": piege_ict,
      "trendline": tl,
      "suivi_virtuel": suivi_virtuel,
      "timing_info": {
          "bon_moment": bool(
              signal_confirme and not inv_touchee and not tp1_atteint
          ),
          "verdict_timing": (
              "BON MOMENT D'ENTRÉE"
              if (signal_confirme and not inv_touchee and not tp1_atteint)
              else "ATTENDRE (SL/SENS INCOHÉRENT)"
          ),
      },
      "bt_info": bt_info,
  }
  resultat["verdict_info"] = trancher_verdict_unique(
      resultat, spread_val=spread_val, mode_actif=mode_actif_signaux
  )
  return resultat


def mettre_a_jour_tous_actifs_en_arriere_plan() -> dict[str, dict]:
  actifs_prioritaires = [
      s for s in [actif_cible, "GC=F", "BTC-USD"] if s in tickers
  ]
  if actif_cible not in actifs_prioritaires:
    actifs_prioritaires.insert(0, actif_cible)
  resultats = {}
  for sym in actifs_prioritaires:
    sp_sym = float(
        st.session_state.get(
            f"spread_{sym}",
            141.5 if categorie_actif(sym) == "crypto" else 0.5,
        )
    )
    calc_sym = calculer_actif_auto(sym, sp_sym, mode_lecture_journee)
    if calc_sym is None:
      calc_sym = st.session_state.dernier_calcul_actif.get(sym)
    if calc_sym is not None:
      st.session_state.dernier_calcul_actif[sym] = calc_sym
      resultats[sym] = calc_sym
  return resultats


def afficher_captures_annotees(cible_courante: dict) -> None:
  if not captures_xtb:
    return
  est_hausse = bool(cible_courante["est_hausse"])
  v_info = cible_courante["verdict_info"]

  liq_info = cible_courante["liq"]
  fig_match = liq_info["figure_match"]
  schema_valide = bool(liq_info.get("schema_valide", False))
  fig_nom_vis = (
      fig_match["nom"]
      if schema_valide
      else fig_match.get("candidat", "Structure libre")
  )
  plan_vis = {
      "prix": cible_courante["prix"],
      "est_hausse": est_hausse,
      "verdict_fr": v_info["verdict"],
      "verdict_short": v_info["short"],
      "verdict_raison": v_info["raison"],
      "figure_nom": fig_nom_vis,
      "schema_valide": schema_valide,
      "afficher_sous_seuil": bool(afficher_schema_sous_seuil),
      "ut_label": f"UT {cfg['intervalle']} / {cible_courante['source_prix']}",
      "entree": cible_courante["entree"],
      "stop": cible_courante["stop"],
      "tp1": cible_courante["tp1"],
      "tp2": cible_courante["tp2"],
      "tp3": cible_courante["tp3"],
  }
  st.markdown("### 🖼️ Captures XTB annotées")
  for f_img in captures_xtb:
    info_photo = analyser_capture_locale(
        f_img, plan_vis, prix_ref=cible_courante["prix"]
    )
    if info_photo and info_photo.get("image_annotee") is not None:
      ut_txt = info_photo["ut_detectee"] or "UT non lue"
      st.image(
          info_photo["image_annotee"],
          width="stretch",
          caption=(
              f"{info_photo['nom']} — {ut_txt} — {v_info['verdict']} | "
              f"{v_info['raison']} | Figure : {plan_vis['figure_nom']}"
          ),
      )


def afficher_chiffres_live() -> dict:
  tous_calculs = mettre_a_jour_tous_actifs_en_arriere_plan()
  cible_courante = tous_calculs.get(actif_cible)
  if cible_courante is None:
    st.error(f"Impossible de charger les bougies pour {actif_cible}.")
    st.stop()
  marche_info = statut_marche_actif(actif_cible, maintenant_paris())
  p_actif = profil_actif(actif_cible)
  j_info = cible_courante["journee_info"]
  liq_info = cible_courante["liq"]
  smc_vid = cible_courante["smc_video"]
  fig_16 = cible_courante["fig_16"]
  setup_3b = cible_courante["setup_3b"]
  piege_info = cible_courante["piege_ict"]
  tl_info = cible_courante["trendline"]
  prix_act = cible_courante["prix"]
  sv = cible_courante["suivi_virtuel"]
  bt_info = cible_courante["bt_info"]
  t_info = cible_courante["timing_info"]
  v_info = cible_courante["verdict_info"]
  derniere_bougie = str(cible_courante["df"].index[-1])

  st.markdown(
      f"### 📊 {p_actif['nom']} ({actif_cible}) — {formater_prix(prix_act)}"
      f" *({cible_courante['source_prix']})* | Bougie : {derniere_bougie}"
  )
  if not marche_info["ouvert"] and bloquer_si_ferme:
    st.markdown(
        f'<div class="box-closed">⛔ {marche_info["label"]}</div>',
        unsafe_allow_html=True,
    )
  else:
    st.markdown(
        f'<div class="box-open">🟢 <b>{marche_info["label"]}</b></div>',
        unsafe_allow_html=True,
    )

  classe_timing = "box-timing-go" if t_info["bon_moment"] else "box-timing-wait"
  st.markdown(
      f'<div class="{classe_timing}">⏱️ <b>Timing :</b>'
      f" {t_info['verdict_timing']} | 🧪 <b>Essais ({bt_info['essais']}) :</b>"
      f" TP1 {bt_info['tp1_pct']}% / Stop {bt_info['stop_pct']}% | 📐"
      f" <b>16 Figures :</b> {fig_16['resume']} | 🧠 <b>SMC :</b>"
      f" {smc_vid['resume']} | 🕯️ <b>3B :</b> {setup_3b['resume']} |"
      f" 📐 <b>Trendline :</b> {tl_info['resume']}</div>",
      unsafe_allow_html=True,
  )
  st.markdown(
      f'<div class="box-dual">🗓️ <b>Journée (1j) :</b> {j_info["sens_txt"]} |'
      f" ⏱️ <b>{horizon_choix} :</b> {cible_courante['alignement_txt']} | 🤖"
      f" <b>Bilan :</b> {sv['wins']}G / {sv['losses']}P ({sv['statut']})</div>",
      unsafe_allow_html=True,
  )

  if v_info["short"] == "ACHETER":
    tag_html = '<span class="tag-up">▲ VERDICT : ACHETER</span>'
  elif v_info["short"] == "VENDRE":
    tag_html = '<span class="tag-down">▼ VERDICT : VENDRE</span>'
  else:
    tag_html = f'<span class="tag-wait">◆ VERDICT : {v_info["verdict"]}</span>'

  st.markdown(
      f'<div class="box-signal">{tag_html} <b>{v_info["raison"]}</b>'
      f' • <span style="color:#94a3b8;">{liq_info["structure_txt"]}</span>'
      f'<div class="chips"><div class="chip">🎯 <b>Entrée :</b>'
      f' {formater_prix(cible_courante["entree"])}</div><div class="chip">🛑'
      f' <b>Stop :</b> {formater_prix(cible_courante["stop"])}</div><div'
      f' class="chip">🎯 <b>TP1 :</b>'
      f' {formater_prix(cible_courante["tp1"])}</div><div class="chip">🔁'
      f' <b>TP2 :</b> {formater_prix(cible_courante["tp2"])}</div><div'
      f' class="chip">⚡ <b>TP3 :</b>'
      f' {formater_prix(cible_courante["tp3"])}</div><div class="chip">⚖️'
      f' <b>VWAP :</b> {formater_prix(liq_info["vwap"])}</div></div></div>',
      unsafe_allow_html=True,
  )

  bsl_html = " | ".join(
      formater_statut_bsl(x, prix_act, liq_info["haut_recent"])
      for x in liq_info["bsl"]
  )
  ssl_html = " | ".join(
      formater_statut_ssl(x, prix_act, liq_info["bas_recent"])
      for x in liq_info["ssl"]
  )
  st.markdown(
      f'<div class="box-liq">🔴 <b>Liquidité haute :</b> {bsl_html} | 🟢'
      f" <b>Liquidité basse :</b> {ssl_html}</div>",
      unsafe_allow_html=True,
  )

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Prix affiché", formater_prix(prix_act))
  m2.metric(
      "TP1",
      formater_prix(cible_courante["tp1"]),
      f"+{cible_courante['gain_eur']:.2f} €",
  )
  m3.metric(
      "Stop",
      formater_prix(cible_courante["stop"]),
      f"-{cible_courante['risque_eur']:.2f} €",
      delta_color="inverse",
  )
  m4.metric("Taille auto", f"{cible_courante['qte']:.4f}")
  return cible_courante


def afficher_graphique_seul(cible_courante: dict) -> None:
  df_full = cible_courante["df"]
  n_vis = int(st.session_state.get("nb_bougies_visibles", 120))
  df_cible = df_full.tail(min(len(df_full), max(30, n_vis)))

  bz1, bz2, bz3, bz4 = st.columns(4)
  if bz1.button("➖ Dézoomer", width="stretch"):
    st.session_state.nb_bougies_visibles = min(
        len(df_full), int(st.session_state.nb_bougies_visibles * 1.5)
    )
    st.session_state.zoom_reset_seq += 1
    st.rerun()
  if bz2.button("➕ Zoomer", width="stretch"):
    st.session_state.nb_bougies_visibles = max(
        40, int(st.session_state.nb_bougies_visibles * 0.7)
    )
    st.session_state.zoom_reset_seq += 1
    st.rerun()
  if bz3.button("🔄 Tout voir", width="stretch"):
    st.session_state.nb_bougies_visibles = len(df_full)
    st.session_state.zoom_reset_seq += 1
    st.rerun()
  if bz4.button(
      "🔒 Figé" if st.session_state.zoom_pause_active else "🔓 Libre",
      width="stretch",
  ):
    st.session_state.zoom_pause_active = not st.session_state.zoom_pause_active
    st.session_state.zoom_reset_seq += 1
    st.rerun()

  liq_info = cible_courante["liq"]
  smc_vid = cible_courante["smc_video"]
  fig_16 = cible_courante["fig_16"]
  setup_3b = cible_courante["setup_3b"]
  piege_info = cible_courante["piege_ict"]
  tl_info = cible_courante["trendline"]
  fig_match = liq_info["figure_match"]
  schema_valide = bool(liq_info.get("schema_valide", False))
  fig_nom = (
      fig_match["nom"]
      if schema_valide
      else fig_match.get("candidat", "Structure libre")
  )
  est_hausse = bool(cible_courante["est_hausse"])
  prix_act = cible_courante["prix"]
  entree_auto = cible_courante["entree"]
  tp1_auto = cible_courante["tp1"]
  tp2_auto = cible_courante["tp2"]
  tp3_auto = cible_courante["tp3"]
  stop_auto = cible_courante["stop"]
  bt_info = cible_courante.get("bt_info", {})

  v_info = cible_courante["verdict_info"]
  verdict_court = v_info["short"]
  couleur_v = v_info["couleur"]

  st.markdown(
      f'<div class="box-chart-hdr"><b>{actif_cible} ({cfg["intervalle"]})</b>'
      f' • <span style="color:{couleur_v};font-weight:700;">VERDICT :'
      f' {v_info["verdict"]}</span>'
      f' • <span style="color:#94a3b8;font-size:0.85rem;">{v_info["raison"]}</span><br>'
      f'<span style="color:#cbd5e1;font-size:0.88rem;">'
      f"Entrée: <b>{formater_prix(entree_auto)}</b> | SL:"
      f" <b>{formater_prix(stop_auto)}</b> | TP1:"
      f" <b>{formater_prix(tp1_auto)}</b> | TP2:"
      f" <b>{formater_prix(tp2_auto)}</b> | TP3:"
      f" <b>{formater_prix(tp3_auto)}</b> | 16 Figures:"
      f" <b>{fig_16['resume']}</b> | SMC:"
      f" <b>{smc_vid['resume']}</b></span></div>",
      unsafe_allow_html=True,
  )

  fig = make_subplots(
      rows=2,
      cols=1,
      shared_xaxes=True,
      vertical_spacing=0.09,
      row_heights=[0.76, 0.24],
      subplot_titles=("Prix, 16 Figures, SMC & Niveaux", "RSI (14)"),
  )

  fig.add_trace(
      go.Candlestick(
          x=df_cible.index,
          open=df_cible["Open"],
          high=df_cible["High"],
          low=df_cible["Low"],
          close=df_cible["Close"],
          name="Prix",
          increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"),
          decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444"),
      ),
      row=1,
      col=1,
  )

  fig.add_trace(
      go.Scatter(
          x=[df_cible.index[-1]],
          y=[prix_act],
          mode="markers",
          name="Halo prix",
          hoverinfo="skip",
          marker=dict(size=26, color=couleur_v, opacity=0.22),
      ),
      row=1,
      col=1,
  )

  if setup_3b.get("valide") and setup_3b.get("points"):
    pts_3b = [p for p in setup_3b["points"] if p["x"] >= df_cible.index[0]]
    if pts_3b:
      fig.add_trace(
          go.Scatter(
              x=[p["x"] for p in pts_3b],
              y=[p["y"] for p in pts_3b],
              mode="markers+text",
              text=[p["label"] for p in pts_3b],
              textposition="bottom center"
              if setup_3b["sens"] == 1
              else "top center",
              name="Setup 3 bougies",
              marker=dict(size=10, color="#fbbf24", symbol="circle"),
          ),
          row=1,
          col=1,
      )

  if afficher_zones_smc:
    x0_zone = df_cible.index[max(0, len(df_cible) - 24)]
    x1_zone = df_cible.index[-1]
    if smc_vid.get("ob_zone"):
      obz = smc_vid["ob_zone"]
      fig.add_shape(
          type="rect",
          x0=x0_zone,
          x1=x1_zone,
          y0=obz["low"],
          y1=obz["high"],
          fillcolor="rgba(59, 130, 246, 0.16)",
          line=dict(width=1.3, color="#60a5fa"),
          row=1,
          col=1,
      )
    if smc_vid.get("fvg_zone"):
      fvgz = smc_vid["fvg_zone"]
      fig.add_shape(
          type="rect",
          x0=x0_zone,
          x1=x1_zone,
          y0=fvgz["low"],
          y1=fvgz["high"],
          fillcolor="rgba(167, 139, 250, 0.15)",
          line=dict(width=1.1, dash="dot", color="#a78bfa"),
          row=1,
          col=1,
      )
    if piege_info.get("liq_zone"):
      lz = piege_info["liq_zone"]
      fig.add_shape(
          type="rect",
          x0=x0_zone,
          x1=x1_zone,
          y0=lz["low"],
          y1=lz["high"],
          fillcolor="rgba(239, 68, 68, 0.14)",
          line=dict(width=1.2, dash="dash", color="#f87171"),
          row=1,
          col=1,
      )

  if tl_info.get("x") and tl_info.get("y"):
    map_tl = dict(zip(tl_info["x"], tl_info["y"]))
    tl_y_vis = [map_tl.get(dt_i) for dt_i in df_cible.index]
    if any(v is not None for v in tl_y_vis):
      fig.add_trace(
          go.Scatter(
              x=df_cible.index,
              y=tl_y_vis,
              mode="lines",
              name=f"Trendline ({tl_info['touches']} touches)",
              line=dict(
                  color="#38bdf8" if tl_info["valide"] else "#f59e0b",
                  width=2.0 if tl_info["valide"] else 1.3,
                  dash="dash" if tl_info["valide"] else "dot",
              ),
          ),
          row=1,
          col=1,
      )

  tracer_schema_graph = (
      afficher_schema_ref
      and (schema_valide or afficher_schema_sous_seuil)
      and fig_nom != "Structure libre"
      and len(df_cible) >= 36
  )
  if tracer_schema_graph:
    fen_s = df_cible.tail(36)
    low_s = float(fen_s["Low"].min())
    high_s = float(fen_s["High"].max())
    amp_s = max(high_s - low_s, 1e-9)
    prof_y = low_s + profil_schema_normalise(fig_nom) * amp_s
    fig.add_trace(
        go.Scatter(
            x=fen_s.index,
            y=prof_y,
            mode="lines",
            name=(
                f"Schéma : {fig_nom}"
                if schema_valide
                else f"Schéma (approx.) : {fig_nom}"
            ),
            opacity=0.95 if schema_valide else 0.5,
            line=dict(color="#facc15", width=2.2, dash="dash"),
        ),
        row=1,
        col=1,
    )

  if afficher_essais_graph and bt_info.get("marqueurs"):
    date_min = df_cible.index[0]
    marqueurs_vis = [m for m in bt_info["marqueurs"] if m["x"] >= date_min]
    mx_ok = [m["x"] for m in marqueurs_vis if m["issue"] == "GAGNÉ"]
    my_ok = [m["y"] for m in marqueurs_vis if m["issue"] == "GAGNÉ"]
    sx_ok = [m["sortie_x"] for m in marqueurs_vis if m["issue"] == "GAGNÉ"]
    sy_ok = [m["sortie_y"] for m in marqueurs_vis if m["issue"] == "GAGNÉ"]
    mx_ko = [m["x"] for m in marqueurs_vis if m["issue"] == "PERDU"]
    my_ko = [m["y"] for m in marqueurs_vis if m["issue"] == "PERDU"]
    sx_ko = [m["sortie_x"] for m in marqueurs_vis if m["issue"] == "PERDU"]
    sy_ko = [m["sortie_y"] for m in marqueurs_vis if m["issue"] == "PERDU"]
    if mx_ok:
      fig.add_trace(
          go.Scatter(
              x=mx_ok,
              y=my_ok,
              mode="markers",
              name="Entrée GAGNÉ",
              marker=dict(symbol="triangle-up", size=9, color="#10b981"),
          ),
          row=1,
          col=1,
      )
      fig.add_trace(
          go.Scatter(
              x=sx_ok,
              y=sy_ok,
              mode="markers",
              name="Sortie TP ✓",
              marker=dict(symbol="circle", size=7, color="#34d399"),
          ),
          row=1,
          col=1,
      )
    if mx_ko:
      fig.add_trace(
          go.Scatter(
              x=mx_ko,
              y=my_ko,
              mode="markers",
              name="Entrée PERDU",
              marker=dict(symbol="triangle-down", size=9, color="#ef4444"),
          ),
          row=1,
          col=1,
      )
      fig.add_trace(
          go.Scatter(
              x=sx_ko,
              y=sy_ko,
              mode="markers",
              name="Sortie SL 🛑",
              marker=dict(symbol="x", size=8, color="#f87171"),
          ),
          row=1,
          col=1,
      )

  fig.add_trace(
      go.Scatter(
          x=df_cible.index,
          y=df_cible["EMA_21"],
          name="EMA 21",
          line=dict(width=1.4, color="#38bdf8"),
      ),
      row=1,
      col=1,
  )
  fig.add_trace(
      go.Scatter(
          x=df_cible.index,
          y=df_cible["VWAP"],
          name="VWAP",
          line=dict(width=1.5, color="#22d3ee", dash="dot"),
      ),
      row=1,
      col=1,
  )

  pas_temps = (
      df_cible.index[-1] - df_cible.index[-2]
      if len(df_cible) >= 2
      else pd.Timedelta(hours=1)
  )
  if afficher_zones_smc:
    fib_info = liq_info["fib_info"]
    fig.add_hrect(
        y0=min(entree_auto, tp1_auto),
        y1=max(entree_auto, tp1_auto),
        fillcolor="rgba(16, 185, 129, 0.08)",
        line_width=0,
        row=1,
        col=1,
    )
    fig.add_hline(
        y=fib_info["eq_50"],
        line_dash="dot",
        line_width=1,
        line_color="#94a3b8",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=entree_auto,
        line_dash="solid",
        line_width=1.5,
        line_color="#60a5fa",
        annotation_text=f"ENTRÉE {formater_prix(entree_auto)}",
        annotation_position="left",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=stop_auto,
        line_dash="dash",
        line_width=1.5,
        line_color="#f87171",
        annotation_text=f"SL {formater_prix(stop_auto)}",
        annotation_position="right",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=tp1_auto,
        line_dash="dash",
        line_width=1.5,
        line_color="#6ee7b7",
        annotation_text=f"TP1 {formater_prix(tp1_auto)}",
        annotation_position="right",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=tp2_auto,
        line_dash="dot",
        line_width=1.5,
        line_color="#34d399",
        annotation_text=f"TP2 {formater_prix(tp2_auto)}",
        annotation_position="right",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=tp3_auto,
        line_dash="dot",
        line_width=1.8,
        line_color="#10b981",
        annotation_text=f"TP3 {formater_prix(tp3_auto)}",
        annotation_position="right",
        row=1,
        col=1,
    )

  x_proj = [
      df_cible.index[-1],
      df_cible.index[-1] + pas_temps * 3,
      df_cible.index[-1] + pas_temps * 6,
      df_cible.index[-1] + pas_temps * 9,
      df_cible.index[-1] + pas_temps * 12,
  ]
  y_proj = [prix_act, entree_auto, tp1_auto, tp2_auto, tp3_auto]
  est_actif = verdict_court in ("ACHETER", "VENDRE")
  fig.add_trace(
      go.Scatter(
          x=x_proj,
          y=y_proj,
          mode="lines+markers",
          name="Projection (verdict)",
          line=dict(
              color=couleur_v,
              width=3.0 if est_actif else 1.8,
              dash="solid" if est_actif else "dot",
          ),
          marker=dict(size=8 if est_actif else 5),
      ),
      row=1,
      col=1,
  )
  texte_annot = (
      "ACHETER → TP3"
      if verdict_court == "ACHETER"
      else ("VENDRE → TP3" if verdict_court == "VENDRE" else verdict_court)
  )
  fig.add_annotation(
      x=x_proj[-1],
      y=y_proj[-1],
      text=texte_annot,
      showarrow=est_actif,
      arrowhead=2,
      ax=0,
      ay=-28 if est_hausse else 28,
      bgcolor="#0b1220",
      bordercolor=couleur_v,
      font=dict(color="#f1f5f9", size=11),
      row=1,
      col=1,
  )
  fig.add_trace(
      go.Scatter(
          x=[df_cible.index[-1]],
          y=[prix_act],
          mode="markers",
          name=f"Verdict : {verdict_court}",
          marker=dict(symbol=v_info["symbole_pt"], size=14, color=couleur_v),
      ),
      row=1,
      col=1,
  )

  fig.add_trace(
      go.Scatter(
          x=df_cible.index,
          y=df_cible["RSI_14"],
          name="RSI",
          line=dict(color="#c084fc", width=1.8),
      ),
      row=2,
      col=1,
  )
  fig.add_hline(y=70, line_dash="dot", line_color="#f87171", row=2, col=1)
  fig.add_hline(y=30, line_dash="dot", line_color="#34d399", row=2, col=1)

  fig.update_xaxes(tickformat="%d/%m %H:%M", showgrid=True, row=1, col=1)
  fig.update_xaxes(tickformat="%d/%m %H:%M", showgrid=True, row=2, col=1)
  fig.update_yaxes(side="right", row=1, col=1)
  fig.update_yaxes(side="right", range=[0, 100], row=2, col=1)

  sig_niveaux = (
      f"{round(entree_auto, 2)}_{round(stop_auto, 2)}_{round(tp1_auto, 2)}"
  )
  uirev = (
      f"lock_{actif_cible}_{horizon_choix}"
      if st.session_state.zoom_pause_active
      else (
          f"free_{actif_cible}_{horizon_choix}_{st.session_state.zoom_reset_seq}_{sig_niveaux}"
      )
  )
  fig.update_layout(
      template="plotly_dark",
      paper_bgcolor="#0b0f17",
      plot_bgcolor="#111827",
      height=610,
      dragmode="pan",
      xaxis_rangeslider_visible=False,
      hovermode="x unified",
      uirevision=uirev,
      legend=dict(
          orientation="h",
          yanchor="bottom",
          y=1.06,
          xanchor="left",
          x=0,
          font=dict(size=10),
      ),
      margin=dict(t=70, r=60, l=20, b=40),
  )
  st.plotly_chart(
      fig,
      width="stretch",
      key=f"chart_{actif_cible}_{horizon_choix}",
      config={
          "scrollZoom": True,
          "displayModeBar": True,
          "modeBarButtonsToRemove": ["lasso2d", "select2d"],
      },
  )


def afficher_catalogue_figures() -> None:
  with st.expander(
      "📐 Figures enregistrées (16 Cheat Sheet + fiches chartistes)",
      expanded=False,
  ):
    st.dataframe(
        pd.DataFrame(CATALOGUE_FIGURES), width="stretch", hide_index=True
    )


def afficher_journal_virtuel() -> None:
  with st.expander("🤖 Journal virtuel, essais & mémoire disque", expanded=False):
    if st.session_state.journal_virtuel:
      st.dataframe(
          pd.DataFrame(st.session_state.journal_virtuel),
          width="stretch",
          hide_index=True,
      )
    else:
      st.caption(f"Mémoire locale : {FICHIER_MEMOIRE.name}")


def afficher_lexique_sigles() -> None:
  with st.expander("📖 Lexique des sigles", expanded=False):
    st.markdown(
        """
        <table class="table-lexique">
          <thead><tr><th>Sigle</th><th>Signification</th></tr></thead>
          <tbody>
            <tr><td><b>ACHETER / VENDRE</b></td><td>Sens d'action recommandé</td></tr>
            <tr><td><b>TP1 / TP2 / TP3</b></td><td>Paliers de prise de profit</td></tr>
            <tr><td><b>SL</b></td><td>Stop-Loss (invalidation)</td></tr>
            <tr><td><b>16 Figures</b></td><td>Bullish/Bearish Continuation & Reversal (cheat sheet)</td></tr>
            <tr><td><b>SMC Vidéo</b></td><td>FVG, Liquidity Sweep, BOS/CHoCH et Order Block</td></tr>
            <tr><td><b>3 Bougies (2.0R)</b></td><td>Balayage creux/sommet → rejet → clôture bougie 3</td></tr>
            <tr><td><b>Trendline 3 touches</b></td><td>Ligne sur mèches validée au 3e rejet ou clôture corps</td></tr>
          </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )


auto_chiffres_actif = (vitesse_sec > 0) and (
    not st.session_state.zoom_pause_active
)
if hasattr(st, "fragment") and auto_chiffres_actif:

  @st.fragment(run_every=float(vitesse_sec))
  def _fragment_chiffres() -> None:
    courant = afficher_chiffres_live()
    afficher_captures_annotees(courant)

  _fragment_chiffres()
else:
  courant = afficher_chiffres_live()
  afficher_captures_annotees(courant)

donnees_graph = st.session_state.dernier_calcul_actif.get(actif_cible)
if donnees_graph is not None:
  afficher_graphique_seul(donnees_graph)

afficher_catalogue_figures()
afficher_journal_virtuel()
afficher_lexique_sigles()
