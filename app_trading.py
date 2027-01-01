from datetime import datetime, time
import hashlib
import json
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
JOURS_FERIES_FIXES = {(1, 1), (7, 4), (12, 25)}

CATALOGUE_FIGURES = [
    {"nom": "Ascending Triangle", "sens": 1, "famille": "Bullish Continuation", "regle": "Cassure résistance haute"},
    {"nom": "Bullish Wedge", "sens": 1, "famille": "Bullish Continuation", "regle": "Cassure biseau haut"},
    {"nom": "Bullish Flag", "sens": 1, "famille": "Bullish Continuation", "regle": "Cassure canal descendant"},
    {"nom": "Bullish Symmetrical Triangle", "sens": 1, "famille": "Bullish Continuation", "regle": "Cassure triangle haut"},
    {"nom": "Descending Triangle", "sens": -1, "famille": "Bearish Continuation", "regle": "Cassure support bas"},
    {"nom": "Bearish Wedge", "sens": -1, "famille": "Bearish Continuation", "regle": "Cassure biseau bas"},
    {"nom": "Bearish Flag", "sens": -1, "famille": "Bearish Continuation", "regle": "Cassure canal montant"},
    {"nom": "Bearish Symmetrical Triangle", "sens": -1, "famille": "Bearish Continuation", "regle": "Cassure triangle bas"},
    {"nom": "Double Bottom", "sens": 1, "famille": "Bullish Reversal", "regle": "Cassure ligne de cou (W)"},
    {"nom": "Triple Bottom", "sens": 1, "famille": "Bullish Reversal", "regle": "Cassure résistance (3 creux)"},
    {"nom": "Inverted H&S", "sens": 1, "famille": "Bullish Reversal", "regle": "Cassure neckline inversée"},
    {"nom": "Falling Wedge", "sens": 1, "famille": "Bullish Reversal", "regle": "Cassure biseau descendant"},
    {"nom": "Double Top", "sens": -1, "famille": "Bearish Reversal", "regle": "Cassure ligne de cou (M)"},
    {"nom": "Triple Top", "sens": -1, "famille": "Bearish Reversal", "regle": "Cassure support (3 sommets)"},
    {"nom": "Head & Shoulders", "sens": -1, "famille": "Bearish Reversal", "regle": "Cassure neckline"},
    {"nom": "Rising Wedge", "sens": -1, "famille": "Bearish Reversal", "regle": "Cassure biseau ascendant"},
    {"nom": "Rectangle", "sens": 0, "famille": "Range", "regle": "Cassure borne haute/basse"},
    {"nom": "Rounding Bottom", "sens": 1, "famille": "Retournement", "regle": "Cassure arrondi haussier"},
    {"nom": "Rounding Top", "sens": -1, "famille": "Retournement", "regle": "Cassure arrondi baissier"},
    {"nom": "Diamond Top", "sens": -1, "famille": "Retournement", "regle": "Cassure diamant bas"},
    {"nom": "Diamond Bottom", "sens": 1, "famille": "Retournement", "regle": "Cassure diamant haut"},
    {"nom": "Broadening Wedge", "sens": 0, "famille": "Volatilité", "regle": "Prudence / cassure"},
    {"nom": "Megaphone", "sens": 0, "famille": "Volatilité", "regle": "Prudence / cassure"},
    {"nom": "Channel", "sens": 0, "famille": "Canal", "regle": "Bornes de canal"},
    {"nom": "Previous Week Sweep", "sens": 0, "famille": "Liquidity Sweep", "regle": "Sweep High/Low semaine réf. + reclaim"},
    {"nom": "PDL Sweep Strategy", "sens": 1, "famille": "Liquidity Sweep", "regle": "Sweep PDL + reclaim + retest (cible 1:3)"},
    {"nom": "Wolfe Wave Strategy", "sens": 1, "famille": "Harmonic / Wedge", "regle": "1-4 biseau + faux break 5 sur 1-3 -> EPA"},
    {"nom": "Rejection Block Strategy", "sens": 1, "famille": "SMC", "regle": "Longue mèche de rejet -> retour & achat"},
    {"nom": "MSS + FVG", "sens": 0, "famille": "SMC", "regle": "Sweep + cassure structure + retour FVG"},
    {"nom": "AMD (Power of 3)", "sens": 0, "famille": "SMC", "regle": "Range + manipulation + distribution"},
    {"nom": "IFVG", "sens": 0, "famille": "SMC", "regle": "FVG inversé en clôture -> retest"},
    {"nom": "Breaker Block", "sens": 0, "famille": "SMC", "regle": "Liquidité + cassure + retour breaker"},
    {"nom": "Golden / Death Cross", "sens": 0, "famille": "MA + Volume", "regle": "Croisement MA20/MA60 + volume tolérant"},
]

st.set_page_config(
    page_title="Trading Direct H24 — BTC, Or & Pétrole",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp, [data-testid="stAppViewContainer"], .main, section[data-testid="stMain"] {
        background-color: #0b0f17 !important;
        color: #f1f5f9 !important;
        overflow-x: hidden !important;
      }
      section[data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1f2937; }
      .block-container,
      [data-testid="stAppViewBlockContainer"],
      [data-testid="stMainBlockContainer"] {
        max-width: none !important;
        width: 100% !important;
        padding: 0.25rem 0.1rem 1.5rem 0.1rem !important;
      }
      [data-testid="stPlotlyChart"],
      [data-testid="stPlotlyChart"] > div,
      [data-testid="stPlotlyChart"] iframe,
      .js-plotly-plot,
      .plot-container,
      .svg-container {
        width: 100% !important;
        max-width: 100% !important;
      }
      @media (max-width: 768px) {
        .block-container,
        [data-testid="stAppViewBlockContainer"],
        [data-testid="stMainBlockContainer"] {
          padding-left: 0 !important;
          padding-right: 0 !important;
        }
        .js-plotly-plot .modebar {
          transform: scale(0.8);
          transform-origin: top right;
        }
        .box-chart-hdr, .box-signal, .box-dual, .box-liq, .box-brief {
          border-radius: 8px;
          padding: 8px 10px;
        }
      }
      .box-legende-pie {
        background: #0f172a;
        border: 1px solid #263554;
        border-radius: 10px;
        padding: 8px 11px;
        margin: -4px 0 14px 0;
        font-size: 0.8rem;
        color: #cbd5e1;
        line-height: 1.45;
      }
      .box-signal { background: #131b2e; border: 1px solid #24324d; border-radius: 14px; padding: 12px 14px; margin: 6px 0 12px 0; }
      .box-brief { background: #121c33; border: 1px solid #3b82f6; border-radius: 12px; padding: 11px 14px; margin: 8px 0 12px 0; font-size: 0.9rem; }
      .box-timing-go { background: rgba(16, 185, 129, 0.14); border: 1px solid #10b981; border-radius: 12px; padding: 11px 14px; margin: 8px 0 12px 0; color: #d1fae5; font-size: 0.92rem; }
      .box-timing-wait { background: rgba(245, 158, 11, 0.14); border: 1px solid #f59e0b; border-radius: 12px; padding: 11px 14px; margin: 8px 0 12px 0; color: #fef3c7; font-size: 0.92rem; }
      .box-dual { background: #10192b; border: 1px solid #2a3d5e; border-radius: 12px; padding: 10px 14px; margin: 8px 0 12px 0; font-size: 0.9rem; }
      .box-liq { background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 10px 14px; margin: 8px 0 12px 0; font-size: 0.9rem; }
      .box-closed { background: rgba(239, 68, 68, 0.14); border: 1px solid #ef4444; border-radius: 12px; padding: 10px 14px; margin: 6px 0 10px 0; color: #fca5a5; font-weight: 600; }
      .box-open { background: rgba(16, 185, 129, 0.12); border: 1px solid #10b981; border-radius: 12px; padding: 8px 14px; margin: 6px 0 10px 0; color: #6ee7b7; font-size: 0.9rem; }
      .box-chart-hdr { background: #111827; border: 1px solid #263554; border-radius: 12px; padding: 10px 14px; margin: 8px 0 6px 0; }
      .bande-wrap { position: relative; height: 22px; background: #0b1220; border: 1px solid #263554; border-radius: 999px; margin: 10px 0 6px 0; overflow: hidden; }
      .bande-stop { position: absolute; top: 0; bottom: 0; background: rgba(239, 68, 68, 0.35); border-right: 2px solid #ef4444; }
      .bande-tp { position: absolute; top: 0; bottom: 0; background: rgba(16, 185, 129, 0.32); border-left: 2px solid #10b981; }
      .bande-curseur { position: absolute; top: -2px; bottom: -2px; width: 4px; background: #facc15; box-shadow: 0 0 8px #facc15; transform: translateX(-50%); }
      .bande-legend { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 4px; font-size: 0.78rem; color: #94a3b8; margin-top: 2px; }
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


def afficher_plotly_plein_ecran(
    fig: go.Figure, key: str, config: dict | None = None
) -> None:
  cfg_plot = {
      "scrollZoom": True,
      "displayModeBar": True,
      "responsive": True,
      **(config or {}),
  }
  try:
    st.plotly_chart(fig, width="stretch", key=key, config=cfg_plot)
  except TypeError:
    st.plotly_chart(fig, use_container_width=True, key=key, config=cfg_plot)


def charger_memoire_disque() -> dict:
  if FICHIER_MEMOIRE.exists():
    try:
      data = json.loads(FICHIER_MEMOIRE.read_text(encoding="utf-8"))
      if isinstance(data, dict):
        return data
    except Exception:
      pass
  return {
      "ajustements_auto": {},
      "journal_virtuel": [],
      "calages_yahoo": {},
      "briefs_veille": {},
  }


def sauvegarder_memoire_disque() -> None:
  try:
    payload = {
        "ajustements_auto": st.session_state.get("ajustements_auto", {}),
        "journal_virtuel": st.session_state.get("journal_virtuel", [])[:60],
        "calages_yahoo": st.session_state.get("alignement_direct", {}),
        "briefs_veille": st.session_state.get("briefs_veille", {}),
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
    ("briefs_veille", memoire_init.get("briefs_veille", {})),
    ("dernier_cycle_30m", ""),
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
      return {"ouvert": True, "label": "PRÉ-OUVERTURE BTC / CRYPTO (00:00 - 04:00)"}
    return {"ouvert": True, "label": "NÉGOCIATION STANDARD BTC / CRYPTO"}
  if jour in (5, 6):
    return {"ouvert": False, "label": f"FERMÉ (Week-end — {profil_actif(symbole)['nom']} coupé)"}
  if time(23, 0) <= heure_t or heure_t < time(0, 0):
    return {"ouvert": False, "label": "FERMÉ / PAUSE QUOTIDIENNE (23:00 - 00:00)"}
  return {"ouvert": True, "label": "OUVERT (Flux actif)"}


def formater_prix(val: float) -> str:
  if abs(val) >= 100:
    return f"{val:,.2f}"
  if abs(val) >= 1:
    return f"{val:,.4f}"
  return f"{val:.6f}"


def ajouter_niveau_droit(
    fig: go.Figure,
    y_val: float,
    label: str,
    couleur: str,
    row: int = 1,
    col: int = 1,
    x_paper: float = 1.004,
    dash: str = "dash",
    width: float = 1.3,
) -> None:
  fig.add_hline(
      y=y_val,
      line_dash=dash,
      line_width=width,
      line_color=couleur,
      row=row,
      col=col,
  )
  fig.add_annotation(
      x=x_paper,
      xref="paper",
      y=y_val,
      yref="y" if (row == 1 and col == 1) else f"y{row}",
      text=f"<b>{label}</b> {formater_prix(y_val)}",
      showarrow=False,
      xanchor="left",
      yanchor="middle",
      font=dict(size=8, color="#f8fafc"),
      bgcolor="rgba(15, 23, 42, 0.92)",
      bordercolor=couleur,
      borderwidth=1,
      borderpad=1.2,
  )


def formater_statut_bsl(niveau: float, prix_act: float, haut_recent: float) -> str:
  if prix_act >= niveau or haut_recent >= niveau:
    return f'<span class="badge-vert">{formater_prix(niveau)} (FRANCHI ✓)</span>'
  return f'<span class="badge-rouge">{formater_prix(niveau)}</span>'


def formater_statut_ssl(niveau: float, prix_act: float, bas_recent: float) -> str:
  if prix_act <= niveau or bas_recent <= niveau:
    return f'<span class="badge-rouge">{formater_prix(niveau)} (CASSÉ)</span>'
  return f'<span class="badge-vert">{formater_prix(niveau)}</span>'


def verifier_df_valide(df: pd.DataFrame, min_lignes: int = 20) -> bool:
  if not isinstance(df, pd.DataFrame) or df.empty or len(df) < min_lignes:
    return False
  if not {"Open", "High", "Low", "Close"}.issubset(set(df.columns)):
    return False
  closes = pd.to_numeric(df["Close"], errors="coerce").dropna()
  if closes.empty:
    return False
  return float(closes.iloc[-1]) > 0.0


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


def _normaliser_df_yf(df_tmp: pd.DataFrame) -> pd.DataFrame:
  if not isinstance(df_tmp, pd.DataFrame) or df_tmp.empty:
    return pd.DataFrame()
  if isinstance(df_tmp.columns, pd.MultiIndex):
    df_tmp.columns = df_tmp.columns.get_level_values(0)
  if not {"Open", "High", "Low", "Close"}.issubset(set(df_tmp.columns)):
    return pd.DataFrame()
  df_tmp = df_tmp.dropna(subset=["Open", "High", "Low", "Close"]).copy()
  if df_tmp.empty:
    return pd.DataFrame()
  for col in ["Open", "High", "Low", "Close"]:
    df_tmp[col] = pd.to_numeric(df_tmp[col], errors="coerce")
  if "Volume" in df_tmp.columns:
    df_tmp["Volume"] = pd.to_numeric(df_tmp["Volume"], errors="coerce")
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


@st.cache_data(ttl=3, show_spinner=False)
def charger_donnees_brutes(
    symbole: str, periode: str, intervalle: str, nonce: int = 0
) -> pd.DataFrame:
  _ = nonce
  cat = categorie_actif(symbole)
  est_crypto = cat == "crypto"
  essais = [(symbole, periode, intervalle)]
  if cat in ("or", "petrole"):
    if intervalle in ("1m", "5m"):
      essais.extend([(symbole, "5d", "15m"), (symbole, "1mo", "1h"), (symbole, "6mo", "1d")])
    elif intervalle in ("15m", "30m"):
      essais.extend([(symbole, "1mo", "1h"), (symbole, "6mo", "1d")])
    if cat == "or":
      essais.extend([("XAUUSD=X", "1mo", "1h"), ("XAUUSD=X", "6mo", "1d")])

  for sym_try, per_try, int_try in essais:
    try:
      df_raw = yf.download(
          sym_try,
          period=per_try,
          interval=int_try,
          progress=False,
          threads=False,
          prepost=est_crypto,
      )
    except Exception:
      df_raw = pd.DataFrame()
    df_norm = _normaliser_df_yf(df_raw)
    if verifier_df_valide(df_norm, min_lignes=5):
      return df_norm
  return pd.DataFrame()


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
          df_out.loc[idx_last, "High"] = max(float(df_out.loc[idx_last, "High"]), tick_rapide)
          df_out.loc[idx_last, "Low"] = min(float(df_out.loc[idx_last, "Low"]), tick_rapide)
    st.session_state.dernier_df_valide[cle_cache] = df_out
    return df_out
  cached = st.session_state.dernier_df_valide.get(cle_cache)
  return cached.copy() if isinstance(cached, pd.DataFrame) else pd.DataFrame()


def _est_jour_ferie_or(d) -> bool:
  if (d.month, d.day) in JOURS_FERIES_FIXES:
    return True
  if d.month == 11 and d.weekday() == 3 and 22 <= d.day <= 28:
    return True
  return False


def trouver_derniere_seance_utile(df_m30: pd.DataFrame, date_ref=None):
  if not verifier_df_valide(df_m30, min_lignes=1):
    return None, pd.DataFrame()
  ref = date_ref or df_m30.index[-1].date()
  dates_desc = sorted(pd.Series(df_m30.index.date).unique(), reverse=True)
  for d in dates_desc:
    if d >= ref or d.weekday() in (5, 6) or _est_jour_ferie_or(d):
      continue
    df_d = df_m30[df_m30.index.date == d]
    if len(df_d) >= 4 and float(df_d["High"].max()) > float(df_d["Low"].min()):
      return d, df_d
  for d in dates_desc:
    if d < ref:
      df_d = df_m30[df_m30.index.date == d]
      if not df_d.empty:
        return d, df_d
  return None, pd.DataFrame()


def calculer_moyenne_veille(df_veille: pd.DataFrame) -> dict:
  if not verifier_df_valide(df_veille, min_lignes=1):
    return {"valide": False, "mid_j1": None, "close_moy_j1": None, "vwap_j1": None}
  high_j1 = float(df_veille["High"].max())
  low_j1 = float(df_veille["Low"].min())
  mid_j1 = 0.5 * (high_j1 + low_j1)
  close_moy_j1 = float(pd.to_numeric(df_veille["Close"], errors="coerce").mean())
  vols = (
      pd.to_numeric(df_veille["Volume"], errors="coerce")
      if "Volume" in df_veille.columns
      else pd.Series(np.ones(len(df_veille)), index=df_veille.index)
  ).fillna(0.0)
  if float(vols.sum()) <= 0:
    vols = pd.Series(
        (df_veille["High"] - df_veille["Low"]).clip(lower=1e-6),
        index=df_veille.index,
    )
  typical = (df_veille["High"] + df_veille["Low"] + df_veille["Close"]) / 3.0
  vwap_j1 = float((typical * vols).sum() / max(float(vols.sum()), 1e-9))
  return {
      "valide": True,
      "mid_j1": mid_j1,
      "close_moy_j1": close_moy_j1,
      "vwap_j1": vwap_j1,
  }


def analyser_fusion_bougies(df: pd.DataFrame, ratio_meche_min: float = 1.6) -> dict:
  vide = {
      "valide": False,
      "motif": "Neutre",
      "sens": 0,
      "fusion_open": None,
      "fusion_close": None,
      "fusion_high": None,
      "fusion_low": None,
      "x_fusion": None,
      "resume": "Fusion neutre",
  }
  if not verifier_df_valide(df, min_lignes=2):
    return vide
  o_prev, o_curr = float(df["Open"].iloc[-2]), float(df["Open"].iloc[-1])
  c_prev, c_curr = float(df["Close"].iloc[-2]), float(df["Close"].iloc[-1])
  h_max = max(float(df["High"].iloc[-2]), float(df["High"].iloc[-1]))
  l_min = min(float(df["Low"].iloc[-2]), float(df["Low"].iloc[-1]))
  x_fus = df.index[-1]
  corps = max(abs(c_curr - o_prev), (h_max - l_min) * 0.08, 1e-9)
  meche_haute = max(0.0, h_max - max(o_prev, c_curr))
  meche_basse = max(0.0, min(o_prev, c_curr) - l_min)
  if (c_prev >= o_prev and c_curr < o_curr) or (
      meche_haute >= corps * ratio_meche_min and meche_haute > meche_basse * 1.35
  ):
    if meche_haute >= corps * 1.15 and meche_haute > meche_basse:
      return {
          "valide": True, "motif": "Shooting Star (fusion)", "sens": -1,
          "fusion_open": o_prev, "fusion_close": c_curr, "fusion_high": h_max, "fusion_low": l_min,
          "x_fusion": x_fus, "resume": "Fusion Shooting Star → baisse probable ↓",
      }
  if (c_prev <= o_prev and c_curr > o_curr) or (
      meche_basse >= corps * ratio_meche_min and meche_basse > meche_haute * 1.35
  ):
    if meche_basse >= corps * 1.15 and meche_basse > meche_haute:
      return {
          "valide": True, "motif": "Hammer (fusion)", "sens": 1,
          "fusion_open": o_prev, "fusion_close": c_curr, "fusion_high": h_max, "fusion_low": l_min,
          "x_fusion": x_fus, "resume": "Fusion Hammer → hausse probable ↑",
      }
  return {**vide, "fusion_open": o_prev, "fusion_close": c_curr, "fusion_high": h_max, "fusion_low": l_min, "x_fusion": x_fus}


def analyser_nouvelles_figures_et_courbe(df: pd.DataFrame) -> dict:
  """Analyse PWS, PDL Sweep, Wolfe Wave, Rejection Block, MSS+FVG, AMD, IFVG, Breaker & MA+Vol."""
  vide = {
      "valide": False, "sens": 0, "score_courbe": pd.Series(dtype=float),
      "pws": "Neutre", "pdl_sweep": "Neutre", "wolfe_wave": "Neutre", "rejection_block": "Neutre",
      "mss_fvg": "Neutre", "amd": "Neutre",
      "pdl_level": None, "epa_target": None, "rejection_zone": None,
      "ifvg_zone": None, "breaker_zone": None, "ma_cross": "Neutre",
      "vol_ok": True, "vol_present": False, "rr_sweep_ok": True,
      "prochaine_direction": "NEUTRE", "resume": "Nouvelles règles neutres",
  }
  if not verifier_df_valide(df, min_lignes=25):
    return vide
  opens = df["Open"].to_numpy(dtype=float)
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  vols = (
      pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
      if "Volume" in df.columns
      else np.zeros(len(df), dtype=float)
  )
  vol_present = bool(np.sum(vols[-20:]) > 0)
  vol_ratio = float(vols[-1] / max(float(np.mean(vols[-20:-1])), 1e-9)) if (vol_present and len(vols) >= 21) else 1.0
  vol_ok = (not vol_present) or (vol_ratio >= 0.85)

  ma20 = pd.Series(closes).rolling(min(20, len(df)), min_periods=1).mean().to_numpy(dtype=float)
  ma60 = pd.Series(closes).rolling(min(60, len(df)), min_periods=1).mean().to_numpy(dtype=float)
  if ma20[-1] > ma60[-1] and ma20[-2] <= ma60[-2]:
    ma_cross, ma_sens = "Golden Cross ↑", 1
  elif ma20[-1] < ma60[-1] and ma20[-2] >= ma60[-2]:
    ma_cross, ma_sens = "Death Cross ↓", -1
  else:
    ma_cross = "MA20>MA60" if ma20[-1] >= ma60[-1] else "MA20<MA60"
    ma_sens = 1 if ma20[-1] >= ma60[-1] else -1

  # Previous Week Sweep
  win_prev = min(40, max(10, len(df) // 3))
  prev_high = float(np.max(highs[-win_prev * 2 : -win_prev])) if len(df) > win_prev * 2 else float(np.max(highs[:-5]))
  prev_low = float(np.min(lows[-win_prev * 2 : -win_prev])) if len(df) > win_prev * 2 else float(np.min(lows[:-5]))
  pws, pws_sens, rr_sweep_ok = "Neutre", 0, True
  if highs[-1] > prev_high and closes[-1] < prev_high:
    pws, pws_sens = "PWS Sell Sweep ↓", -1
    rr_sweep_ok = ((closes[-1] - prev_low) / max(highs[-1] - closes[-1], 1e-9)) >= 1.5
  elif lows[-1] < prev_low and closes[-1] > prev_low:
    pws, pws_sens = "PWS Buy Reclaim ↑", 1
    rr_sweep_ok = ((prev_high - closes[-1]) / max(closes[-1] - lows[-1], 1e-9)) >= 1.5

  # PDL Sweep Strategy (balayage du plus bas précédent + reclaim / retest)
  pdl_level = float(np.min(lows[-min(len(df), 28):-4]))
  pdl_sweep, pdl_sens = "Neutre", 0
  if float(np.min(lows[-4:-1])) < pdl_level and closes[-1] >= pdl_level:
    pdl_sweep, pdl_sens = "PDL Sweep Reclaim ↑", 1
  elif abs(lows[-1] - pdl_level) <= max(closes[-1] * 0.002, (highs[-1] - lows[-1]) * 0.6) and closes[-1] >= opens[-1]:
    pdl_sweep, pdl_sens = "PDL Retest ↑", 1

  # Wolfe Wave Strategy (biseau 1-4 + faux break 5 sous ligne 1-3 -> EPA)
  idx_w = np.arange(len(df), dtype=float)
  fen_w = slice(max(0, len(df) - 36), len(df))
  p1_y, p3_y = float(np.min(lows[fen_w][:18])), float(np.min(lows[fen_w][18:-2]))
  p2_y, p4_y = float(np.max(highs[fen_w][:18])), float(np.max(highs[fen_w][18:-2]))
  slope_13 = (p3_y - p1_y) / 18.0
  line_13_last = p3_y + slope_13 * 2.0
  epa_target = p4_y + ((p4_y - p2_y) * 0.55 if p4_y > p2_y else abs(closes[-1] - lows[-1]) * 3.0)
  wolfe_wave, wolfe_sens = "Neutre", 0
  if p3_y < p1_y and lows[-1] < line_13_last and closes[-1] > opens[-1]:
    wolfe_wave, wolfe_sens = "Wolfe Wave 5 Reversal ↑", 1

  # Rejection Block Strategy (longue mèche basse rejetant les creux -> retour & rejet)
  rejection_zone, rejection_block, rej_sens = None, "Neutre", 0
  for i in range(len(df) - 2, max(2, len(df) - 24), -1):
    corps_i = max(abs(closes[i] - opens[i]), 1e-9)
    meche_bas_i = min(opens[i], closes[i]) - lows[i]
    if meche_bas_i >= corps_i * 1.8 and meche_bas_i >= (highs[i] - lows[i]) * 0.55:
      rejection_zone = {"low": float(lows[i]), "high": float(min(opens[i], closes[i]))}
      if lows[-1] <= rejection_zone["high"] and closes[-1] >= rejection_zone["low"] and closes[-1] >= opens[-1]:
        rejection_block, rej_sens = "Rejection Block Retest ↑", 1
      else:
        rejection_block = "Rejection Block Zone"
      break

  # MSS + FVG
  swing_h, swing_l = float(np.max(highs[-16:-3])), float(np.min(lows[-16:-3]))
  mss_fvg, mss_sens = "Neutre", 0
  if closes[-1] > swing_h and np.min(lows[-3:]) < swing_l:
    mss_fvg, mss_sens = "MSS + FVG Bull ↑", 1
  elif closes[-1] < swing_l and np.max(highs[-3:]) > swing_h:
    mss_fvg, mss_sens = "MSS + FVG Bear ↓", -1

  # AMD
  range_fen = df.iloc[-24:-5] if len(df) >= 26 else df.iloc[:-3]
  r_hi, r_lo = float(range_fen["High"].max()), float(range_fen["Low"].min())
  amd, amd_sens = "Neutre", 0
  if float(np.min(lows[-5:-1])) < r_lo and closes[-1] >= r_lo:
    amd, amd_sens = "AMD Bull ↑", 1
  elif float(np.max(highs[-5:-1])) > r_hi and closes[-1] <= r_hi:
    amd, amd_sens = "AMD Bear ↓", -1

  # IFVG & Breaker Block
  ifvg_zone = None
  for i in range(len(df) - 3, max(3, len(df) - 20), -1):
    if lows[i] > highs[i - 2] and closes[-1] < highs[i - 2]:
      ifvg_zone = {"sens": -1, "low": float(highs[i - 2]), "high": float(lows[i])}
      break
    if highs[i] < lows[i - 2] and closes[-1] > lows[i - 2]:
      ifvg_zone = {"sens": 1, "low": float(highs[i]), "high": float(lows[i - 2])}
      break

  breaker_zone = None
  for i in range(len(df) - 5, max(2, len(df) - 22), -1):
    if closes[i] > opens[i] and closes[i + 1] < lows[i] and closes[-1] > highs[i]:
      breaker_zone = {"sens": 1, "low": float(lows[i]), "high": float(highs[i])}
      break
    if closes[i] < opens[i] and closes[i + 1] > highs[i] and closes[-1] < lows[i]:
      breaker_zone = {"sens": -1, "low": float(lows[i]), "high": float(highs[i])}
      break

  # Courbe comparative sur l'échelle du prix
  s_close = pd.Series(closes, index=df.index)
  ret_1 = s_close.pct_change().fillna(0.0)
  ma_diff = np.sign(ma20 - ma60) * 0.35
  vol_boost = (
      np.where(
          vols > 0,
          np.clip(
              (vols / max(float(np.mean(vols[vols > 0])) if np.any(vols > 0) else 1.0, 1e-9)) - 1.0,
              -0.5,
              0.5,
          ),
          0.0,
      )
  )
  courbe_score = (
      50.0
      + (ret_1.cumsum() * 450.0)
      + pd.Series(ma_diff + vol_boost, index=df.index).rolling(6, min_periods=1).mean() * 25.0
  ).clip(0.0, 100.0)
  fen_vis = min(len(df), 120)
  p_min, p_max = float(np.min(lows[-fen_vis:])), float(np.max(highs[-fen_vis:]))
  courbe_prix = p_min + (courbe_score / 100.0) * max(p_max - p_min, 1e-9)

  score_total = (
      pws_sens + pdl_sens + wolfe_sens + rej_sens + mss_sens + amd_sens
      + (ifvg_zone["sens"] if ifvg_zone else 0)
      + (breaker_zone["sens"] if breaker_zone else 0)
      + (ma_sens if vol_ok else 0)
  )
  sens = 1 if score_total >= 2 else (-1 if score_total <= -2 else 0)
  prochaine_dir = "HAUSSE (prochaines bougies)" if sens == 1 else ("BAISSE (prochaines bougies)" if sens == -1 else "NEUTRE / CONSOLIDATION")
  return {
      "valide": sens != 0 or any(x != 0 for x in (pws_sens, pdl_sens, wolfe_sens, rej_sens, mss_sens, amd_sens)),
      "sens": sens, "score_total": score_total,
      "courbe_prix": courbe_prix, "courbe_score": courbe_score,
      "pws": pws, "pdl_sweep": pdl_sweep, "wolfe_wave": wolfe_wave, "rejection_block": rejection_block,
      "pdl_level": pdl_level, "epa_target": float(epa_target), "rejection_zone": rejection_zone,
      "mss_fvg": mss_fvg, "amd": amd,
      "ifvg_zone": ifvg_zone, "breaker_zone": breaker_zone,
      "ma_cross": ma_cross, "vol_ok": vol_ok, "vol_present": vol_present, "rr_sweep_ok": rr_sweep_ok,
      "prochaine_direction": prochaine_dir,
      "resume": f"{prochaine_dir} | {pws} | {pdl_sweep} | {wolfe_wave} | {rejection_block} | {mss_fvg} | {amd} | {ma_cross} (vol {'OK' if vol_present else 'absent/férié'})",
  }


def calculer_frvp_structure(df: pd.DataFrame, est_hausse: bool, nb_bins: int = 24) -> dict:
  vide = {"valide": False, "poc_structure": None, "swing_low": None, "swing_high": None, "etat_retracement": "N/A", "rejet_poc": False, "resume": "FRVP indisponible"}
  if not verifier_df_valide(df, min_lignes=15):
    return vide
  fen = df.tail(min(len(df), 36)).copy()
  low_s, high_s = float(fen["Low"].min()), float(fen["High"].max())
  if high_s <= low_s:
    return vide
  vols = (pd.to_numeric(fen["Volume"], errors="coerce") if "Volume" in fen.columns else pd.Series(np.ones(len(fen)), index=fen.index)).fillna(0.0).to_numpy(dtype=float)
  if float(np.sum(vols)) <= 0:
    vols = np.maximum(fen["High"].to_numpy(dtype=float) - fen["Low"].to_numpy(dtype=float), 1e-6)
  edges = np.linspace(low_s, high_s, nb_bins + 1)
  centers = 0.5 * (edges[:-1] + edges[1:])
  hist = np.zeros(nb_bins, dtype=float)
  for i, (_, r) in enumerate(fen.iterrows()):
    mask = (centers >= float(r["Low"])) & (centers <= float(r["High"]))
    if not np.any(mask):
      hist[int(np.argmin(np.abs(centers - float(r["Close"]))))] += vols[i]
    else:
      hist[mask] += vols[i] / float(np.sum(mask))
  poc = float(centers[int(np.argmax(hist))])
  prix = float(fen["Close"].iloc[-1])
  tol = max((high_s - low_s) * 0.035, prix * 0.0015)
  rejet_poc = bool(abs(prix - poc) <= tol and ((float(fen["Close"].iloc[-1]) >= float(fen["Open"].iloc[-1])) if est_hausse else (float(fen["Close"].iloc[-1]) <= float(fen["Open"].iloc[-1]))))
  etat = "Sur POC (réaction)" if (abs(prix - poc) <= tol and rejet_poc) else ("Sur POC (attente réaction)" if abs(prix - poc) <= tol else (("Retracement vers POC ↑" if prix > poc else "Sous POC (support)") if est_hausse else ("Retracement vers POC ↓" if prix < poc else "Au-dessus POC (résistance)")))
  return {"valide": True, "poc_structure": poc, "swing_low": low_s, "swing_high": high_s, "etat_retracement": etat, "rejet_poc": rejet_poc, "resume": f"POC FRVP {formater_prix(poc)} ({etat})"}


def calculer_volume_profile_veille(df_m30: pd.DataFrame, nb_bins: int = 28) -> dict:
  vide = {"valide": False, "date_veille": "", "poc": None, "vah": None, "val": None, "high_j1": None, "low_j1": None, "moy_veille": {"valide": False, "mid_j1": None, "close_moy_j1": None, "vwap_j1": None}, "df_veille": pd.DataFrame(), "bins_prix": [], "bins_vol": [], "rejet_sens": 0, "niveau_rejet": "Aucun", "position_va": "N/A", "resume": "VP J-1 indisponible"}
  if not verifier_df_valide(df_m30, min_lignes=1):
    return vide
  dates = pd.Series(df_m30.index.date).unique()
  if len(dates) < 1:
    return vide
  date_veille, df_v = trouver_derniere_seance_utile(df_m30, date_ref=dates[-1])
  if date_veille is None or df_v.empty:
    return vide
  low_v, high_v = float(df_v["Low"].min()), float(df_v["High"].max())
  if high_v <= low_v:
    return vide
  moy_v = calculer_moyenne_veille(df_v)
  vols = (pd.to_numeric(df_v["Volume"], errors="coerce") if "Volume" in df_v.columns else pd.Series(np.ones(len(df_v)), index=df_v.index)).fillna(0.0).to_numpy(dtype=float)
  if float(np.sum(vols)) <= 0:
    vols = np.maximum(df_v["High"].to_numpy(dtype=float) - df_v["Low"].to_numpy(dtype=float), 1e-6)
  edges = np.linspace(low_v, high_v, nb_bins + 1)
  hist = np.zeros(nb_bins, dtype=float)
  centers = 0.5 * (edges[:-1] + edges[1:])
  for row_i, (_, row) in enumerate(df_v.iterrows()):
    lo, hi, vol_b = float(row["Low"]), float(row["High"]), float(vols[row_i])
    mask = (centers >= lo) & (centers <= hi)
    if not np.any(mask):
      hist[int(np.argmin(np.abs(centers - float(row["Close"]))))] += vol_b
    else:
      hist[mask] += vol_b / float(np.sum(mask))
  poc_idx = int(np.argmax(hist))
  poc = float(centers[poc_idx])
  acc, lo_i, hi_i = float(hist[poc_idx]), poc_idx, poc_idx
  while acc < 0.70 * max(float(np.sum(hist)), 1e-9) and (lo_i > 0 or hi_i < nb_bins - 1):
    next_lo = float(hist[lo_i - 1]) if lo_i > 0 else -1.0
    next_hi = float(hist[hi_i + 1]) if hi_i < nb_bins - 1 else -1.0
    if next_hi >= next_lo and hi_i < nb_bins - 1:
      hi_i += 1
      acc += float(hist[hi_i])
    elif lo_i > 0:
      lo_i -= 1
      acc += float(hist[lo_i])
    else:
      break
  vah, val = float(centers[hi_i]), float(centers[lo_i])
  dernier_close, dernier_open = float(df_m30["Close"].iloc[-1]), float(df_m30["Open"].iloc[-1])
  dernier_high, dernier_low = float(df_m30["High"].iloc[-1]), float(df_m30["Low"].iloc[-1])
  tol = max((high_v - low_v) * 0.02, dernier_close * 0.0012)
  rejet_sens, niveau_rejet = 0, "Aucun"
  for nom_niv, val_niv in [("VAL", val), ("POC", poc), ("VAH", vah)]:
    if abs(dernier_low - val_niv) <= tol and dernier_close > val_niv and dernier_close >= dernier_open:
      rejet_sens, niveau_rejet = 1, f"Rejet {nom_niv} ↑"
      break
    if abs(dernier_high - val_niv) <= tol and dernier_close < val_niv and dernier_close <= dernier_open:
      rejet_sens, niveau_rejet = -1, f"Rejet {nom_niv} ↓"
      break
  pos_va = "Au-dessus VAH" if dernier_close > vah else ("Sous VAL" if dernier_close < val else "Dans Value Area")
  mid_txt = f" | Moy {formater_prix(moy_v['mid_j1'])}" if moy_v["valide"] else ""
  return {"valide": True, "date_veille": str(date_veille), "poc": poc, "vah": vah, "val": val, "high_j1": high_v, "low_j1": low_v, "moy_veille": moy_v, "df_veille": df_v, "bins_prix": centers.tolist(), "bins_vol": hist.tolist(), "rejet_sens": rejet_sens, "niveau_rejet": niveau_rejet, "position_va": pos_va, "resume": f"Séance réf. {date_veille} | POC {formater_prix(poc)} | VAH {formater_prix(vah)} | VAL {formater_prix(val)}{mid_txt}"}


def calculer_sneaky_pivot_m15(symbole: str, df_m15: pd.DataFrame, df_m30: pd.DataFrame, mode_veille_btc: str = "00:00 UTC") -> dict:
  vide = {"valide": False, "date_ref": "", "kal_high": None, "kal_low": None, "next_high": None, "next_low": None, "zone": "INCONNU", "action": "ATTENDRE", "filtre_15m_ok": False, "minutes_ouverture": 0, "bougie_sournoise": None, "entree": None, "stop": None, "tp": None, "resume": "Sneaky Pivot M15 indisponible"}
  if not verifier_df_valide(df_m15, min_lignes=20):
    return vide
  cat = categorie_actif(symbole)
  dates_uniques = sorted(pd.Series(df_m15.index.date).unique())
  date_auj = dates_uniques[-1]
  if cat == "crypto" and mode_veille_btc == "24h glissantes":
    limite_24h = df_m15.index[-1] - pd.Timedelta(hours=24)
    fen_prev_24h = df_m15[df_m15.index < limite_24h].tail(96)
    if fen_prev_24h.empty:
      fen_prev_24h = df_m15.iloc[:-1].tail(96)
    if fen_prev_24h.empty:
      return vide
    kal_high, kal_low = float(fen_prev_24h["High"].max()), float(fen_prev_24h["Low"].min())
    date_ref_txt = "24h glissantes"
  else:
    date_prev, df_prev = trouver_derniere_seance_utile(df_m15, date_ref=date_auj)
    if not verifier_df_valide(df_prev, min_lignes=1):
      df_prev = df_m30 if verifier_df_valide(df_m30, min_lignes=1) else df_m15.iloc[:-1]
    if not verifier_df_valide(df_prev, min_lignes=1):
      return vide
    kal_high, kal_low = float(df_prev["High"].max()), float(df_prev["Low"].min())
    date_ref_txt = str(date_prev) if date_prev else "séance réf."
  df_auj = df_m15[df_m15.index.date == date_auj]
  if df_auj.empty:
    df_auj = df_m15.tail(4)
  minutes_ouv = int(max(0.0, (df_m15.index[-1] - df_auj.index[0]).total_seconds() // 60.0))
  filtre_15m_ok = minutes_ouv >= 15
  gauche = df_m15.iloc[: max(5, len(df_m15) - len(df_auj))]
  hauts_gauche = [float(x) for x in gauche["High"].to_numpy(dtype=float) if float(x) > kal_high]
  bas_gauche = [float(x) for x in gauche["Low"].to_numpy(dtype=float) if float(x) < kal_low]
  amp_kal = max(kal_high - kal_low, float(df_m15["Close"].iloc[-1]) * 0.004)
  next_high = float(np.percentile(hauts_gauche, 50)) if hauts_gauche else kal_high + amp_kal * 0.35
  next_low = float(np.percentile(bas_gauche, 50)) if bas_gauche else max(1e-9, kal_low - amp_kal * 0.35)
  prix = float(df_m15["Close"].iloc[-1])
  if prix >= kal_high or prix >= 0.5 * (kal_high + next_high):
    zone, sens_zone = "ZONE HAUTE (VENDRE UNIQUEMENT)", -1
  elif prix <= kal_low or prix <= 0.5 * (kal_low + next_low):
    zone, sens_zone = "ZONE BASSE (ACHETER UNIQUEMENT)", 1
  else:
    zone, sens_zone = "MILIEU (NE RIEN FAIRE)", 0
  opens, highs, lows, closes = df_m15["Open"].to_numpy(dtype=float), df_m15["High"].to_numpy(dtype=float), df_m15["Low"].to_numpy(dtype=float), df_m15["Close"].to_numpy(dtype=float)
  setup_achat = bool(len(df_m15) >= 3 and closes[-3] < opens[-3] and (min(opens[-2], closes[-2]) - lows[-2]) >= max(abs(closes[-2] - opens[-2]) * 1.1, amp_kal * 0.04) and closes[-1] > highs[-2] and lows[-2] <= kal_low * 1.003)
  setup_vente = bool(len(df_m15) >= 3 and closes[-3] > opens[-3] and (highs[-2] - max(opens[-2], closes[-2])) >= max(abs(closes[-2] - opens[-2]) * 1.1, amp_kal * 0.04) and closes[-1] < lows[-2] and highs[-2] >= kal_high * 0.997)
  action, entree, stop, tp = "ATTENDRE", prix, None, None
  bougie_note = "En attente d'une bougie sournoise (3 bougies)"
  if not filtre_15m_ok:
    action, bougie_note = "ATTENDRE (15 min)", f"Attendre fin des 15 min ({minutes_ouv}/15 min)"
  elif sens_zone == 1:
    stop, tp = float(lows[-2]), float(kal_high)
    if setup_achat or prix <= kal_low:
      action, entree = "ACHETER", float(highs[-2]) if setup_achat else prix
      bougie_note = "Bougie 3 cassure haut sournoise (ACHAT)" if setup_achat else "Zone basse acheteurs (surveillance 3B)"
  elif sens_zone == -1:
    stop, tp = float(highs[-2]), float(kal_low)
    if setup_vente or prix >= kal_high:
      action, entree = "VENDRE", float(lows[-2]) if setup_vente else prix
      bougie_note = "Bougie 3 cassure bas sournoise (VENTE)" if setup_vente else "Zone haute vendeurs (surveillance 3B)"
  else:
    action, bougie_note = "ATTENDRE (NO TRADE)", "Prix au milieu : ne rien faire"
  return {"valide": True, "date_ref": date_ref_txt, "kal_high": kal_high, "kal_low": kal_low, "next_high": next_high, "next_low": next_low, "zone": zone, "action": action, "filtre_15m_ok": filtre_15m_ok, "minutes_ouverture": minutes_ouv, "bougie_sournoise": bougie_note, "entree": entree, "stop": stop, "tp": tp, "resume": f"{action} • {zone} • réf. {date_ref_txt}"}


def extraire_texte_ocr(img: Image.Image) -> str:
  if not _HAS_OCR:
    return ""
  try:
    w, h = img.size
    t1 = pytesseract.image_to_string(img.crop((0, 0, w, int(h * 0.14))), config="--psm 6")
    t2 = pytesseract.image_to_string(img.crop((int(w * 0.84), int(h * 0.10), w, int(h * 0.90))), config="--psm 6")
    return f"{t1}\n{t2}"
  except Exception:
    return ""


def detecter_ut_depuis_texte(texte: str, nom_fichier: str = "") -> str | None:
  blob = f"{texte} {nom_fichier}".upper()
  for pat, ut in [(r"\b(D1|1D|DAILY|JOURNALIER)\b", "1d"), (r"\b(H4|4H)\b", "4h"), (r"\b(H1|1H|60M)\b", "1h"), (r"\b(M30|30M)\b", "30m"), (r"\b(M15|15M)\b", "15m"), (r"\b(M5|5M)\b", "5m"), (r"\b(M1|1M)\b", "1m")]:
    if re.search(pat, blob):
      return ut
  return None


def extraire_prix_candidats_ocr(texte: str, prix_ref: float) -> list[float]:
  if not texte:
    return []
  vals = []
  for b in re.findall(r"\d[\d\s,.]{2,12}\d", texte):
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
  return [v for v in vals if abs(v - prix_ref) / max(prix_ref, 1e-9) < 0.15][:1] if prix_ref > 0 else vals[:1]


def profil_schema_normalise(nom_figure: str) -> np.ndarray:
  x = np.linspace(0.0, 1.0, 36)
  profiles = {
      "Top": ([0.0, 0.25, 0.45, 0.72, 1.0], [0.3, 0.95, 0.55, 0.93, 0.15]),
      "Head & Shoulders": ([0.0, 0.2, 0.35, 0.55, 0.72, 0.85, 1.0], [0.2, 0.72, 0.45, 1.0, 0.45, 0.70, 0.1]),
      "Rising Wedge": ([0.0, 0.35, 0.7, 1.0], [0.25, 0.78, 0.92, 0.35]),
      "Broadening": ([0.0, 0.25, 0.5, 0.75, 1.0], [0.45, 0.72, 0.35, 0.95, 0.15]),
      "Bottom": ([0.0, 0.25, 0.48, 0.75, 1.0], [0.75, 0.1, 0.55, 0.12, 0.9]),
      "Inverted H&S": ([0.0, 0.2, 0.35, 0.55, 0.72, 0.85, 1.0], [0.8, 0.32, 0.55, 0.05, 0.55, 0.34, 0.92]),
      "Falling Wedge": ([0.0, 0.35, 0.7, 1.0], [0.85, 0.32, 0.18, 0.88]),
      "Ascending Triangle": ([0.0, 0.3, 0.55, 0.8, 1.0], [0.2, 0.82, 0.45, 0.82, 0.98]),
      "Descending Triangle": ([0.0, 0.3, 0.55, 0.8, 1.0], [0.85, 0.22, 0.58, 0.22, 0.08]),
  }
  if "Rounding Bottom" in nom_figure:
    return 0.15 + 0.75 * ((x - 0.5) ** 2) * 4.0
  for key, (xp, yp) in profiles.items():
    if key in nom_figure:
      return np.interp(x, xp, yp)
  return np.interp(x, [0.0, 0.4, 0.65, 1.0], [0.15, 0.68, 0.52, 0.95])


def analyser_concepts_smc_video(df: pd.DataFrame) -> dict:
  vide = {"valide": False, "sens": 0, "ssl_sweep": False, "bsl_sweep": False, "fvg_zone": None, "ob_zone": None, "sweep_type": None, "structure_evt": "Neutre", "resume": "SMC indisponible"}
  if not verifier_df_valide(df, min_lignes=16):
    return vide
  opens, highs, lows, closes = df["Open"].to_numpy(dtype=float), df["High"].to_numpy(dtype=float), df["Low"].to_numpy(dtype=float), df["Close"].to_numpy(dtype=float)
  corps = np.abs(closes - opens)
  fvg_zone = None
  for i in range(len(df) - 1, max(2, len(df) - 14), -1):
    if lows[i] > highs[i - 2]:
      fvg_zone = {"sens": 1, "low": float(highs[i - 2]), "high": float(lows[i])}
      break
    if highs[i] < lows[i - 2]:
      fvg_zone = {"sens": -1, "low": float(highs[i]), "high": float(lows[i - 2])}
      break
  ref_high, ref_low = float(np.max(highs[-14:-3])), float(np.min(lows[-14:-3]))
  bsl_sweep, ssl_sweep = bool(np.max(highs[-3:]) > ref_high and closes[-1] < ref_high), bool(np.min(lows[-3:]) < ref_low and closes[-1] > ref_low)
  prev_high, prev_low = float(np.max(highs[-12:-2])), float(np.min(lows[-12:-2]))
  structure_evt = "BOS_BULL" if closes[-1] > prev_high else ("BOS_BEAR" if closes[-1] < prev_low else ("CHoCH_BULL" if ssl_sweep and closes[-1] > closes[-2] else ("CHoCH_BEAR" if bsl_sweep and closes[-1] < closes[-2] else "Neutre")))
  ob_zone = None
  for i in range(len(df) - 3, max(2, len(df) - 18), -1):
    if closes[i] < opens[i] and corps[i] >= float(np.median(corps[max(0, i - 4) : i])) * 0.85 and (float(np.max(highs[i + 1 : min(len(df), i + 5)])) - float(lows[i])) > corps[i] * 1.4:
      ob_zone = {"sens": 1, "low": float(lows[i]), "high": float(highs[i])}
      break
    if closes[i] > opens[i] and corps[i] >= float(np.median(corps[max(0, i - 4) : i])) * 0.85 and (float(highs[i]) - float(np.min(lows[i + 1 : min(len(df), i + 5)]))) > corps[i] * 1.4:
      ob_zone = {"sens": -1, "low": float(lows[i]), "high": float(highs[i])}
      break
  prix = float(closes[-1])
  score_h = (1 if ssl_sweep else 0) + (1 if structure_evt in ("BOS_BULL", "CHoCH_BULL") else 0) + (1 if (fvg_zone and fvg_zone["sens"] == 1 and prix <= fvg_zone["high"] * 1.003) else 0) + (1 if (ob_zone and ob_zone["sens"] == 1 and prix <= ob_zone["high"] * 1.004) else 0) + (1 if (closes[-1] > opens[-1] and closes[-1] >= closes[-2]) else 0)
  score_b = (1 if bsl_sweep else 0) + (1 if structure_evt in ("BOS_BEAR", "CHoCH_BEAR") else 0) + (1 if (fvg_zone and fvg_zone["sens"] == -1 and prix >= fvg_zone["low"] * 0.997) else 0) + (1 if (ob_zone and ob_zone["sens"] == -1 and prix >= ob_zone["low"] * 0.996) else 0) + (1 if (closes[-1] < opens[-1] and closes[-1] <= closes[-2]) else 0)
  sens = 1 if (score_h >= 2 and score_h > score_b) else (-1 if (score_b >= 2 and score_b > score_h) else 0)
  return {"valide": sens != 0, "sens": sens, "ssl_sweep": ssl_sweep, "bsl_sweep": bsl_sweep, "fvg_zone": fvg_zone, "ob_zone": ob_zone, "sweep_type": "BSL_SWEEP" if bsl_sweep else ("SSL_SWEEP" if ssl_sweep else None), "structure_evt": structure_evt, "resume": f"SMC {'Haussier' if sens == 1 else 'Baissier'} ({structure_evt})" if sens != 0 else f"SMC neutre ({structure_evt})"}


def detecter_figure_chartiste(df: pd.DataFrame, seuil_pct: int = 75) -> dict:
  vide = {"nom": "Structure libre", "candidat": "Structure libre", "famille": "Neutre", "sens": 0, "score": 50, "valide": False, "entry_breakout": None, "sl_ref": None, "tp_proj": None, "texte": "Structure libre (50%)"}
  if not verifier_df_valide(df, min_lignes=25):
    return vide
  fen = df.tail(36)
  highs, lows, closes = fen["High"].to_numpy(dtype=float), fen["Low"].to_numpy(dtype=float), fen["Close"].to_numpy(dtype=float)
  amp = max(float(np.max(highs) - np.min(lows)), 1e-9)
  h1, h2 = float(np.max(highs[:18])), float(np.max(highs[18:]))
  l1, l2 = float(np.min(lows[:18])), float(np.min(lows[18:]))
  prix, pente = float(closes[-1]), float(closes[-1] - closes[0])
  regles = [
      (abs(l1 - l2) / amp < 0.07 and prix > (h1 + l1) * 0.5, "Double Bottom", "Bullish Reversal", 1, 84),
      (float(np.min(lows[-6:])) >= l1 * 0.996 and prix > l2, "Triple Bottom", "Bullish Reversal", 1, 82),
      (l2 > l1 and prix > (h1 + h2) * 0.48 and pente > 0, "Inverted H&S", "Bullish Reversal", 1, 81),
      (h2 < h1 - amp * 0.05 and l2 < l1 and pente >= -amp * 0.15, "Falling Wedge", "Bullish Reversal", 1, 79),
      (abs(h1 - h2) / amp < 0.07 and prix < (h1 + l1) * 0.5, "Double Top", "Bearish Reversal", -1, 84),
      (float(np.max(highs[-6:])) <= h1 * 1.004 and prix < h2, "Triple Top", "Bearish Reversal", -1, 82),
      (h2 < h1 and prix < (l1 + l2) * 0.52 and pente < 0, "Head & Shoulders", "Bearish Reversal", -1, 81),
      (h2 > h1 and l2 > l1 + amp * 0.05 and pente <= amp * 0.15, "Rising Wedge", "Bearish Reversal", -1, 79),
      (abs(h1 - h2) / amp < 0.06 and l2 > l1 + amp * 0.04, "Ascending Triangle", "Bullish Continuation", 1, 80),
      (h2 < h1 and l2 > l1 and pente > 0, "Bullish Symmetrical Triangle", "Bullish Continuation", 1, 78),
      (h2 < h1 and l2 < l1 and pente > 0, "Bullish Flag", "Bullish Continuation", 1, 80),
      (h2 < h1 and l2 > l1 + amp * 0.02 and pente >= 0, "Bullish Wedge", "Bullish Continuation", 1, 77),
      (abs(l1 - l2) / amp < 0.06 and h2 < h1 - amp * 0.04, "Descending Triangle", "Bearish Continuation", -1, 80),
      (h2 < h1 and l2 > l1 and pente < 0, "Bearish Symmetrical Triangle", "Bearish Continuation", -1, 78),
      (h2 > h1 and l2 > l1 and pente < 0, "Bearish Flag", "Bearish Continuation", -1, 80),
      (h2 > h1 and l2 < l1 - amp * 0.02 and pente <= 0, "Bearish Wedge", "Bearish Continuation", -1, 77),
  ]
  for cond, nom, famille, sens, score in regles:
    if cond:
      sl_ref = min(l1, l2, float(np.min(lows[-5:]))) if sens == 1 else max(h1, h2, float(np.max(highs[-5:])))
      tp_proj = prix + amp * 0.85 if sens == 1 else max(0.0001, prix - amp * 0.85)
      valide = score >= int(seuil_pct)
      return {"nom": nom if valide else "Structure libre", "candidat": nom, "famille": famille, "sens": sens, "score": score, "valide": valide, "entry_breakout": prix, "sl_ref": sl_ref, "tp_proj": tp_proj, "texte": f"{nom} ({famille} — {score}%)"}
  return vide


def analyser_setup_3_bougies(df: pd.DataFrame) -> dict:
  vide = {"valide": False, "sens": 0, "stop_meche": None, "objectif_2r": None, "points": [], "resume": "3B neutre"}
  if not verifier_df_valide(df, min_lignes=10):
    return vide
  opens, highs, lows, closes, idx = df["Open"].to_numpy(dtype=float), df["High"].to_numpy(dtype=float), df["Low"].to_numpy(dtype=float), df["Close"].to_numpy(dtype=float), df.index
  creux_ref = float(np.min(lows[-9:-3]))
  if lows[-3] < creux_ref and closes[-2] > creux_ref and closes[-1] > opens[-1] and closes[-1] > highs[-2]:
    stop_m = min(float(lows[-3]), float(lows[-2]), float(lows[-1]))
    return {"valide": True, "sens": 1, "stop_meche": stop_m, "objectif_2r": float(closes[-1]) + 2.0 * max(float(closes[-1]) - stop_m, 1e-9), "points": [{"x": idx[-3], "y": float(lows[-3]), "label": "1"}, {"x": idx[-2], "y": float(lows[-2]), "label": "2"}, {"x": idx[-1], "y": float(closes[-1]), "label": "3"}], "resume": "3B haussier (2.0R)"}
  sommet_ref = float(np.max(highs[-9:-3]))
  if highs[-3] > sommet_ref and closes[-2] < sommet_ref and closes[-1] < opens[-1] and closes[-1] < lows[-2]:
    stop_m = max(float(highs[-3]), float(highs[-2]), float(highs[-1]))
    return {"valide": True, "sens": -1, "stop_meche": stop_m, "objectif_2r": max(0.0001, float(closes[-1]) - 2.0 * max(stop_m - float(closes[-1]), 1e-9)), "points": [{"x": idx[-3], "y": float(highs[-3]), "label": "1"}, {"x": idx[-2], "y": float(highs[-2]), "label": "2"}, {"x": idx[-1], "y": float(closes[-1]), "label": "3"}], "resume": "3B baissier (2.0R)"}
  return vide


def analyser_trendline_regles(df: pd.DataFrame) -> dict:
  vide = {"valide": False, "sens": 0, "touches": 0, "rejet_3e": False, "cassure_corps": False, "x": [], "y": [], "resume": "TL neutre"}
  if not verifier_df_valide(df, min_lignes=20):
    return vide
  fen = df.tail(45)
  highs, lows, opens, closes, idx = fen["High"].to_numpy(dtype=float), fen["Low"].to_numpy(dtype=float), fen["Open"].to_numpy(dtype=float), fen["Close"].to_numpy(dtype=float), fen.index
  sw_l = [i for i in range(1, len(fen) - 1) if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]]
  sw_h = [i for i in range(1, len(fen) - 1) if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]]

  def _eval(pts, hausse):
    if len(pts) < 2:
      return {**vide, "sens": 1 if hausse else -1}
    i1, i2 = pts[-2], pts[-1]
    if i2 == i1:
      return {**vide, "sens": 1 if hausse else -1}
    y1, y2 = (float(lows[i1]), float(lows[i2])) if hausse else (float(highs[i1]), float(highs[i2]))
    ligne = y1 + ((y2 - y1) / float(i2 - i1)) * (np.arange(len(fen), dtype=float) - i1)
    tol = max(float(np.max(highs) - np.min(lows)) * 0.015, abs(closes[-1]) * 0.0008)
    serie = lows if hausse else highs
    touches = int(np.sum(np.abs(serie[:-1] - ligne[:-1]) <= tol))
    coupe = bool(np.any((np.minimum(opens[:-1], closes[:-1]) < ligne[:-1] - tol * 0.5) if hausse else (np.maximum(opens[:-1], closes[:-1]) > ligne[:-1] + tol * 0.5)))
    cassure = bool((min(opens[-1], closes[-1]) < ligne[-1] - tol * 0.5) if hausse else (max(opens[-1], closes[-1]) > ligne[-1] + tol * 0.5))
    corps = max(abs(closes[-1] - opens[-1]), 1e-9)
    meche = (min(opens[-1], closes[-1]) - lows[-1]) if hausse else (highs[-1] - max(opens[-1], closes[-1]))
    rejet = bool(abs(serie[-1] - ligne[-1]) <= tol * 1.6 and meche >= corps * 1.3 and ((closes[-1] >= opens[-1]) if hausse else (closes[-1] <= opens[-1])))
    return {"valide": touches >= 3 and not coupe, "sens": 1 if hausse else -1, "touches": touches, "rejet_3e": rejet, "cassure_corps": cassure, "x": list(idx), "y": [float(v) for v in ligne], "resume": f"{'Hausse' if hausse else 'Baisse'} — {touches} touches"}

  rh, rb = _eval(sw_l, True), _eval(sw_h, False)
  return rh if rh["touches"] >= rb["touches"] else rb


def normaliser_plan_avec_video_et_veille(
    est_hausse: bool, prix_act: float, entree: float, stop: float,
    tp1: float, tp2: float, tp3: float,
    vp_veille: dict | None = None, frvp_struct: dict | None = None,
    smc_video: dict | None = None, setup_3b: dict | None = None,
    fusion_info: dict | None = None,
) -> tuple[float, float, float, float, float, float, str]:
  prix_act = max(float(prix_act), 1e-9)
  vp, frvp, smc, s3b, fus = vp_veille or {}, frvp_struct or {}, smc_video or {}, setup_3b or {}, fusion_info or {}
  moy = vp.get("moy_veille") or {}
  mid_j1 = moy.get("mid_j1")
  val_j1, vah_j1, poc_j1, high_j1, low_j1 = vp.get("val"), vp.get("vah"), vp.get("poc"), vp.get("high_j1"), vp.get("low_j1")
  poc_struct = frvp.get("poc_structure")
  sens_cible = 1 if est_hausse else -1
  valide_video = bool((smc.get("valide") and smc.get("sens") == sens_cible) or (s3b.get("valide") and s3b.get("sens") == sens_cible) or (fus.get("valide") and fus.get("sens") == sens_cible) or (vp.get("valide") and vp.get("rejet_sens") == sens_cible) or (frvp.get("valide") and frvp.get("rejet_poc")))
  if est_hausse:
    entree_n = float(entree)
    if isinstance(poc_struct, (int, float)) and 0 < float(poc_struct) <= prix_act * 1.003 and frvp.get("rejet_poc"):
      entree_n = float(poc_struct)
    elif isinstance(val_j1, (int, float)) and val_j1 > 0 and isinstance(mid_j1, (int, float)) and prix_act <= mid_j1:
      entree_n = min(entree_n, prix_act)
    stop_n = float(stop)
    if stop_n >= entree_n:
      stop_n = max(1e-9, entree_n - max(abs(float(tp1) - entree_n) * 0.5, prix_act * 0.0025))
    if isinstance(low_j1, (int, float)) and 0 < float(low_j1) < entree_n:
      stop_n = min(stop_n, float(low_j1))
    cibles_haut = [float(v) for v in (poc_j1, vah_j1, high_j1, frvp.get("swing_high"), tp1, tp2, tp3) if isinstance(v, (int, float)) and float(v) > entree_n]
    tp3_n = max(cibles_haut) if cibles_haut else entree_n + max(entree_n - stop_n, prix_act * 0.004) * 1.8
    return entree_n, stop_n, entree_n + (tp3_n - entree_n) * 0.40, entree_n + (tp3_n - entree_n) * 0.72, tp3_n, tp3_n, ("Vidéo Fusion/FRVP OK" if valide_video else "Moy. séance réf.")
  entree_n = max(float(entree), prix_act)
  if isinstance(poc_struct, (int, float)) and float(poc_struct) >= prix_act * 0.997 and frvp.get("rejet_poc"):
    entree_n = float(poc_struct)
  elif isinstance(vah_j1, (int, float)) and vah_j1 > 0 and isinstance(mid_j1, (int, float)) and prix_act >= mid_j1:
    entree_n = max(entree_n, prix_act)
  stop_n = float(stop)
  if stop_n <= entree_n:
    stop_n = entree_n + max(abs(entree_n - float(tp1)) * 0.5, prix_act * 0.0025)
  if isinstance(high_j1, (int, float)) and float(high_j1) > entree_n:
    stop_n = max(stop_n, float(high_j1))
  cibles_bas = [float(v) for v in (poc_j1, val_j1, low_j1, frvp.get("swing_low"), tp1, tp2, tp3) if isinstance(v, (int, float)) and 0 < float(v) < entree_n]
  tp3_n = min(cibles_bas) if cibles_bas else max(1e-9, entree_n - max(stop_n - entree_n, prix_act * 0.004) * 1.8)
  return entree_n, stop_n, entree_n - (entree_n - tp3_n) * 0.40, entree_n - (entree_n - tp3_n) * 0.72, tp3_n, tp3_n, ("Vidéo Fusion/FRVP OK" if valide_video else "Moy. séance réf.")


def _clamp_y(y: int, h: int, margin_top: int, margin_bot: int = 24) -> int:
  return max(margin_top, min(h - margin_bot, int(y)))


def trancher_verdict_unique(cible: dict, spread_val: float = 0.0, mode_actif: bool = False) -> dict:
  est_hausse = bool(cible["est_hausse"])
  sens_txt = "ACHETER" if est_hausse else "VENDRE"
  statut_sv = str(cible.get("suivi_virtuel", {}).get("statut", ""))
  if cible.get("invalidation_touchee") or "PERDU" in statut_sv:
    return {"verdict": "PERDU / STOP", "short": "PERDU", "couleur": "#ef4444", "symbole_pt": "x", "raison": "Stop touché"}
  if cible.get("tp3_franchi") or "GAGNÉ" in statut_sv:
    return {"verdict": "GAGNÉ (TP3 ✓)", "short": "GAGNÉ", "couleur": "#10b981", "symbole_pt": "star", "raison": "TP3 atteint"}
  gain_brut = abs(float(cible["tp1"]) - float(cible["entree"]))
  spread_ok = (gain_brut > float(spread_val) * 0.4) if (mode_actif and spread_val > 0) else (gain_brut > float(spread_val) * 1.2 if spread_val > 0 else True)
  aligne_1d = True if mode_actif else (cible.get("alignement_txt") != "CONTRE-SENS (1j)")
  timing_ok = bool(cible.get("timing_info", {}).get("bon_moment") or (mode_actif and cible.get("signal_valide_prix", True)))
  if cible.get("signal_confirme") and timing_ok and spread_ok and (aligne_1d or cible.get("liq", {}).get("retournement_rapide")):
    return {"verdict": sens_txt, "short": sens_txt, "couleur": "#10b981" if est_hausse else "#ef4444", "symbole_pt": "triangle-up" if est_hausse else "triangle-down", "raison": "Mode actif : setup validé" if mode_actif else "Sens, timing et structure alignés"}
  return {"verdict": "ATTENDRE", "short": "ATTENDRE", "couleur": "#f59e0b", "symbole_pt": "diamond", "raison": "En attente de confirmation"}


def annoter_capture_xtb(img: Image.Image, biais: int, plan_visuel: dict | None = None) -> Image.Image:
  canvas = img.copy().convert("RGBA")
  w, h = canvas.size
  overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  draw = ImageDraw.Draw(overlay)
  verdict_short = plan_visuel.get("verdict_short", "ATTENDRE") if plan_visuel else ("ACHETER" if biais == 1 else ("VENDRE" if biais == -1 else "ATTENDRE"))
  verdict_fr = plan_visuel.get("verdict_fr", verdict_short) if plan_visuel else verdict_short
  col_main = (16, 185, 129, 240) if verdict_short in ("ACHETER", "GAGNÉ") else ((239, 68, 68, 240) if verdict_short in ("VENDRE", "PERDU") else (245, 158, 11, 240))
  box_h = max(56, min(88, int(h * 0.12)))
  x_start, x_right = max(12, int(w * 0.50)), min(w - 14, int(w * 0.94))
  y_zone_top, y_zone_bot = _clamp_y(int(h * 0.16), h, box_h + 14), _clamp_y(int(h * 0.88), h, box_h + 74, margin_bot=14)
  draw.rectangle([x_start, y_zone_top, x_right, y_zone_bot], fill=(col_main[0], col_main[1], col_main[2], 40), outline=col_main, width=2)
  font = ImageFont.load_default()
  draw.rectangle([10, 8, w - 10, 8 + box_h], fill=(11, 15, 23, 235), outline=col_main, width=2)
  draw.text((20, 18), f"VERDICT : {verdict_fr}"[:118], fill=(241, 245, 249, 255), font=font)
  if plan_visuel:
    draw.text((20, 40), f"Entrée {formater_prix(plan_visuel['entree'])} | SL {formater_prix(plan_visuel['stop'])} | TP1 {formater_prix(plan_visuel['tp1'])}"[:118], fill=(148, 163, 184, 255), font=font)
  return Image.alpha_composite(canvas, overlay).convert("RGB")


def analyser_capture_locale(fichier_img, plan_visuel: dict | None = None, prix_ref: float = 0.0) -> dict | None:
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
    v_short = plan_visuel.get("verdict_short", "ATTENDRE") if plan_visuel else "ATTENDRE"
    biais = 1 if v_short in ("ACHETER", "GAGNÉ") else (-1 if v_short in ("VENDRE", "PERDU") else 0)
    return {"empreinte": empreinte, "nom": nom_fich, "biais": biais, "ut_detectee": ut_detectee, "prix_ocr": prix_ocr_list[0] if prix_ocr_list else None, "image_annotee": annoter_capture_xtb(img, biais, plan_visuel)}
  except Exception:
    return None


def obtenir_ajustement_auto(cle_mem: str) -> dict:
  aj = st.session_state.ajustements_auto.setdefault(
      cle_mem,
      {"mult_stop_bonus": 0.0, "mult_tp1_bonus": 0.0, "entree_factor": 1.0, "dernier_ajustement": "Stable", "wins": 0, "losses": 0, "bt_essais": 0, "bt_tp1_pct": 0.0, "bt_stop_pct": 0.0},
  )
  aj.setdefault("entree_factor", 1.0)
  aj.setdefault("dernier_ajustement", "Stable")
  return aj


def auditer_bougies_graphique(df: pd.DataFrame, mult_stop_base: float, est_hausse_ref: bool | None = None, seuil_atr_stop: float = 0.85) -> dict:
  if not verifier_df_valide(df, min_lignes=25):
    return {"essais": 0, "gagnes": 0, "perdus": 0, "taux_reussite": 0.0, "stop_trop_court": 0, "mauvaise_entree": 0, "marqueurs": []}
  opens, highs, lows, closes, idx_arr = df["Open"].to_numpy(dtype=float), df["High"].to_numpy(dtype=float), df["Low"].to_numpy(dtype=float), df["Close"].to_numpy(dtype=float), df.index
  atr_s = AverageTrueRange(high=df["High"], low=df["Low"], close=df["Close"], window=min(14, len(df))).average_true_range()
  essais = gagnes = perdus = stop_trop_court = mauvaise_entree = 0
  marqueurs = []
  for i in range(max(14, len(df) - 90), len(df) - 6):
    atr_i = float(atr_s.iloc[i]) if pd.notna(atr_s.iloc[i]) and atr_s.iloc[i] > 0 else closes[i] * 0.01
    hausse_i = bool(closes[i] >= opens[i]) if est_hausse_ref is None else bool(est_hausse_ref)
    entree_i = float(closes[i])
    dist_stop = max(atr_i * mult_stop_base, entree_i * 0.0025)
    stop_i = max(0.0001, entree_i - dist_stop) if hausse_i else entree_i + dist_stop
    cible_tp1 = max(float(np.max(highs[max(0, i - 2) : i + 2])) - entree_i, atr_i * 0.65)
    tp1_i = entree_i + cible_tp1 if hausse_i else max(0.0001, entree_i - cible_tp1)
    entree_ok = (closes[i] >= opens[i]) if hausse_i else (closes[i] <= opens[i])
    stop_assez_loin = dist_stop >= atr_i * seuil_atr_stop
    essais += 1
    issue, sortie_x, sortie_y = "EN_COURS", idx_arr[min(len(df) - 1, i + 6)], entree_i
    for j in range(i + 1, min(len(df), i + 7)):
      hit_tp, hit_sl = (highs[j] >= tp1_i) if hausse_i else (lows[j] <= tp1_i), (lows[j] <= stop_i) if hausse_i else (highs[j] >= stop_i)
      if hit_tp or hit_sl:
        sortie_x = idx_arr[j]
        if hit_tp:
          issue, gagnes, sortie_y = "GAGNÉ", gagnes + 1, tp1_i
        else:
          perdus, sortie_y = perdus + 1, stop_i
          if not stop_assez_loin:
            issue, stop_trop_court = "PERDU_SL_COURT", stop_trop_court + 1
          elif not entree_ok:
            issue, mauvaise_entree = "PERDU_ENTREE", mauvaise_entree + 1
          else:
            issue = "PERDU"
        break
    if issue != "EN_COURS":
      marqueurs.append({"x": idx_arr[i], "y": entree_i, "sortie_x": sortie_x, "sortie_y": sortie_y, "issue": issue})
  return {"essais": essais, "gagnes": gagnes, "perdus": perdus, "taux_reussite": round((gagnes / essais) * 100.0, 1) if essais else 0.0, "stop_trop_court": stop_trop_court, "mauvaise_entree": mauvaise_entree, "marqueurs": marqueurs[-18:]}


def affiner_prochaine_bougie(cle_mem: str, audit_g1: dict, audit_g2: dict, prix_act: float, entree_base: float, est_hausse: bool) -> dict:
  aj = obtenir_ajustement_auto(cle_mem)
  sl_courts = int(audit_g1.get("stop_trop_court", 0)) + int(audit_g2.get("stop_trop_court", 0))
  entrees_ko = int(audit_g1.get("mauvaise_entree", 0)) + int(audit_g2.get("mauvaise_entree", 0))
  essais = int(audit_g1.get("essais", 0)) + int(audit_g2.get("essais", 0))
  motif = []
  if essais > 0 and sl_courts >= max(2, int(essais * 0.2)):
    aj["mult_stop_bonus"] = float(np.clip(float(aj.get("mult_stop_bonus", 0.0)) + 0.15, -0.25, 0.80))
    motif.append("SL élargi (+0.15 ATR)")
  if essais > 0 and entrees_ko >= max(2, int(essais * 0.2)):
    aj["entree_factor"] = float(np.clip(float(aj.get("entree_factor", 1.0)) - 0.20, 0.25, 1.20))
    motif.append("Entrée rapprochée")
  entree_affine = prix_act + (entree_base - prix_act) * float(aj["entree_factor"])
  if est_hausse and entree_affine < prix_act * 0.995:
    entree_affine = prix_act
  if (not est_hausse) and entree_affine > prix_act * 1.005:
    entree_affine = prix_act
  aj["dernier_ajustement"] = " | ".join(motif) if motif else "Stable"
  sauvegarder_memoire_disque()
  return {"entree_affine": float(entree_affine), "mult_stop_bonus": float(aj["mult_stop_bonus"]), "entree_factor": float(aj["entree_factor"]), "resume": aj["dernier_ajustement"]}


def executer_essais_historiques(cle_mem: str, df_graph: pd.DataFrame, mult_stop_base: float) -> dict:
  if not verifier_df_valide(df_graph, min_lignes=25):
    return {"essais": 0, "tp1_pct": 0.0, "stop_pct": 0.0, "marqueurs": []}
  cle_bt = f"{cle_mem}|{len(df_graph)}|{str(df_graph.index[-1])}|{round(float(df_graph['Close'].iloc[-1]), 2)}"
  if cle_bt in st.session_state.backtest_cache:
    return st.session_state.backtest_cache[cle_bt]
  opens, highs, lows, closes, idx_arr = df_graph["Open"].to_numpy(dtype=float), df_graph["High"].to_numpy(dtype=float), df_graph["Low"].to_numpy(dtype=float), df_graph["Close"].to_numpy(dtype=float), df_graph.index
  aj = obtenir_ajustement_auto(cle_mem)
  mult_tp1 = float(np.clip(1.0 + float(aj.get("mult_tp1_bonus", 0.0)), 0.55, 1.35))
  atr_s = AverageTrueRange(high=df_graph["High"], low=df_graph["Low"], close=df_graph["Close"], window=min(14, len(df_graph))).average_true_range()
  essais = tp1_ok = stop_ok = 0
  marqueurs = []
  for i in range(max(14, len(df_graph) - 90), len(df_graph) - 6):
    atr_i = float(atr_s.iloc[i]) if pd.notna(atr_s.iloc[i]) and atr_s.iloc[i] > 0 else closes[i] * 0.01
    hausse_i = bool(closes[i] >= opens[i])
    entree_i = float(closes[i])
    stop_dist = max(atr_i * mult_stop_base, entree_i * 0.0025)
    tp1_i = entree_i + max(float(np.max(highs[max(0, i - 2) : i + 2])) - entree_i, atr_i * 0.65) * mult_tp1 if hausse_i else max(0.0001, entree_i - max(entree_i - float(np.min(lows[max(0, i - 2) : i + 2])), atr_i * 0.65) * mult_tp1)
    stop_i = max(0.0001, entree_i - stop_dist) if hausse_i else entree_i + stop_dist
    essais += 1
    for j in range(i + 1, min(len(df_graph), i + 7)):
      hit_tp, hit_sl = (highs[j] >= tp1_i) if hausse_i else (lows[j] <= tp1_i), (lows[j] <= stop_i) if hausse_i else (highs[j] >= stop_i)
      if hit_tp or hit_sl:
        tp1_ok += int(hit_tp)
        stop_ok += int(hit_sl)
        marqueurs.append({"x": idx_arr[i], "y": entree_i, "sortie_x": idx_arr[j], "sortie_y": tp1_i if hit_tp else stop_i, "issue": "GAGNÉ" if hit_tp else "PERDU"})
        break
  res = {"essais": essais, "tp1_pct": round((tp1_ok / essais) * 100.0, 1) if essais else 0.0, "stop_pct": round((stop_ok / essais) * 100.0, 1) if essais else 0.0, "marqueurs": marqueurs[-14:]}
  aj.update({"bt_essais": essais, "bt_tp1_pct": res["tp1_pct"], "bt_stop_pct": res["stop_pct"]})
  sauvegarder_memoire_disque()
  st.session_state.backtest_cache[cle_bt] = res
  return res


def analyser_structure_smc(df: pd.DataFrame) -> dict:
  highs, lows = df["High"].to_numpy(dtype=float), df["Low"].to_numpy(dtype=float)
  n = len(df)
  pics_idx = [i for i in range(max(1, n - 50), n - 1) if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]]
  creux_idx = [i for i in range(max(1, n - 50), n - 1) if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]]
  label, biais = "Range (sommets/creux égaux)", None
  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    h_prev, h_last = float(highs[pics_idx[-2]]), float(highs[pics_idx[-1]])
    l_prev, l_last = float(lows[creux_idx[-2]]), float(lows[creux_idx[-1]])
    if h_last > h_prev and l_last > l_prev:
      label, biais = "Haussière (HH/HL)", True
    elif h_last < h_prev and l_last < l_prev:
      label, biais = "Baissière (LH/LL)", False
  return {"pics_idx": pics_idx, "creux_idx": creux_idx, "structure_label": label, "biais_structure": biais}


def calculer_liquidite_et_structure(df: pd.DataFrame, prix_act: float, atr_v: float, seuil_schema_pct: int = 75) -> dict:
  highs, lows, closes, opens = df["High"].to_numpy(dtype=float), df["Low"].to_numpy(dtype=float), df["Close"].to_numpy(dtype=float), df["Open"].to_numpy(dtype=float)
  n = len(df)
  smc = analyser_structure_smc(df)
  marge = max(atr_v * 0.25, prix_act * 0.001)
  bsl = sorted([float(highs[i]) for i in smc["pics_idx"] if float(highs[i]) > prix_act + marge])[:3]
  ssl = sorted([float(lows[i]) for i in smc["creux_idx"] if float(lows[i]) < prix_act - marge], reverse=True)[:3]
  pas = max(atr_v * 0.65, prix_act * 0.002)
  while len(bsl) < 3:
    bsl.append((bsl[-1] if bsl else prix_act) + pas * (0.75 + 0.45 * len(bsl)))
  while len(ssl) < 3:
    ssl.append(max(0.0001, (ssl[-1] if ssl else prix_act) - pas * (0.75 + 0.45 * len(ssl))))
  ema_21 = float(EMAIndicator(close=df["Close"], window=min(21, n)).ema_indicator().iloc[-1])
  ema_50 = float(EMAIndicator(close=df["Close"], window=min(50, n)).ema_indicator().iloc[-1])
  rsi_act = float(RSIIndicator(close=df["Close"], window=14).rsi().iloc[-1])
  pente_3 = float(closes[-1] - closes[-3]) if n >= 3 else 0.0
  verts_4 = int(np.sum(closes[-4:] >= opens[-4:])) if n >= 4 else 2
  score_h = (2 if pente_3 > 0 else 0) + (2 if verts_4 >= 3 else 0) + (1 if ema_21 >= ema_50 else 0) + (1 if rsi_act >= 50 else 0) + (2 if smc["biais_structure"] is True else 0)
  score_b = (2 if pente_3 < 0 else 0) + (2 if verts_4 <= 1 else 0) + (1 if ema_21 <= ema_50 else 0) + (1 if rsi_act <= 50 else 0) + (2 if smc["biais_structure"] is False else 0)
  fig = detecter_figure_chartiste(df, seuil_pct=seuil_schema_pct)
  sens_brut = (fig["sens"] == 1) if (fig["valide"] and fig["sens"] != 0) else (bool(smc["biais_structure"]) if smc["biais_structure"] is not None else (score_h >= score_b))
  fen = df.tail(min(len(df), 60))
  amp = max(float(fen["High"].max()) - float(fen["Low"].min()), 1e-9)
  return {
      "bsl": bsl, "ssl": ssl, "fib_info": {"eq_50": float(fen["Low"].min()) + 0.5 * amp},
      "vwap": float(((df["High"] + df["Low"] + df["Close"]) / 3.0).rolling(min(24, n), min_periods=1).mean().iloc[-1]),
      "structure_label": smc["structure_label"], "biais_structure": smc["biais_structure"],
      "figure_match": fig, "schema_valide": fig["valide"], "figure_txt": fig["texte"],
      "sens_brut": sens_brut, "retournement_rapide": abs(score_h - score_b) >= 2,
      "structure_txt": f"{smc['structure_label']} | {fig['texte']}",
      "haut_recent": float(np.max(highs[-3:])), "bas_recent": float(np.min(lows[-3:])),
  }


def mettre_a_jour_trade_virtuel(cle_plan, cle_mem, symbole, horizon_txt, est_hausse, entree_v, stop_v, tp1_v, tp2_v, tp3_v, prix_v, haut_rapide, bas_rapide):
  aj = obtenir_ajustement_auto(cle_mem)
  tv = st.session_state.trades_virtuels.get(cle_plan)
  if tv is None or tv["statut"] in ("GAGNÉ (TP3)", "PERDU (STOP)"):
    tv = {"id": f"{symbole}-{horizon_txt}-{heure_paris_maintenant()}", "symbole": symbole, "horizon": horizon_txt, "sens": "ACHETER" if est_hausse else "VENDRE", "est_hausse": est_hausse, "entree": entree_v, "stop": stop_v, "tp1": tp1_v, "tp2": tp2_v, "tp3": tp3_v, "statut": "EN ATTENTE D'ENTRÉE", "entree_touchee": False, "maj": heure_paris_maintenant()}
    st.session_state.trades_virtuels[cle_plan] = tv
  if tv["est_hausse"]:
    if not tv["entree_touchee"] and (prix_v <= tv["entree"] or bas_rapide <= tv["entree"]):
      tv["entree_touchee"], tv["statut"] = True, "EN COURS"
    if tv["entree_touchee"] and (prix_v >= tv["tp3"] or haut_rapide >= tv["tp3"]):
      tv["statut"] = "GAGNÉ (TP3)"
      aj["wins"] += 1
      ajouter_entree_journal({"Heure": heure_paris_maintenant(), "Actif": symbole, "Sens": "ACHETER", "Résultat": "GAGNÉ TP3 ✓"})
    elif tv["entree_touchee"] and (prix_v <= tv["stop"] or bas_rapide <= tv["stop"]):
      tv["statut"] = "PERDU (STOP)"
      aj["losses"] += 1
      ajouter_entree_journal({"Heure": heure_paris_maintenant(), "Actif": symbole, "Sens": "ACHETER", "Résultat": "PERDU STOP 🛑"})
  else:
    if not tv["entree_touchee"] and (prix_v >= tv["entree"] or haut_rapide >= tv["entree"]):
      tv["entree_touchee"], tv["statut"] = True, "EN COURS"
    if tv["entree_touchee"] and (prix_v <= tv["tp3"] or bas_rapide <= tv["tp3"]):
      tv["statut"] = "GAGNÉ (TP3)"
      aj["wins"] += 1
      ajouter_entree_journal({"Heure": heure_paris_maintenant(), "Actif": symbole, "Sens": "VENDRE", "Résultat": "GAGNÉ TP3 ✓"})
    elif tv["entree_touchee"] and (prix_v >= tv["stop"] or haut_rapide >= tv["stop"]):
      tv["statut"] = "PERDU (STOP)"
      aj["losses"] += 1
      ajouter_entree_journal({"Heure": heure_paris_maintenant(), "Actif": symbole, "Sens": "VENDRE", "Résultat": "PERDU STOP 🛑"})
  return {**tv, **aj}


def _appliquer_calage_auto(symbole: str, prix_saisi: float, prix_yahoo: float) -> None:
  if prix_saisi <= 0.0 or prix_yahoo <= 0.0:
    return
  info_cal = {"prix": float(prix_saisi), "offset": float(prix_saisi - prix_yahoo), "heure": heure_paris_maintenant()}
  st.session_state.alignement_direct[symbole] = info_cal
  st.session_state.dernier_alignement_log[symbole] = info_cal
  st.session_state.dernier_calcul_actif.pop(symbole, None)
  sauvegarder_memoire_disque()


def construire_bande_niveaux(cible: dict) -> str:
  est_hausse, entree, stop, tp3, prix = bool(cible["est_hausse"]), float(cible["entree"]), float(cible["stop"]), float(cible["tp3"]), float(cible["prix"])
  borne_bas, borne_haut = min(stop, entree, tp3, prix), max(stop, entree, tp3, prix)
  amp = max(borne_haut - borne_bas, 1e-9)
  pct = lambda v: max(0.0, min(100.0, ((v - borne_bas) / amp) * 100.0))
  p_stop, p_entree, p_tp3, p_prix = pct(stop), pct(entree), pct(tp3), pct(prix)
  stop_left, stop_width = (p_stop, max(1.0, p_entree - p_stop)) if est_hausse else (p_entree, max(1.0, p_stop - p_entree))
  tp_left, tp_width = (p_entree, max(1.0, p_tp3 - p_entree)) if est_hausse else (p_tp3, max(1.0, p_entree - p_tp3))
  return (
      '<div class="bande-wrap">'
      f'<div class="bande-stop" style="left:{stop_left:.1f}%;width:{stop_width:.1f}%;"></div>'
      f'<div class="bande-tp" style="left:{tp_left:.1f}%;width:{tp_width:.1f}%;"></div>'
      f'<div class="bande-curseur" style="left:{p_prix:.1f}%;"></div>'
      "</div>"
      '<div class="bande-legend">'
      f'<span>SL {formater_prix(stop)}</span><span>Entrée {formater_prix(entree)}</span>'
      f'<span>TP1 {formater_prix(cible["tp1"])}</span><span>TP2 {formater_prix(cible["tp2"])}</span>'
      f'<span>TP3 / Sortie {formater_prix(tp3)}</span></div>'
  )


def construire_carte_niveaux(cible: dict, titre_gauche: str, avec_journee: bool = False) -> str:
  v_info = cible["verdict_info"]
  frvp = cible.get("frvp_struct", {})
  poc_frvp_txt = formater_prix(frvp["poc_structure"]) if frvp.get("poc_structure") is not None else "N/A"
  chips_extra = ""
  if avec_journee:
    vp = cible.get("vp_veille", {})
    if vp.get("valide"):
      sens_j = "HAUSSE" if cible.get("est_hausse") else "BAISSE"
      moy = vp.get("moy_veille") or {}
      mid_txt = formater_prix(moy["mid_j1"]) if moy.get("mid_j1") is not None else "N/A"
      note_plan = cible.get("note_plan", "")
      sens_txt = "Structure HH/HL → retracement POC/VAL → acheter & viser haut (VAH / TP3)" if cible.get("est_hausse") else "Structure LH/LL → retracement POC/VAH → vendre & viser bas (VAL / TP3)"
      chips_extra = (
          '<div class="chips">'
          f'<div class="chip">📅 <b>Séance réf. :</b> {vp["date_veille"]}</div>'
          f'<div class="chip">📊 <b>Sens journée :</b> {sens_j}</div>'
          f'<div class="chip">🎯 <b>POC FRVP :</b> {poc_frvp_txt}</div>'
          f'<div class="chip">⚖️ <b>Moy. réf. :</b> {mid_txt}</div>'
          f'<div class="chip">🧲 <b>POC réf. :</b> {formater_prix(vp["poc"])}</div>'
          f'<div class="chip">📈 <b>VAH réf. :</b> {formater_prix(vp["vah"])}</div>'
          f'<div class="chip">📉 <b>VAL réf. :</b> {formater_prix(vp["val"])}</div>'
          f'<div class="chip">🔺 <b>Haut réf. :</b> {formater_prix(vp["high_j1"])}</div>'
          f'<div class="chip">🔻 <b>Bas réf. :</b> {formater_prix(vp["low_j1"])}</div>'
          "</div>"
          f'<div style="font-size:0.84rem;color:#93c5fd;margin-top:6px;">💡 <b>Idée vidéo + séance réf. :</b> {sens_txt}{" • <b>" + note_plan + "</b>" if note_plan else ""}</div>'
      )
  return (
      '<div class="box-chart-hdr">'
      f'<b>{titre_gauche}</b> • <span style="color:{v_info["couleur"]};font-weight:700;">VERDICT : {v_info["verdict"]}</span>'
      '<div class="chips">'
      f'<div class="chip">🎯 <b>Entrée :</b> {formater_prix(cible["entree"])}</div>'
      f'<div class="chip">🧲 <b>POC FRVP :</b> {poc_frvp_txt}</div>'
      f'<div class="chip">🚪 <b>Sortie :</b> {formater_prix(cible["sortie"])}</div>'
      f'<div class="chip">🛑 <b>Stop :</b> {formater_prix(cible["stop"])}</div>'
      f'<div class="chip">🎯 <b>TP1 :</b> {formater_prix(cible["tp1"])}</div>'
      f'<div class="chip">🔁 <b>TP2 :</b> {formater_prix(cible["tp2"])}</div>'
      f'<div class="chip">⚡ <b>TP3 :</b> {formater_prix(cible["tp3"])}</div>'
      f'</div>{chips_extra}{construire_bande_niveaux(cible)}</div>'
  )


def construire_decision_simple(cible: dict) -> dict:
  est_hausse = bool(cible["est_hausse"])
  sens_cible = 1 if est_hausse else -1
  vp, frvp, smc, s3b, tl, fus = cible.get("vp_veille", {}), cible.get("frvp_struct", {}), cible.get("smc_video", {}), cible.get("setup_3b", {}), cible.get("trendline", {}), cible.get("fusion_info", {})
  fig = cible.get("liq", {}).get("figure_match", {})
  biais_1j = cible.get("journee_info", {}).get("biais_jour")
  criteres_ok, details = 0, []
  if biais_1j is not None and (1 if biais_1j else -1) == sens_cible:
    criteres_ok += 1
    details.append("1j aligné")
  if (vp.get("valide") and vp.get("rejet_sens") == sens_cible) or frvp.get("rejet_poc"):
    criteres_ok += 1
    details.append("POC FRVP/réf.")
  if smc.get("valide") and smc.get("sens") == sens_cible:
    criteres_ok += 1
    details.append("SMC")
  if (s3b.get("valide") and s3b.get("sens") == sens_cible) or (fus.get("valide") and fus.get("sens") == sens_cible):
    criteres_ok += 1
    details.append("Fusion/3B")
  if (tl.get("valide") and tl.get("sens") == sens_cible) or (fig.get("candidat") != "Structure libre" and fig.get("sens") == sens_cible):
    criteres_ok += 1
    details.append("Figure/TL")
  rr_tp1 = abs(float(cible["tp1"]) - float(cible["entree"])) / max(abs(float(cible["entree"]) - float(cible["stop"])), 1e-9)
  verdict_short = cible.get("verdict_info", {}).get("short", "ATTENDRE")
  if verdict_short in ("ACHETER", "VENDRE"):
    verbe = "ACHETER (LONG)" if verdict_short == "ACHETER" else "VENDRE (SHORT)"
    phrase = f"<b>{verbe}</b> autour de <b>{formater_prix(cible['entree'])}</b> • Couper (SL) : <b>{formater_prix(cible['stop'])}</b> • Encaisser : <b>{formater_prix(cible['tp1'])}</b> (TP1) / <b>{formater_prix(cible['tp2'])}</b> (TP2) / <b>{formater_prix(cible['tp3'])}</b> (Sortie)"
    couleur_box = "#10b981" if verdict_short == "ACHETER" else "#ef4444"
  else:
    phrase = f"<b>NE RIEN FAIRE (ATTENDRE)</b> — Surveille le retracement vers POC / entrée <b>{formater_prix(cible['entree'])}</b> (SL prévu : {formater_prix(cible['stop'])})"
    couleur_box = "#f59e0b"
  nouv = cible.get("nouvelles_figures", {})
  nouv_sens = "HAUSSE" if nouv.get("sens") == 1 else ("BAISSE" if nouv.get("sens") == -1 else "NEUTRE")
  return {
      "html": (
          f'<div style="background:#0f172a;border:2px solid {couleur_box};border-radius:12px;padding:12px 14px;margin:8px 0 12px 0;">'
          f'<div style="font-size:1rem;line-height:1.45;">🎯 {phrase}</div>'
          f'<div style="font-size:0.84rem;color:#94a3b8;margin-top:6px;">'
          f'Fusion : <b>{fus.get("resume", "Neutre")}</b> • FRVP : <b>{frvp.get("etat_retracement", "N/A")}</b> • '
          f'Courbe nouvelles règles : <b>{nouv_sens}</b> ({nouv.get("prochaine_direction", "NEUTRE")}) • '
          f'Confluence : <b>{criteres_ok}/5</b> ({", ".join(details) if details else "base"}) • '
          f'Ratio TP1 : <b>1:{rr_tp1:.2f}</b> • Gain : <b>+{cible["gain_eur"]:.2f} €</b> / Perte max : <b>-{cible["risque_eur"]:.2f} €</b></div></div>'
      ),
      "criteres_ok": criteres_ok, "criteres_total": 5, "rr_tp1": rr_tp1,
  }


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

actif_defaut_init = actif_par_defaut_selon_jour(maintenant_paris())
st.sidebar.header("1. BTC, Or & Pétrole")
tickers_saisis = [t.strip().upper() for t in st.sidebar.text_area("Actifs suivis", value="BTC-USD, GC=F, BZ=F", height=68).split(",") if t.strip()]
tickers = sorted(tickers_saisis or ["BTC-USD", "GC=F", "BZ=F"], key=lambda x: (0 if x == actif_defaut_init else 1, 0))
if st.session_state.get("actif_affiche") not in tickers:
  st.session_state["actif_affiche"] = tickers[0]
actif_cible = st.sidebar.selectbox("Actif affiché", options=tickers, key="actif_affiche")
mode_lecture_journee = st.sidebar.selectbox("Lecture Journée vs À l'heure", ["Option B : Côte à côte (Journée 1d + À l'heure)", "Option A : Journée (1d) filtre le sens"], 0)
mode_actif_signaux = st.sidebar.selectbox("Mode signaux", ["Actif (plus d'entrées)", "Strict (filtré 1j + spread)"], 0).startswith("Actif")
horizon_choix = st.sidebar.selectbox("Bougies graphique", ["5m (scalp XTB)", "15m (rapide)", "1h (moyen)", "1d (journalier)"], 0)
cfg = config_horizon[horizon_choix]
chiffres_choix = st.sidebar.selectbox("Bougies chiffres", ["1m (vérifié)", "5m (vérifié)"], 0)
cfg_rapide = config_chiffres_rapides[chiffres_choix]

sync_auto_30m = st.sidebar.checkbox("Cycle auto M30 / VP veille (30 min)", value=True)
afficher_graph_vp = st.sidebar.checkbox("Graphique 2 : VP réf. & Sessions (inchangé)", value=True)
afficher_graph_sneaky = st.sidebar.checkbox("Graphique 3 : Sneaky Pivot M15 (Or & BTC)", value=True)
afficher_courbe_nouvelles_regles = st.sidebar.checkbox("Courbe comparative nouvelles règles (PWS/PDL/Wolfe/Rej/MSS/AMD)", value=True)
mode_veille_btc = st.sidebar.selectbox("Veille BTC (3e graphique)", ["00:00 UTC", "24h glissantes"], 0)
auto_affinage_actif = st.sidebar.checkbox("Auto-affinage SL & entrée (audit)", value=True)

captures_xtb = st.sidebar.file_uploader("Captures XTB (repère visuel / OCR)", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True, key="captures_graph_xtb")
auto_ut_photo = st.sidebar.checkbox("Détecter l'UT de la capture (M5/H1/1D)", value=True)

df_rapide_apercu = charger_donnees(actif_cible, cfg_rapide["periode"], cfg_rapide["intervalle"], min_lignes=1, utiliser_tick_yf=True)
prix_brut_yahoo = float(df_rapide_apercu["Close"].iloc[-1]) if verifier_df_valide(df_rapide_apercu, min_lignes=1) else 0.0
analyses_captures = [c for f_img in (captures_xtb or []) if (c := analyser_capture_locale(f_img, None, prix_ref=prix_brut_yahoo))]
capture_active = next((c for c in analyses_captures if auto_ut_photo and c["ut_detectee"] == cfg["intervalle"]), analyses_captures[-1] if analyses_captures else None)

cle_input_prix, cle_last_saisi = f"prix_direct_{actif_cible}", f"_last_prix_saisi_{actif_cible}"
cal_courant = st.session_state.alignement_direct.get(actif_cible)
prix_attendu = float(prix_brut_yahoo + float(cal_courant.get("offset", 0.0))) if (cal_courant and prix_brut_yahoo > 0.0) else float(prix_brut_yahoo)
st.session_state.setdefault(cle_input_prix, prix_attendu)
prix_direct_saisi = st.sidebar.number_input(f"Prix réel ({actif_cible})", min_value=0.0, step=0.5, format="%.4f" if prix_brut_yahoo < 100 else "%.2f", key=cle_input_prix)
if prix_direct_saisi > 0.0 and prix_brut_yahoo > 0.0 and abs(float(prix_direct_saisi) - prix_attendu) > max(0.01, abs(prix_attendu) * 1e-5) and float(prix_direct_saisi) != st.session_state.get(cle_last_saisi):
  st.session_state[cle_last_saisi] = float(prix_direct_saisi)
  _appliquer_calage_auto(actif_cible, float(prix_direct_saisi), prix_brut_yahoo)
  st.rerun()

spread_points = st.sidebar.number_input("Écart estimé", min_value=0.0, value=141.5 if categorie_actif(actif_cible) == "crypto" else 0.5, key=f"spread_{actif_cible}")
afficher_zones_smc = st.sidebar.checkbox("Afficher zones SMC / Fib", value=True)
afficher_schema_ref = st.sidebar.checkbox("Tracer le schéma de référence", value=True)
seuil_schema_pct = st.sidebar.slider("Seuil schéma (%)", 50, 95, 75, 5)
afficher_schema_sous_seuil = st.sidebar.checkbox("Afficher le schéma même sous le seuil", value=False)
afficher_essais_graph = st.sidebar.checkbox("Afficher entrées / sorties essais", value=True)
bloquer_si_ferme = st.sidebar.checkbox("Alerter si marché fermé", value=True)
simuler_3_3 = st.sidebar.checkbox("Test 3/3 bougies (simulation)", value=False)
reservoir = st.sidebar.number_input("Fonds (€)", min_value=1.0, value=48.36, step=1.0)
risque_pct = st.sidebar.slider("Risque (%)", 0.5, 10.0, 1.5, 0.5)
vitesse_sec = st.sidebar.selectbox("Vitesse direct (sec)", [2.0, 5.0, 10.0, 0.0], format_func=lambda x: "Pause" if x == 0.0 else f"{x:g}s", index=0)
if st.sidebar.button("🔄 Rafraîchir maintenant"):
  st.session_state.nonce_fetch += 1
  st.rerun()
if st.sidebar.button("🔍 Figer graphique"):
  st.session_state.zoom_pause_active = not st.session_state.zoom_pause_active
  st.session_state.zoom_reset_seq += 1
  st.rerun()


def analyser_journee_1d(symbole: str) -> dict:
  df_1d = charger_donnees(symbole, "1y", "1d", min_lignes=10, utiliser_tick_yf=True)
  if not verifier_df_valide(df_1d, min_lignes=10):
    return {"biais_jour": None, "sens_txt": "N/A"}
  b = analyser_structure_smc(df_1d)["biais_structure"]
  return {"biais_jour": b, "sens_txt": "HAUSSIER" if b is True else ("BAISSIER" if b is False else "RANGE")}


def calculer_actif_auto(symbole: str, spread_val: float, mode_journee: str) -> dict | None:
  df_graph = charger_donnees(symbole, cfg["periode"], cfg["intervalle"], min_lignes=5, utiliser_tick_yf=True)
  if not verifier_df_valide(df_graph, min_lignes=5):
    return None
  df_calc = charger_donnees(symbole, cfg_rapide["periode"], cfg_rapide["intervalle"], min_lignes=1, utiliser_tick_yf=True)
  if not verifier_df_valide(df_calc, min_lignes=1):
    df_calc = df_graph.copy()
  df_m30 = charger_donnees(symbole, "10d", "30m", min_lignes=5, utiliser_tick_yf=True)
  if not verifier_df_valide(df_m30, min_lignes=1):
    df_m30 = df_graph.copy()
  df_m15 = charger_donnees(symbole, "10d", "15m", min_lignes=5, utiliser_tick_yf=True)
  if not verifier_df_valide(df_m15, min_lignes=1):
    df_m15 = df_graph.copy()

  prix_yahoo_courant = float(df_calc["Close"].iloc[-1])
  cal = st.session_state.alignement_direct.get(symbole)
  offset = float(cal.get("offset", 0.0)) if cal else 0.0
  df_g, df_c = df_graph.copy(), df_calc.copy()
  df_30 = df_m30.copy() if verifier_df_valide(df_m30, min_lignes=1) else pd.DataFrame()
  df_15 = df_m15.copy() if verifier_df_valide(df_m15, min_lignes=1) else pd.DataFrame()
  if offset != 0.0:
    for col in ["Open", "High", "Low", "Close"]:
      df_g[col] += offset
      df_c[col] += offset
      if not df_30.empty:
        df_30[col] += offset
      if not df_15.empty:
        df_15[col] += offset

  df_g["EMA_21"] = EMAIndicator(close=df_g["Close"], window=min(21, len(df_g))).ema_indicator()
  df_g["RSI_14"] = RSIIndicator(close=df_g["Close"], window=min(14, len(df_g))).rsi()
  df_g["VWAP"] = ((df_g["High"] + df_g["Low"] + df_g["Close"]) / 3.0).rolling(min(24, len(df_g)), min_periods=1).mean()

  atr_g = float(AverageTrueRange(high=df_g["High"], low=df_g["Low"], close=df_g["Close"], window=min(14, len(df_g))).average_true_range().iloc[-1])
  prix_v = float(df_c["Close"].iloc[-1])
  liq = calculer_liquidite_et_structure(df_g, float(df_g["Close"].iloc[-1]), atr_g, seuil_schema_pct=seuil_schema_pct)
  fig = liq["figure_match"]
  fig_m30 = detecter_figure_chartiste(df_30, seuil_pct=seuil_schema_pct)
  smc_video = analyser_concepts_smc_video(df_g)
  setup_3b = analyser_setup_3_bougies(df_g)
  fusion_info = analyser_fusion_bougies(df_g)
  nouvelles_figures = analyser_nouvelles_figures_et_courbe(df_g)
  tl = analyser_trendline_regles(df_g)
  journee_info = analyser_journee_1d(symbole)
  vp_veille = calculer_volume_profile_veille(df_30)
  sneaky_info = calculer_sneaky_pivot_m15(symbole, df_15, df_30, mode_veille_btc=mode_veille_btc)

  hausse_b = bool(liq["sens_brut"])
  if fusion_info["valide"] and fusion_info["sens"] != 0 and liq["biais_structure"] is None:
    hausse_b = fusion_info["sens"] == 1
  elif liq["biais_structure"] is not None:
    hausse_b = bool(liq["biais_structure"])
  elif vp_veille["valide"] and vp_veille["rejet_sens"] != 0:
    hausse_b = vp_veille["rejet_sens"] == 1
  elif mode_actif_signaux:
    if fig["candidat"] != "Structure libre" and fig["sens"] != 0:
      hausse_b = fig["sens"] == 1
    elif smc_video["valide"]:
      hausse_b = smc_video["sens"] == 1

  frvp_struct = calculer_frvp_structure(df_g, hausse_b)
  c3 = df_g["Close"].iloc[-4:-1].to_numpy(dtype=float) if len(df_g) >= 5 else np.array([])
  o3 = df_g["Open"].iloc[-4:-1].to_numpy(dtype=float) if len(df_g) >= 5 else np.array([])
  bougies_val = 3 if simuler_3_3 else (int(np.sum(c3 >= o3)) if hausse_b else int(np.sum(c3 <= o3))) if len(c3) == 3 else 0
  trois_validees = bougies_val >= 3

  biais_j = journee_info["biais_jour"]
  aligne_journee = True if biais_j is None else (bool(biais_j) == bool(hausse_b))
  if mode_journee.startswith("Option A") and biais_j is not None and not aligne_journee and not liq["retournement_rapide"] and not trois_validees:
    hausse_b, aligne_journee = bool(biais_j), True

  cle_mem, cle_plan = f"{symbole}|{cfg['intervalle']}", f"{symbole}|{cfg['intervalle']}|yahoo"
  aj = obtenir_ajustement_auto(cle_mem)
  bt_info = executer_essais_historiques(cle_mem, df_g, cfg["mult_stop"])
  audit_g1 = auditer_bougies_graphique(df_g, cfg["mult_stop"], est_hausse_ref=hausse_b)
  audit_g2 = auditer_bougies_graphique(df_30, cfg["mult_stop"], est_hausse_ref=hausse_b)

  if frvp_struct["valide"] and frvp_struct["poc_structure"] is not None:
    poc_s = float(frvp_struct["poc_structure"])
    entree_v = poc_s if frvp_struct["rejet_poc"] else (min(prix_v, poc_s) if hausse_b else max(prix_v, poc_s))
    if hausse_b:
      stop_v = max(0.0001, min(float(frvp_struct["swing_low"]), entree_v - max(atr_g * 0.9, prix_v * 0.0025)))
      tp3_v = max(float(frvp_struct["swing_high"]), vp_veille.get("vah") or entree_v, entree_v + max(atr_g * 1.8, prix_v * 0.006))
    else:
      stop_v = max(float(frvp_struct["swing_high"]), entree_v + max(atr_g * 0.9, prix_v * 0.0025))
      tp3_v = max(0.0001, min(float(frvp_struct["swing_low"]), vp_veille.get("val") or entree_v, entree_v - max(atr_g * 1.8, prix_v * 0.006)))
    tp1_v, tp2_v = entree_v + (tp3_v - entree_v) * 0.45, entree_v + (tp3_v - entree_v) * 0.75
  else:
    dist_s = max(atr_g * max(0.5, cfg["mult_stop"] + float(aj["mult_stop_bonus"])), prix_v * 0.0025)
    entree_v = prix_v + (spread_val if hausse_b else 0.0)
    tp1_v = entree_v + max(atr_g * 0.65, prix_v * 0.0022) if hausse_b else max(0.0001, entree_v - max(atr_g * 0.65, prix_v * 0.0022))
    pas = max(atr_g * 0.75, prix_v * 0.003)
    tp2_v = tp1_v + pas if hausse_b else max(0.0001, tp1_v - pas)
    tp3_v = tp2_v + pas if hausse_b else max(0.0001, tp2_v - pas)
    stop_v = max(0.0001, entree_v - dist_s) if hausse_b else entree_v + dist_s

  affin = affiner_prochaine_bougie(cle_mem, audit_g1, audit_g2, prix_v, entree_v, hausse_b)
  if auto_affinage_actif:
    entree_v = float(affin["entree_affine"])
    dist_aff = max(atr_g * max(0.5, cfg["mult_stop"] + float(affin["mult_stop_bonus"])), prix_v * 0.0025)
    stop_v = max(0.0001, entree_v - dist_aff) if hausse_b else entree_v + dist_aff
    tp1_v, tp2_v = entree_v + (tp3_v - entree_v) * 0.45, entree_v + (tp3_v - entree_v) * 0.75

  entree_v, stop_v, tp1_v, tp2_v, tp3_v, sortie_v, note_plan = normaliser_plan_avec_video_et_veille(
      hausse_b, prix_v, entree_v, stop_v, tp1_v, tp2_v, tp3_v, vp_veille, frvp_struct, smc_video, setup_3b, fusion_info
  )
  signal_valide_prix = (stop_v < prix_v) if hausse_b else (stop_v > prix_v)
  signal_confirme = bool(
      signal_valide_prix and (
          trois_validees or (fusion_info["valide"] and (fusion_info["sens"] == 1) == hausse_b)
          or frvp_struct.get("rejet_poc") or (vp_veille["valide"] and vp_veille["rejet_sens"] == (1 if hausse_b else -1))
          or (setup_3b["valide"] and (setup_3b["sens"] == 1) == hausse_b) or (smc_video["valide"] and (smc_video["sens"] == 1) == hausse_b)
          or (fig["candidat"] != "Structure libre" and fig["sens"] == (1 if hausse_b else -1)) or liq["retournement_rapide"]
          or (tl["valide"] and (tl["sens"] == 1) == hausse_b and (tl["rejet_3e"] or tl["cassure_corps"])) or mode_actif_signaux
      )
  )
  plan_ex = st.session_state.plans_actifs.get(cle_plan)
  tp1_atteint = ((prix_v >= tp1_v) if hausse_b else (prix_v <= tp1_v)) and plan_ex is not None
  tp3_franchi = ((prix_v >= tp3_v) if hausse_b else (prix_v <= tp3_v)) and plan_ex is not None
  inv_touchee = ((prix_v <= stop_v) if hausse_b else (prix_v >= stop_v)) and plan_ex is not None
  st.session_state.plans_actifs[cle_plan] = {"est_hausse": hausse_b, "entree": entree_v, "sortie": sortie_v, "tp1": tp1_v, "tp2": tp2_v, "tp3": tp3_v, "stop": stop_v}
  suivi_virtuel = mettre_a_jour_trade_virtuel(cle_plan, cle_mem, symbole, cfg["intervalle"], hausse_b, entree_v, stop_v, tp1_v, tp2_v, tp3_v, prix_v, float(df_c["High"].iloc[-3:].max()), float(df_c["Low"].iloc[-3:].min()))
  risque_v = reservoir * (risque_pct / 100.0)
  risque_u = max(abs(entree_v - stop_v), 1e-9)
  sens_cible = 1 if hausse_b else -1
  badge_fig_m30 = "Neutre" if (fig_m30["candidat"] == "Structure libre" or fig_m30["sens"] == 0) else (f"Aligné ({fig_m30['nom']})" if fig_m30["sens"] == sens_cible else f"Conflit ({fig_m30['nom']})")

  res = {
      "df": df_g, "df_m30": df_30, "df_m15": df_15, "vp_veille": vp_veille, "frvp_struct": frvp_struct,
      "sneaky_info": sneaky_info, "fusion_info": fusion_info, "nouvelles_figures": nouvelles_figures,
      "journee_info": journee_info, "alignement_txt": "ALIGNÉ (1j)" if aligne_journee else "CONTRE-SENS (1j)",
      "source_prix": f"Yahoo + offset {offset:+.2f}" if offset != 0.0 else "Yahoo Finance direct",
      "prix": prix_v, "prix_yahoo": prix_yahoo_courant, "entree": entree_v, "sortie": sortie_v,
      "tp1": tp1_v, "tp2": tp2_v, "tp3": tp3_v, "stop": stop_v, "note_plan": note_plan,
      "qte": risque_v / risque_u, "risque_eur": risque_v, "gain_eur": risque_v * (max(0.0, abs(tp1_v - entree_v) - spread_val) / risque_u),
      "est_hausse": hausse_b, "signal_confirme": signal_confirme, "signal_valide_prix": signal_valide_prix,
      "invalidation_touchee": inv_touchee, "tp1_atteint": tp1_atteint, "tp3_franchi": tp3_franchi,
      "liq": liq, "fig_m30": fig_m30, "badge_fig_m30": badge_fig_m30, "smc_video": smc_video,
      "setup_3b": setup_3b, "trendline": tl, "suivi_virtuel": suivi_virtuel, "bt_info": bt_info,
      "audit_g1": audit_g1, "audit_g2": audit_g2, "affinage": affin,
      "timing_info": {"bon_moment": bool(signal_confirme and not inv_touchee and not tp1_atteint), "verdict_timing": "BON MOMENT D'ENTRÉE" if (signal_confirme and not inv_touchee and not tp1_atteint) else "ATTENDRE"},
  }
  res["verdict_info"] = trancher_verdict_unique(res, spread_val=spread_val, mode_actif=mode_actif_signaux)
  st.session_state.briefs_veille[symbole] = {
      "maj": maintenant_paris().strftime("%Y-%m-%d %H:%M:%S"), "sens": "ACHETER" if hausse_b else "VENDRE",
      "entree": float(entree_v), "stop": float(stop_v), "tp1": float(tp1_v),
      "date_veille": vp_veille.get("date_veille", ""), "poc": vp_veille.get("poc"), "poc_frvp": frvp_struct.get("poc_structure"),
      "vah": vp_veille.get("vah"), "val": vp_veille.get("val"), "position_va": vp_veille.get("position_va", "N/A"),
      "niveau_rejet": vp_veille.get("niveau_rejet", "Aucun"), "affinage": affin["resume"],
  }
  sauvegarder_memoire_disque()
  return res


def afficher_brief_ouverture(symbole: str) -> None:
  brief = st.session_state.briefs_veille.get(symbole)
  if not brief:
    return
  poc_txt = formater_prix(brief["poc"]) if brief.get("poc") is not None else "N/A"
  poc_frvp_txt = formater_prix(brief["poc_frvp"]) if brief.get("poc_frvp") is not None else "N/A"
  vah_txt = formater_prix(brief["vah"]) if brief.get("vah") is not None else "N/A"
  val_txt = formater_prix(brief["val"]) if brief.get("val") is not None else "N/A"
  st.markdown(
      f'<div class="box-brief">📌 <b>Brief d\'ouverture (séance réf. {brief.get("date_veille") or "auto"})</b> • Dernier sync : <b>{brief.get("maj")}</b> • '
      f'Zone : <b>{brief.get("position_va")}</b> ({brief.get("niveau_rejet")}) • Affinage : <b>{brief.get("affinage", "Stable")}</b><br>'
      f'Sens : <b>{brief.get("sens")}</b> | Entrée : <b>{formater_prix(brief["entree"])}</b> | Stop : <b>{formater_prix(brief["stop"])}</b> | '
      f'TP1 : <b>{formater_prix(brief["tp1"])}</b> | POC FRVP {poc_frvp_txt} • POC réf. {poc_txt} • VAH {vah_txt} • VAL {val_txt}</div>',
      unsafe_allow_html=True,
  )


def afficher_chiffres_live() -> dict | None:
  actifs_prio = [s for s in [actif_cible, "GC=F", "BTC-USD"] if s in tickers]
  if actif_cible not in actifs_prio:
    actifs_prio.insert(0, actif_cible)
  for sym in actifs_prio:
    sp = float(st.session_state.get(f"spread_{sym}", 141.5 if categorie_actif(sym) == "crypto" else 0.5))
    try:
      calc = calculer_actif_auto(sym, sp, mode_lecture_journee)
    except Exception:
      calc = None
    if calc is None:
      calc = st.session_state.dernier_calcul_actif.get(sym)
    if calc is not None:
      st.session_state.dernier_calcul_actif[sym] = calc
  cible = st.session_state.dernier_calcul_actif.get(actif_cible)
  if cible is None:
    st.warning(f"Flux {actif_cible} temporairement indisponible (repli auto en cours / marché Or coupé). Réessaie avec 🔄 Rafraîchir maintenant.")
    return None
  marche = statut_marche_actif(actif_cible, maintenant_paris())
  v_info, liq, sv, bt, vp, frvp, sp_info, fus, nouv = (
      cible["verdict_info"], cible["liq"], cible["suivi_virtuel"], cible["bt_info"],
      cible["vp_veille"], cible["frvp_struct"], cible.get("sneaky_info", {}), cible.get("fusion_info", {}), cible.get("nouvelles_figures", {}),
  )
  a1, a2, aff = cible["audit_g1"], cible["audit_g2"], cible["affinage"]
  prix_act = cible["prix"]
  st.markdown(f"### 📊 {profil_actif(actif_cible)['nom']} ({actif_cible}) — {formater_prix(prix_act)} *({cible['source_prix']})*")
  st.markdown(construire_decision_simple(cible)["html"], unsafe_allow_html=True)
  afficher_brief_ouverture(actif_cible)
  if not marche["ouvert"] and bloquer_si_ferme:
    st.markdown(f'<div class="box-closed">⛔ {marche["label"]}</div>', unsafe_allow_html=True)
  else:
    st.markdown(f'<div class="box-open">🟢 <b>{marche["label"]}</b></div>', unsafe_allow_html=True)
  st.markdown(f'<div class="{"box-timing-go" if cible["timing_info"]["bon_moment"] else "box-timing-wait"}">⏱️ <b>Timing :</b> {cible["timing_info"]["verdict_timing"]} | 🕯️ <b>Fusion :</b> {fus.get("resume", "Neutre")} | 🧲 <b>FRVP :</b> {frvp["resume"]} | 🎯 <b>Sneaky M15 :</b> {sp_info.get("resume", "N/A") if sp_info.get("valide") else "N/A"} | 🧪 <b>Essais ({bt["essais"]}) :</b> TP1 {bt["tp1_pct"]}% / Stop {bt["stop_pct"]}%</div>', unsafe_allow_html=True)
  st.markdown(f'<div class="box-dual">🗓️ <b>1j :</b> {cible["journee_info"]["sens_txt"]} | ⏱️ <b>{horizon_choix} :</b> {cible["alignement_txt"]} | 📦 <b>VP réf. :</b> {vp["resume"]} ({vp["niveau_rejet"]}) | 🤖 <b>Bilan :</b> {sv["wins"]}G / {sv["losses"]}P ({sv["statut"]})</div>', unsafe_allow_html=True)
  st.markdown(f'<div class="box-dual">🆕 <b>Courbe nouvelles règles :</b> {nouv.get("resume", "Neutre")} | <b>RR Sweep :</b> {"OK" if nouv.get("rr_sweep_ok", True) else "<1:1.5"}</div>', unsafe_allow_html=True)
  st.markdown(f'<div class="box-dual">🔎 <b>Audit G1 ({cfg["intervalle"]}) :</b> {a1["taux_reussite"]}% ({a1["gagnes"]}G/{a1["perdus"]}P, SL court {a1["stop_trop_court"]}, entrée KO {a1["mauvaise_entree"]}) | <b>Audit G2 (M30) :</b> {a2["taux_reussite"]}% ({a2["gagnes"]}G/{a2["perdus"]}P, SL court {a2["stop_trop_court"]}, entrée KO {a2["mauvaise_entree"]}) | <b>Figure M30 :</b> {cible["badge_fig_m30"]} | ⚙️ <b>Affinage :</b> {aff["resume"]}</div>', unsafe_allow_html=True)
  tag = '<span class="tag-up">▲ ACHETER</span>' if v_info["short"] == "ACHETER" else ('<span class="tag-down">▼ VENDRE</span>' if v_info["short"] == "VENDRE" else f'<span class="tag-wait">◆ {v_info["verdict"]}</span>')
  st.markdown(f'<div class="box-signal">{tag} <b>{v_info["raison"]}</b> • <span style="color:#94a3b8;">{liq["structure_txt"]}</span><div class="chips"><div class="chip">⚖️ <b>VWAP :</b> {formater_prix(liq["vwap"])}</div><div class="chip">📊 <b>Structure :</b> {liq["structure_label"]}</div></div></div>', unsafe_allow_html=True)
  bsl_html = " | ".join(formater_statut_bsl(x, prix_act, liq["haut_recent"]) for x in liq["bsl"])
  ssl_html = " | ".join(formater_statut_ssl(x, prix_act, liq["bas_recent"]) for x in liq["ssl"])
  st.markdown(f'<div class="box-liq">🔴 <b>Liquidité haute :</b> {bsl_html} | 🟢 <b>Liquidité basse :</b> {ssl_html}</div>', unsafe_allow_html=True)
  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Prix affiché", formater_prix(prix_act))
  m2.metric("TP1", formater_prix(cible["tp1"]), f"+{cible['gain_eur']:.2f} €")
  m3.metric("Stop", formater_prix(cible["stop"]), f"-{cible['risque_eur']:.2f} €", delta_color="inverse")
  m4.metric("Taille auto", f"{cible['qte']:.4f}")
  return cible


def afficher_captures_annotees(cible: dict | None) -> None:
  if not captures_xtb or cible is None:
    return
  v_info, fig = cible["verdict_info"], cible["liq"]["figure_match"]
  plan_vis = {"prix": cible["prix"], "verdict_fr": v_info["verdict"], "verdict_short": v_info["short"], "entree": cible["entree"], "stop": cible["stop"], "tp1": cible["tp1"]}
  st.markdown("### 🖼️ Captures XTB annotées")
  for f_img in captures_xtb:
    info = analyser_capture_locale(f_img, plan_vis, prix_ref=cible["prix"])
    if info and info.get("image_annotee") is not None:
      st.image(info["image_annotee"], use_container_width=True, caption=f"{info['nom']} — {v_info['verdict']} | {fig['texte']}")


def afficher_legende_pie(avec_vp: bool = False) -> None:
  vp_txt = (
      " • <b>POC FRVP</b> : plus gros volume sur la structure récente • <b>Moy. réf.</b> : milieu haut/bas dernière séance • <b>POC réf.</b> : prix le plus échangé • <b>VAH / VAL réf.</b> : zone 70% volume • <b>Profil réf.</b> : histogramme"
      if avec_vp else " • <b>POC FRVP</b> : niveau de retracement principal • <b>Courbe nouvelles règles</b> : comparaison directe PWS/PDL/Wolfe/Rej/MSS/AMD/IFVG/Breaker/MA+Vol"
  )
  st.markdown(f'<div class="box-legende-pie"><b>Légende :</b> <b>SL</b> = stop-loss • <b>TP1–TP3</b> = prises de profit • <b>EMA 21</b> • <b>VWAP</b> • <b>RSI</b> • <b>OB</b> (bleu) • <b>FVG</b> (violet){vp_txt}</div>', unsafe_allow_html=True)


def afficher_graphique_seul(cible: dict) -> None:
  df_full = cible["df"]
  df_cible = df_full.tail(min(len(df_full), max(30, int(st.session_state.get("nb_bougies_visibles", 120)))))
  bz1, bz2, bz3, bz4 = st.columns(4)
  if bz1.button("➖ Dézoomer", use_container_width=True):
    st.session_state.nb_bougies_visibles = min(len(df_full), int(st.session_state.nb_bougies_visibles * 1.5))
    st.session_state.zoom_reset_seq += 1
    st.rerun()
  if bz2.button("➕ Zoomer", use_container_width=True):
    st.session_state.nb_bougies_visibles = max(40, int(st.session_state.nb_bougies_visibles * 0.7))
    st.session_state.zoom_reset_seq += 1
    st.rerun()
  if bz3.button("🔄 Tout voir", use_container_width=True):
    st.session_state.nb_bougies_visibles = len(df_full)
    st.session_state.zoom_reset_seq += 1
    st.rerun()
  if bz4.button("🔒 Figé" if st.session_state.zoom_pause_active else "🔓 Libre", use_container_width=True):
    st.session_state.zoom_pause_active = not st.session_state.zoom_pause_active
    st.session_state.zoom_reset_seq += 1
    st.rerun()

  liq, smc_vid, frvp, fus, nouv = cible["liq"], cible["smc_video"], cible.get("frvp_struct", {}), cible.get("fusion_info", {}), cible.get("nouvelles_figures", {})
  fig_match = liq["figure_match"]
  st.markdown(construire_carte_niveaux(cible, f'{actif_cible} ({cfg["intervalle"]})', avec_journee=False), unsafe_allow_html=True)
  fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.79, 0.21], subplot_titles=("Prix, Fusion Bougies, FRVP, Courbe Nouvelles Règles & Niveaux", "RSI (14)"))
  fig.add_trace(go.Candlestick(x=df_cible.index, open=df_cible["Open"], high=df_cible["High"], low=df_cible["Low"], close=df_cible["Close"], name="Prix", increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"), decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444")), row=1, col=1)
  if afficher_zones_smc:
    x0_z, x1_z = df_cible.index[max(0, len(df_cible) - 24)], df_cible.index[-1]
    for zone, col, fill in [
        (smc_vid.get("ob_zone"), "#60a5fa", "rgba(96, 165, 250, 0.14)"),
        (smc_vid.get("fvg_zone"), "#a78bfa", "rgba(167, 139, 250, 0.16)"),
        (nouv.get("ifvg_zone"), "#f97316", "rgba(249, 115, 22, 0.14)"),
        (nouv.get("breaker_zone"), "#14b8a6", "rgba(20, 184, 166, 0.14)"),
        (nouv.get("rejection_zone"), "#34d399", "rgba(52, 211, 153, 0.14)"),
    ]:
      if zone:
        fig.add_shape(type="rect", x0=x0_z, x1=x1_z, y0=zone["low"], y1=zone["high"], line=dict(width=1.2, color=col), fillcolor=fill, row=1, col=1)
    if isinstance(nouv.get("pdl_level"), (int, float)):
      ajouter_niveau_droit(fig, float(nouv["pdl_level"]), "PDL", "#38bdf8", row=1, col=1, dash="dot", width=1.2)
    if isinstance(nouv.get("epa_target"), (int, float)) and nouv.get("wolfe_wave") != "Neutre":
      ajouter_niveau_droit(fig, float(nouv["epa_target"]), "EPA", "#a78bfa", row=1, col=1, dash="dash", width=1.2)
    if frvp.get("poc_structure") is not None:
      ajouter_niveau_droit(fig, float(frvp["poc_structure"]), "POC FRVP", "#facc15", row=1, col=1, dash="dashdot", width=1.6)
    for yv, col, lbl in [(cible["entree"], "#60a5fa", "ENTRÉE"), (cible["stop"], "#f87171", "SL"), (cible["tp1"], "#6ee7b7", "TP1"), (cible["tp2"], "#34d399", "TP2"), (cible["tp3"], "#10b981", "TP3")]:
      ajouter_niveau_droit(fig, float(yv), lbl, col, row=1, col=1)
  if afficher_courbe_nouvelles_regles and isinstance(nouv.get("courbe_prix"), pd.Series) and not nouv["courbe_prix"].empty:
    c_sub = nouv["courbe_prix"].reindex(df_cible.index).ffill().bfill()
    fig.add_trace(go.Scatter(x=df_cible.index, y=c_sub, name="Courbe nouvelles règles", line=dict(width=2.0, color="#f59e0b", dash="dashdot")), row=1, col=1)
  if fus.get("valide") and fus.get("x_fusion") is not None:
    est_baisse_f = fus["sens"] == -1
    fig.add_annotation(x=fus["x_fusion"], y=float(fus["fusion_high"]) if est_baisse_f else float(fus["fusion_low"]), text="▼ Fusion SS" if est_baisse_f else "▲ Fusion Hammer", showarrow=True, arrowhead=2, ax=0, ay=-28 if est_baisse_f else 28, font=dict(size=9, color="#fca5a5" if est_baisse_f else "#6ee7b7"), bgcolor="rgba(15,23,42,0.9)", bordercolor="#ef4444" if est_baisse_f else "#10b981", row=1, col=1)
  if afficher_schema_ref and (fig_match["valide"] or afficher_schema_sous_seuil) and fig_match["candidat"] != "Structure libre" and len(df_cible) >= 36:
    fen_s = df_cible.tail(36)
    low_s, amp_s = float(fen_s["Low"].min()), max(float(fen_s["High"].max()) - float(fen_s["Low"].min()), 1e-9)
    fig.add_trace(go.Scatter(x=fen_s.index, y=low_s + profil_schema_normalise(fig_match["candidat"]) * amp_s, mode="lines", name=f"Schéma : {fig_match['candidat']}", line=dict(color="#facc15", width=2.2, dash="dash")), row=1, col=1)
  if afficher_essais_graph and cible["audit_g1"].get("marqueurs"):
    for issue, sym, col in [("GAGNÉ", "triangle-up", "#10b981"), ("PERDU", "triangle-down", "#ef4444"), ("PERDU_SL_COURT", "x", "#f97316"), ("PERDU_ENTREE", "diamond", "#ef4444")]:
      pts = [m for m in cible["audit_g1"]["marqueurs"] if m["issue"] == issue and m["x"] >= df_cible.index[0]]
      if pts:
        fig.add_trace(go.Scatter(x=[m["x"] for m in pts], y=[m["y"] for m in pts], mode="markers", name=f"Audit {issue}", marker=dict(symbol=sym, size=9, color=col)), row=1, col=1)
  fig.add_trace(go.Scatter(x=df_cible.index, y=df_cible["EMA_21"], name="EMA 21", line=dict(width=1.4, color="#38bdf8")), row=1, col=1)
  fig.add_trace(go.Scatter(x=df_cible.index, y=df_cible["VWAP"], name="VWAP", line=dict(width=1.4, color="#22d3ee", dash="dot")), row=1, col=1)
  fig.add_trace(go.Scatter(x=df_cible.index, y=df_cible["RSI_14"], name="RSI", line=dict(color="#c084fc", width=1.8)), row=2, col=1)
  fig.add_hline(y=70, line_dash="dot", line_color="#f87171", row=2, col=1)
  fig.add_hline(y=30, line_dash="dot", line_color="#34d399", row=2, col=1)
  fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#111827", autosize=True, height=780, dragmode="pan", xaxis_rangeslider_visible=False, hovermode="x unified", legend=dict(orientation="h", yanchor="top", y=-0.11, xanchor="left", x=0.0, font=dict(size=8.5), bgcolor="rgba(15, 23, 42, 0.75)", tracegroupgap=6), margin=dict(l=2, r=82, t=36, b=88), uirevision=f"{actif_cible}_{horizon_choix}_{st.session_state.zoom_reset_seq}")
  fig.update_yaxes(tickfont=dict(size=8.5), side="left", row=1, col=1)
  fig.update_yaxes(tickfont=dict(size=8.5), side="left", row=2, col=1)
  fig.update_xaxes(tickfont=dict(size=8.5))
  afficher_plotly_plein_ecran(fig, key=f"chart_{actif_cible}_{horizon_choix}", config={"scrollZoom": True, "displayModeBar": True})
  afficher_legende_pie(avec_vp=False)


def afficher_graphique_vp_supplementaire(cible: dict) -> None:
  if not afficher_graph_vp:
    return
  df_30, vp, frvp = cible.get("df_m30"), cible.get("vp_veille", {}), cible.get("frvp_struct", {})
  if df_30 is None or df_30.empty or not vp.get("valide"):
    return
  sens_prob = "HAUSSE probable" if cible.get("est_hausse") else "BAISSE probable"
  st.markdown(f"### 📦 Graphique 2 — M30 Sessions & Volume Profile réf. ({vp['date_veille']}) • **{sens_prob}** • *{cible.get('badge_fig_m30', 'Neutre')}*")
  st.markdown(construire_carte_niveaux(cible, f'{actif_cible} (M30 • réf. {vp["date_veille"]})', avec_journee=True), unsafe_allow_html=True)
  df_v = df_30.tail(min(len(df_30), 160))
  fig_vp = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.84, 0.16], horizontal_spacing=0.012)
  fig_vp.add_trace(go.Candlestick(x=df_v.index, open=df_v["Open"], high=df_v["High"], low=df_v["Low"], close=df_v["Close"], name="M30", increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"), decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444")), row=1, col=1)
  jours_v = pd.Series(df_v.index.date)
  for i_d in range(1, len(df_v)):
    if jours_v.iloc[i_d] != jours_v.iloc[i_d - 1]:
      fig_vp.add_vline(x=df_v.index[i_d], line_dash="dot", line_width=1.2, line_color="#64748b", row=1, col=1)
  for yv, col, lbl in [(vp["vah"], "#38bdf8", "VAH réf."), (vp["poc"], "#facc15", "POC réf."), (vp["val"], "#a78bfa", "VAL réf.")]:
    ajouter_niveau_droit(fig_vp, float(yv), lbl, col, row=1, col=1, x_paper=1.004, width=1.6)
  if frvp.get("poc_structure") is not None:
    ajouter_niveau_droit(fig_vp, float(frvp["poc_structure"]), "POC FRVP", "#fde047", row=1, col=1, x_paper=1.004, dash="dashdot", width=1.4)
  moy = vp.get("moy_veille") or {}
  if moy.get("mid_j1") is not None:
    ajouter_niveau_droit(fig_vp, float(moy["mid_j1"]), "MOY réf.", "#f59e0b", row=1, col=1, x_paper=1.004, dash="dashdot", width=1.2)
  for yv, col, lbl in [(cible["entree"], "#60a5fa", "ENTRÉE"), (cible["stop"], "#f87171", "SL"), (cible["tp1"], "#6ee7b7", "TP1"), (cible["sortie"], "#10b981", "SORTIE")]:
    ajouter_niveau_droit(fig_vp, float(yv), lbl, col, row=1, col=1, x_paper=1.004, dash="dot", width=1.2)
  if afficher_essais_graph and cible.get("audit_g2", {}).get("marqueurs"):
    for issue, sym, col in [("GAGNÉ", "triangle-up", "#10b981"), ("PERDU", "triangle-down", "#ef4444"), ("PERDU_SL_COURT", "x", "#f97316"), ("PERDU_ENTREE", "diamond", "#ef4444")]:
      pts = [m for m in cible["audit_g2"]["marqueurs"] if m["issue"] == issue and m["x"] >= df_v.index[0]]
      if pts:
        fig_vp.add_trace(go.Scatter(x=[m["x"] for m in pts], y=[m["y"] for m in pts], mode="markers", name=f"M30 {issue}", marker=dict(symbol=sym, size=8, color=col)), row=1, col=1)
  fig_vp.add_trace(go.Bar(x=vp["bins_vol"], y=vp["bins_prix"], orientation="h", name="Profil réf.", marker=dict(color="rgba(56, 189, 248, 0.45)")), row=1, col=2)
  fig_vp.update_layout(template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#111827", autosize=True, height=680, xaxis_rangeslider_visible=False, legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0.0, font=dict(size=8.5), bgcolor="rgba(15, 23, 42, 0.75)", tracegroupgap=6), margin=dict(l=2, r=86, t=34, b=88))
  fig_vp.update_yaxes(tickfont=dict(size=8.5), row=1, col=1)
  fig_vp.update_xaxes(tickfont=dict(size=8.5), row=1, col=1)
  fig_vp.update_xaxes(showticklabels=False, row=1, col=2)
  afficher_plotly_plein_ecran(fig_vp, key=f"chart_vp_{actif_cible}", config={"scrollZoom": True, "displayModeBar": True})
  afficher_legende_pie(avec_vp=True)


def afficher_graphique_sneaky_pivot(cible: dict) -> None:
  if not afficher_graph_sneaky or categorie_actif(actif_cible) not in ("or", "crypto"):
    return
  df_15, sp, fus = cible.get("df_m15"), cible.get("sneaky_info", {}), cible.get("fusion_info", {})
  if df_15 is None or df_15.empty or not sp.get("valide"):
    return
  df_s = df_15.tail(min(len(df_15), 140))
  kal_h, kal_l = float(sp["kal_high"]), float(sp["kal_low"])
  next_h, next_l = float(sp["next_high"]), float(sp["next_low"])
  zone, action = sp["zone"], sp["action"]
  st.markdown(f"### 🎯 Graphique 3 — Sneaky Pivot M15 ({profil_actif(actif_cible)['nom']}) • **{action}** • *{zone}* • réf. `{sp['date_ref']}`")
  st.markdown(
      f'<div class="box-chart-hdr"><b>Décision vidéo :</b> {action} | <b>Zone :</b> {zone} | <b>Fusion :</b> {fus.get("resume", "Neutre")} | '
      f'<b>Filtre 15 min :</b> {"OK" if sp["filtre_15m_ok"] else "ATTENTE"} ({sp["minutes_ouverture"]} min) | <b>3 bougies :</b> {sp["bougie_sournoise"]}'
      '<div class="chips">'
      f'<div class="chip">⬜ <b>Haut réf. (blanc) :</b> {formater_prix(kal_h)}</div><div class="chip">⬜ <b>Bas réf. (blanc) :</b> {formater_prix(kal_l)}</div>'
      f'<div class="chip">🟪 <b>Next High (violet) :</b> {formater_prix(next_h)}</div><div class="chip">🟪 <b>Next Low (violet) :</b> {formater_prix(next_l)}</div>'
      f'<div class="chip">🎯 <b>Entrée :</b> {formater_prix(sp["entree"])}</div><div class="chip">🛑 <b>SL :</b> {formater_prix(sp["stop"]) if sp["stop"] is not None else "N/A"}</div>'
      f'<div class="chip">🏁 <b>TP :</b> {formater_prix(sp["tp"]) if sp["tp"] is not None else "N/A"}</div></div></div>',
      unsafe_allow_html=True,
  )
  fig_sp = go.Figure()
  fig_sp.add_trace(go.Candlestick(x=df_s.index, open=df_s["Open"], high=df_s["High"], low=df_s["Low"], close=df_s["Close"], name="M15", increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"), decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444")))
  x0, x1 = df_s.index[0], df_s.index[-1]
  fig_sp.add_shape(type="rect", x0=x0, x1=x1, y0=kal_h, y1=max(next_h, kal_h * 1.003), fillcolor="rgba(239, 68, 68, 0.12)", line=dict(width=0))
  fig_sp.add_shape(type="rect", x0=x0, x1=x1, y0=min(next_l, kal_l * 0.997), y1=kal_l, fillcolor="rgba(16, 185, 129, 0.12)", line=dict(width=0))
  fig_sp.add_shape(type="rect", x0=x0, x1=x1, y0=kal_l, y1=kal_h, fillcolor="rgba(148, 163, 184, 0.05)", line=dict(width=0))
  ajouter_niveau_droit(fig_sp, next_h, "NEXT HIGH", "#a855f7", dash="solid", width=1.8)
  ajouter_niveau_droit(fig_sp, kal_h, "HAUT RÉF.", "#f8fafc", dash="solid", width=1.8)
  ajouter_niveau_droit(fig_sp, kal_l, "BAS RÉF.", "#f8fafc", dash="solid", width=1.8)
  ajouter_niveau_droit(fig_sp, next_l, "NEXT LOW", "#a855f7", dash="solid", width=1.8)
  if fus.get("valide") and fus.get("x_fusion") is not None:
    est_baisse_f = fus["sens"] == -1
    fig_sp.add_annotation(x=x1, y=float(fus["fusion_high"]) if est_baisse_f else float(fus["fusion_low"]), text="▼ Fusion SS" if est_baisse_f else "▲ Fusion Hammer", showarrow=True, arrowhead=2, ax=-30, ay=-26 if est_baisse_f else 26, font=dict(size=9, color="#fca5a5" if est_baisse_f else "#6ee7b7"), bgcolor="rgba(15,23,42,0.9)", bordercolor="#ef4444" if est_baisse_f else "#10b981")
  fig_sp.add_annotation(x=x1, y=max(next_h, kal_h), text="VENDRE UNIQUEMENT", showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=9, color="#fca5a5"))
  fig_sp.add_annotation(x=x1, y=0.5 * (kal_h + kal_l), text="NE RIEN FAIRE", showarrow=False, xanchor="right", yanchor="middle", font=dict(size=9, color="#cbd5e1"))
  fig_sp.add_annotation(x=x1, y=min(next_l, kal_l), text="ACHETER UNIQUEMENT", showarrow=False, xanchor="right", yanchor="top", font=dict(size=9, color="#6ee7b7"))
  fig_sp.update_layout(template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#111827", autosize=True, height=620, xaxis_rangeslider_visible=False, hovermode="x unified", legend=dict(orientation="h", yanchor="top", y=-0.12, xanchor="left", x=0.0, font=dict(size=8.5)), margin=dict(l=2, r=92, t=28, b=76))
  fig_sp.update_yaxes(tickfont=dict(size=8.5))
  fig_sp.update_xaxes(tickfont=dict(size=8.5))
  afficher_plotly_plein_ecran(fig_sp, key=f"chart_sneaky_{actif_cible}", config={"scrollZoom": True, "displayModeBar": True})
  st.markdown('<div class="box-legende-pie"><b>Légende Sneaky Pivot (15m) :</b> <b>Blanches</b> = Haut/Bas réf. • <b>Violettes</b> = Next High/Low • <b>Rouge</b> = VENDRE • <b>Vert</b> = ACHETER • <b>Milieu</b> = NE RIEN FAIRE • <b>Fusion</b> = Shooting Star (↓) / Hammer (↑)</div>', unsafe_allow_html=True)


if hasattr(st, "fragment") and sync_auto_30m:

  @st.fragment(run_every=1800.0)
  def _cycle_arriere_plan_30m() -> None:
    st.session_state.nonce_fetch += 1
    st.session_state.dernier_cycle_30m = maintenant_paris().strftime("%Y-%m-%d %H:%M:%S")
    for sym in tickers:
      sp = float(st.session_state.get(f"spread_{sym}", 141.5 if categorie_actif(sym) == "crypto" else 0.5))
      try:
        calc = calculer_actif_auto(sym, sp, mode_lecture_journee)
      except Exception:
        calc = None
      if calc is not None:
        st.session_state.dernier_calcul_actif[sym] = calc

  _cycle_arriere_plan_30m()

auto_chiffres_actif = (vitesse_sec > 0) and (not st.session_state.zoom_pause_active)
if hasattr(st, "fragment") and auto_chiffres_actif:

  @st.fragment(run_every=float(vitesse_sec))
  def _fragment_chiffres() -> None:
    courant = afficher_chiffres_live()
    afficher_captures_annotees(courant)

  _fragment_chiffres()
else:
  courant = afficher_chiffres_live()
  afficher_captures_annotees(courant)

if (donnees_graph := st.session_state.dernier_calcul_actif.get(actif_cible)) is not None:
  afficher_graphique_seul(donnees_graph)
  afficher_graphique_vp_supplementaire(donnees_graph)
  afficher_graphique_sneaky_pivot(donnees_graph)

with st.expander("📐 Figures enregistrées (catalogue dédupliqué)", expanded=False):
  st.dataframe(pd.DataFrame(CATALOGUE_FIGURES), use_container_width=True, hide_index=True)

with st.expander("🤖 Journal virtuel & mémoire disque", expanded=False):
  if st.session_state.journal_virtuel:
    st.dataframe(pd.DataFrame(st.session_state.journal_virtuel), use_container_width=True, hide_index=True)
  else:
    st.caption(f"Mémoire locale : {FICHIER_MEMOIRE.name}")

with st.expander("📖 Lexique des sigles", expanded=False):
  st.markdown(
      """
      <table class="table-lexique">
        <thead><tr><th>Sigle</th><th>Signification</th></tr></thead>
        <tbody>
          <tr><td><b>Previous Week Sweep</b></td><td>Balayage du haut/bas de la période précédente + réintégration (filtre R:R)</td></tr>
          <tr><td><b>PDL Sweep Strategy</b></td><td>Sweep du Previous Day Low + reclaim + retest avec rejet haussier (cible 1:3)</td></tr>
          <tr><td><b>Wolfe Wave Strategy</b></td><td>Biseau 1–4 + faux break 5 sous ligne 1–3 → retournement vers ligne EPA</td></tr>
          <tr><td><b>Rejection Block Strategy</b></td><td>Zone de longue mèche basse rejetant les creux → retour et achat</td></tr>
          <tr><td><b>MSS + FVG</b></td><td>Prise de liquidité + cassure de structure + retour dans le FVG</td></tr>
          <tr><td><b>AMD</b></td><td>Accumulation, Manipulation (faux mouvement) et Distribution</td></tr>
          <tr><td><b>IFVG</b></td><td>FVG cassé en clôture qui devient résistance/support au retest</td></tr>
          <tr><td><b>Breaker Block</b></td><td>Zone de liquidité/cassure retestée en sens inverse</td></tr>
          <tr><td><b>Golden / Death Cross</b></td><td>Croisement MA20 / MA60 (volume tolérant si absent/férié)</td></tr>
          <tr><td><b>Courbe nouvelles règles</b></td><td>Courbe comparative sur le graphique principal pour juger la pertinence en direct</td></tr>
        </tbody>
      </table>
      """,
      unsafe_allow_html=True,
  )