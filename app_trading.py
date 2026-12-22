from datetime import datetime, time
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange
import yfinance as yf

PARIS_TZ = ZoneInfo("Europe/Paris")
FICHIER_MEMOIRE = Path(__file__).resolve().parent / "memoire_trading_auto.json"

st.set_page_config(
    page_title="Trading Live H24 — BTC, Or & Pétrole",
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
      .box-timing-go {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid #10b981;
        border-radius: 12px;
        padding: 11px 14px;
        margin: 8px 0 12px 0;
        color: #d1fae5;
        font-size: 0.92rem;
      }
      .box-timing-wait {
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid #f59e0b;
        border-radius: 12px;
        padding: 11px 14px;
        margin: 8px 0 12px 0;
        color: #fef3c7;
        font-size: 0.92rem;
      }
      .box-favori {
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid #3b82f6;
        border-radius: 12px;
        padding: 10px 14px;
        margin: 8px 0 12px 0;
        color: #dbeafe;
        font-size: 0.92rem;
      }
      .box-opp {
        background: #11192c;
        border: 1px solid #2b3b5a;
        border-radius: 12px;
        padding: 10px 14px;
        margin: 8px 0 12px 0;
        color: #e2e8f0;
        font-size: 0.9rem;
      }
      .box-dual {
        background: #10192b;
        border: 1px solid #2a3d5e;
        border-radius: 12px;
        padding: 10px 14px;
        margin: 8px 0 12px 0;
        font-size: 0.9rem;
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
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid #10b981;
        border-radius: 12px;
        padding: 11px 15px;
        margin: 8px 0 12px 0;
        color: #a7f3d0;
        font-size: 0.94rem;
      }
      .box-inv-warn {
        background: rgba(245, 158, 11, 0.20);
        border: 2px solid #f59e0b;
        border-radius: 12px;
        padding: 12px 15px;
        margin: 8px 0 12px 0;
        color: #fef08a;
        font-weight: 800;
        font-size: 0.98rem;
      }
      .box-inv-hit {
        background: rgba(239, 68, 68, 0.25);
        border: 2px solid #ef4444;
        border-radius: 12px;
        padding: 12px 15px;
        margin: 8px 0 12px 0;
        color: #fecaca;
        font-weight: 800;
        font-size: 0.98rem;
      }
      .box-tp3-done {
        background: rgba(59, 130, 246, 0.16);
        border: 1px solid #60a5fa;
        border-radius: 12px;
        padding: 10px 14px;
        margin: 8px 0 12px 0;
        color: #93c5fd;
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
      .tag-wait {
        display: inline-block;
        background: rgba(245, 158, 11, 0.18);
        color: #fbbf24;
        border: 1px solid #f59e0b;
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.82rem;
        margin-left: 6px;
      }
      .tag-ok {
        display: inline-block;
        background: rgba(16, 185, 129, 0.18);
        color: #34d399;
        border: 1px solid #10b981;
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.82rem;
        margin-left: 6px;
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
      .table-lexique {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.9rem;
      }
      .table-lexique th, .table-lexique td {
        border: 1px solid #1e293b;
        padding: 8px 10px;
        text-align: left;
      }
      .table-lexique th {
        background-color: #131b2e;
        color: #93c5fd;
      }
      .table-lexique tr:nth-child(even) {
        background-color: #0f172a;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def maintenant_paris() -> datetime:
  return datetime.now(PARIS_TZ)


def heure_paris_maintenant() -> str:
  return maintenant_paris().strftime("%H:%M:%S")


def est_weekend_paris(dt_paris: datetime | None = None) -> bool:
  dt_ref = dt_paris if dt_paris is not None else maintenant_paris()
  return dt_ref.weekday() in (5, 6)


def actif_par_defaut_selon_jour(dt_paris: datetime | None = None) -> str:
  return "BTC-USD" if est_weekend_paris(dt_paris) else "GC=F"


def charger_memoire_disque() -> dict:
  if FICHIER_MEMOIRE.exists():
    try:
      data = json.loads(FICHIER_MEMOIRE.read_text(encoding="utf-8"))
      if isinstance(data, dict):
        return data
    except Exception:
      pass
  return {"ajustements_auto": {}, "journal_virtuel": []}


def sauvegarder_memoire_disque() -> None:
  try:
    payload = {
        "ajustements_auto": st.session_state.get("ajustements_auto", {}),
        "journal_virtuel": st.session_state.get("journal_virtuel", [])[:60],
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

if "plans_actifs" not in st.session_state:
  st.session_state.plans_actifs = {}
if "dernier_df_valide" not in st.session_state:
  st.session_state.dernier_df_valide = {}
if "zoom_pause_active" not in st.session_state:
  st.session_state.zoom_pause_active = False
if "ecarts_reperes" not in st.session_state:
  st.session_state.ecarts_reperes = {}
if "dernier_calcul_actif" not in st.session_state:
  st.session_state.dernier_calcul_actif = {}
if "trades_virtuels" not in st.session_state:
  st.session_state.trades_virtuels = {}
if "journal_virtuel" not in st.session_state:
  st.session_state.journal_virtuel = memoire_init.get("journal_virtuel", [])
if "ajustements_auto" not in st.session_state:
  st.session_state.ajustements_auto = memoire_init.get("ajustements_auto", {})
if "backtest_cache" not in st.session_state:
  st.session_state.backtest_cache = {}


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
    return {
        "nom": "Bitcoin (BTC)",
        "focus": (
            "BTC : 1h+5m sens, 1d contexte, 1m déclencheur & contre-signal"
            " SMC."
        ),
    }
  if cat == "or":
    return {
        "nom": "Or (GC=F)",
        "focus": (
            "Or : 1h+5m sens, CHoCH/Sweep/Flip, Distribution & Cup & Handle."
        ),
    }
  return {
      "nom": "Pétrole Brent (BZ=F)",
      "focus": (
          "Pétrole : 1h+5m sens, 1d contexte, 1m déclencheur & paliers TP1→TP3."
      ),
  }


def statut_marche_actif(symbole: str, dt_paris: datetime) -> dict:
  cat = categorie_actif(symbole)
  jour = dt_paris.weekday()
  heure_t = dt_paris.time()

  if cat == "crypto":
    if time(0, 0) <= heure_t < time(4, 0):
      return {
          "ouvert": True,
          "label": "PRÉ-OUVERTURE BTC / CRYPTO (00:00 - 04:00)",
          "detail": (
              "Pré-ouverture 00:00 - 04:00 puis négociation standard 04:00 -"
              " 00:00."
          ),
      }
    return {
        "ouvert": True,
        "label": "NÉGOCIATION STANDARD BTC / CRYPTO (04:00 - 00:00)",
        "detail": (
            "Séance standard 04:00 - 00:00 (pré-ouverture 00:00 - 04:00)."
        ),
    }

  if jour in (5, 6):
    return {
        "ouvert": False,
        "label": f"FERMÉ (Week-end — {profil_actif(symbole)['nom']} coupé)",
        "detail": "Or et pétrole fermés le week-end (Europe/Paris).",
    }
  if time(23, 0) <= heure_t or heure_t < time(0, 0):
    return {
        "ouvert": False,
        "label": "FERMÉ / PAUSE QUOTIDIENNE (23:00 - 00:00)",
        "detail": "Coupure journalière du marché (heure de Paris).",
    }
  return {
      "ouvert": True,
      "label": (
          "OUVERT (Flux actif — délai Yahoo ~10 min possible à l'ouverture)"
      ),
      "detail": (
          "Séance ouverte (coupure quotidienne 23:00 - 00:00, fermé week-end)."
      ),
  }


def formater_prix(val: float) -> str:
  if abs(val) >= 100:
    return f"{val:,.2f}"
  if abs(val) >= 1:
    return f"{val:,.4f}"
  return f"{val:.6f}"


def verifier_df_valide(df: pd.DataFrame, min_lignes: int = 20) -> bool:
  if df is None or df.empty or len(df) < min_lignes:
    return False
  requis = {"Open", "High", "Low", "Close"}
  if not requis.issubset(set(df.columns)):
    return False
  closes = pd.to_numeric(df["Close"], errors="coerce")
  if closes.isna().all() or float(closes.iloc[-1]) <= 0:
    return False
  return True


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


@st.cache_data(ttl=1.5)
def charger_donnees_brutes(
    symbole: str, periode: str, intervalle: str
) -> pd.DataFrame:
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
  return df_tmp


def charger_donnees(
    symbole: str, periode: str, intervalle: str, min_lignes: int = 20
) -> pd.DataFrame:
  cle_cache = f"{symbole}|{periode}|{intervalle}"
  df_fresh = charger_donnees_brutes(symbole, periode, intervalle)
  if verifier_df_valide(df_fresh, min_lignes=min_lignes):
    tick_rapide = recuperer_dernier_tick_rapide(symbole)
    if tick_rapide is not None and tick_rapide > 0:
      dernier_close = float(df_fresh["Close"].iloc[-1])
      if abs(tick_rapide - dernier_close) / max(dernier_close, 1e-9) < 0.05:
        df_fresh = df_fresh.copy()
        idx_last = df_fresh.index[-1]
        df_fresh.loc[idx_last, "Close"] = tick_rapide
        df_fresh.loc[idx_last, "High"] = max(
            float(df_fresh.loc[idx_last, "High"]), tick_rapide
        )
        df_fresh.loc[idx_last, "Low"] = min(
            float(df_fresh.loc[idx_last, "Low"]), tick_rapide
        )
    st.session_state.dernier_df_valide[cle_cache] = df_fresh
    return df_fresh
  return st.session_state.dernier_df_valide.get(cle_cache, pd.DataFrame())


# --- Règles ajoutées aujourd'hui : 1-B, 2-Option 1, 3-Prop. 1, 4-Validé ---
def _pivots_swing(
    highs: np.ndarray, lows: np.ndarray, ordre: int = 2
) -> tuple[list[int], list[int]]:
  n = len(highs)
  pics, creux = [], []
  for i in range(ordre, n - ordre):
    if highs[i] > float(np.max(highs[i - ordre : i])) and highs[i] >= float(
        np.max(highs[i + 1 : i + ordre + 1])
    ):
      pics.append(i)
    if lows[i] < float(np.min(lows[i - ordre : i])) and lows[i] <= float(
        np.min(lows[i + 1 : i + ordre + 1])
    ):
      creux.append(i)
  return pics, creux


def detecter_choch_6_types(
    df: pd.DataFrame, atr_v: float, prix_act: float
) -> dict:
  """3-Prop. 1 : Minor = alerte seule ; Major / Sweep + CHoCH / Flip = retournement."""
  vide = {
      "type_choch": "Aucun CHoCH",
      "biais": 0,
      "majeur": False,
      "niveau": None,
      "detail": "Pas de cassure récente",
  }
  if df is None or len(df) < 16:
    return vide
  fen = df.tail(min(len(df), 70))
  opens = fen["Open"].to_numpy(dtype=float)
  highs = fen["High"].to_numpy(dtype=float)
  lows = fen["Low"].to_numpy(dtype=float)
  closes = fen["Close"].to_numpy(dtype=float)
  atr = max(float(atr_v), prix_act * 0.0015, 1e-9)
  pics_m, creux_m = _pivots_swing(highs[:-1], lows[:-1], ordre=1)
  pics_s, creux_s = _pivots_swing(highs[:-1], lows[:-1], ordre=2)
  c_last, o_last = float(closes[-1]), float(opens[-1])
  corps_h = c_last > o_last and abs(c_last - o_last) >= atr * 0.25
  corps_b = c_last < o_last and abs(c_last - o_last) >= atr * 0.25

  if len(creux_s) >= 2 and len(pics_m) >= 1:
    l_ref, lh_ref = float(lows[creux_s[-1]]), float(highs[pics_m[-1]])
    if (
        float(np.min(lows[-4:])) < l_ref - atr * 0.08
        and c_last > l_ref
        and c_last > lh_ref
        and corps_h
    ):
      return {
          "type_choch": "Liquidity Sweep + CHoCH (CHoCH+)",
          "biais": 1,
          "majeur": True,
          "niveau": lh_ref,
          "detail": "Sweep SSL + CHoCH haussier",
      }
  if len(pics_s) >= 2 and len(creux_m) >= 1:
    h_ref, hl_ref = float(highs[pics_s[-1]]), float(lows[creux_m[-1]])
    if (
        float(np.max(highs[-4:])) > h_ref + atr * 0.08
        and c_last < h_ref
        and c_last < hl_ref
        and corps_b
    ):
      return {
          "type_choch": "Liquidity Sweep + CHoCH (CHoCH+)",
          "biais": -1,
          "majeur": True,
          "niveau": hl_ref,
          "detail": "Sweep BSL + CHoCH baissier",
      }
  if len(closes) >= 8:
    bas_z, haut_z = float(np.min(lows[-8:-3])), float(np.max(highs[-8:-3]))
    if (
        float(np.min(lows[-5:-2])) <= bas_z + atr * 0.35
        and float(np.max(highs[-3:-1])) > haut_z
        and corps_h
    ):
      return {
          "type_choch": "Flip CHoCH (D2S Flip)",
          "biais": 1,
          "majeur": True,
          "niveau": haut_z,
          "detail": "Flip haussier",
      }
    if (
        float(np.max(highs[-5:-2])) >= haut_z - atr * 0.35
        and float(np.min(lows[-3:-1])) < bas_z
        and corps_b
    ):
      return {
          "type_choch": "Flip CHoCH (S2D Flip)",
          "biais": -1,
          "majeur": True,
          "niveau": bas_z,
          "detail": "Flip baissier",
      }
  if len(pics_s) >= 2 and len(creux_s) >= 2:
    if c_last > float(highs[pics_s[-1]]) and corps_h:
      return {
          "type_choch": "Major CHoCH (Bullish Reversal)",
          "biais": 1,
          "majeur": True,
          "niveau": float(highs[pics_s[-1]]),
          "detail": "Cassure majeure",
      }
    if c_last < float(lows[creux_s[-1]]) and corps_b:
      return {
          "type_choch": "Major CHoCH (Bearish Reversal)",
          "biais": -1,
          "majeur": True,
          "niveau": float(lows[creux_s[-1]]),
          "detail": "Cassure majeure",
      }
  if len(pics_m) >= 2 and c_last > float(highs[pics_m[-1]]) and corps_h:
    return {
        "type_choch": "Bullish CHoCH (Reversal)",
        "biais": 1,
        "majeur": False,
        "niveau": float(highs[pics_m[-1]]),
        "detail": "Alerte seule",
    }
  if len(creux_m) >= 2 and c_last < float(lows[creux_m[-1]]) and corps_b:
    return {
        "type_choch": "Bearish CHoCH (Reversal)",
        "biais": -1,
        "majeur": False,
        "niveau": float(lows[creux_m[-1]]),
        "detail": "Alerte seule",
    }
  h_int, l_int = float(np.max(highs[-5:-1])), float(np.min(lows[-5:-1]))
  if c_last > h_int:
    return {
        "type_choch": "Minor CHoCH (Internal)",
        "biais": 1,
        "majeur": False,
        "niveau": h_int,
        "detail": "Alerte interne",
    }
  if c_last < l_int:
    return {
        "type_choch": "Minor CHoCH (Internal)",
        "biais": -1,
        "majeur": False,
        "niveau": l_int,
        "detail": "Alerte interne",
    }
  return vide


def detecter_distribution_et_cup_handle(
    df: pd.DataFrame, atr_v: float, prix_act: float
) -> dict:
  """4-Validé : Distribution & Cup & Handle."""
  res = {
      "distribution_active": False,
      "distribution_niveau_bas": None,
      "cup_handle_actif": False,
      "cup_handle_casse": False,
      "cup_handle_neckline": None,
  }
  if df is None or len(df) < 28:
    return res
  fen = df.tail(min(len(df), 80))
  highs = fen["High"].to_numpy(dtype=float)
  lows = fen["Low"].to_numpy(dtype=float)
  closes = fen["Close"].to_numpy(dtype=float)
  n = len(closes)
  atr = max(float(atr_v), prix_act * 0.0015, 1e-9)
  if n >= 30:
    montee = float(highs[n // 2] - lows[0]) > atr * 2.5
    box_h, box_l = float(np.max(highs[-22:-4])), float(np.min(lows[-22:-4]))
    if (
        montee
        and 0 < (box_h - box_l) <= atr * 3.2
        and prix_act >= box_l - atr * 0.4
    ):
      res["distribution_active"] = True
      res["distribution_niveau_bas"] = box_l
  if n >= 26:
    gauche_h = float(np.max(highs[-26:-16]))
    creux_u = float(np.min(lows[-18:-7]))
    bord_droit = float(np.max(highs[-10:-4]))
    anse_l = float(np.min(lows[-6:-1]))
    prof = gauche_h - creux_u
    if (
        prof > atr * 1.4
        and abs(bord_droit - gauche_h) <= prof * 0.35
        and 0 < (bord_droit - anse_l) <= prof * 0.55
        and anse_l > creux_u + prof * 0.35
    ):
      res["cup_handle_actif"] = True
      res["cup_handle_neckline"] = bord_droit
      res["cup_handle_casse"] = bool(closes[-1] > bord_droit)
  return res


def detecter_faux_signal_et_contre_signal(
    df: pd.DataFrame,
    atr_v: float,
    prix_act: float,
    choch_info: dict,
    dist_cup: dict,
) -> dict:
  """1-B : Contre-signal explicite sur faux breakout / sweep + réintégration."""
  vide = {
      "faux_signal": False,
      "type_piege": "",
      "contre_sens": None,
      "contre_label": "",
      "entree_contre": None,
      "stop_contre": None,
      "tp1_contre": None,
  }
  if df is None or len(df) < 10:
    return vide
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  atr = max(float(atr_v), prix_act * 0.0015, 1e-9)
  h_prec, l_prec = float(np.max(highs[-12:-2])), float(np.min(lows[-12:-2]))
  h_rec, l_rec = float(np.max(highs[-3:])), float(np.min(lows[-3:]))
  c_last = float(closes[-1])

  if (h_rec > h_prec + atr * 0.12 and c_last < h_prec) or (
      dist_cup.get("cup_handle_actif")
      and dist_cup.get("distribution_active")
      and c_last < float(dist_cup.get("cup_handle_neckline") or prix_act)
  ):
    return {
        "faux_signal": True,
        "type_piege": "Faux BUY / Sweep BSL + réintégration",
        "contre_sens": False,
        "contre_label": "CONTRE-SIGNAL SELL",
        "entree_contre": prix_act,
        "stop_contre": max(h_rec, prix_act) + atr * 0.85,
        "tp1_contre": max(0.0001, prix_act - atr * 1.15),
    }
  if l_rec < l_prec - atr * 0.12 and c_last > l_prec:
    return {
        "faux_signal": True,
        "type_piege": "Faux SELL / Sweep SSL + réintégration",
        "contre_sens": True,
        "contre_label": "CONTRE-SIGNAL BUY",
        "entree_contre": prix_act,
        "stop_contre": max(0.0001, min(l_rec, prix_act) - atr * 0.85),
        "tp1_contre": prix_act + atr * 1.15,
    }
  return vide


def analyser_hierarchie_ut(symbole: str, offset_repere: float) -> dict:
  """2-Option 1 : 1h + 5m pour le sens principal, 1d en contexte, 1m en déclencheur."""
  res = {"1d": None, "1h": None, "5m": None, "1m": None, "aligne_1h_5m": False}
  for ut, per in [("1d", "1y"), ("1h", "1mo"), ("5m", "5d"), ("1m", "1d")]:
    df_u = charger_donnees(symbole, per, ut, min_lignes=20)
    if df_u is None or df_u.empty:
      continue
    df_c = df_u.copy()
    if offset_repere != 0.0:
      for col in ("Open", "High", "Low", "Close"):
        if col in df_c.columns:
          df_c[col] = df_c[col] + offset_repere
    p_u = float(df_c["Close"].iloc[-1])
    atr_s = AverageTrueRange(
        high=df_c["High"],
        low=df_c["Low"],
        close=df_c["Close"],
        window=min(14, len(df_c)),
    ).average_true_range()
    atr_u = (
        float(atr_s.iloc[-1])
        if pd.notna(atr_s.iloc[-1]) and atr_s.iloc[-1] > 0
        else p_u * 0.01
    )
    smc_u = analyser_structure_smc(df_c, atr_u, p_u)
    choch_u = detecter_choch_6_types(df_c, atr_u, p_u)
    res[ut] = {
        "biais": smc_u["biais_structure"],
        "choch": choch_u["type_choch"],
        "majeur": choch_u["majeur"],
    }
  b1h = (res["1h"] or {}).get("biais")
  b5m = (res["5m"] or {}).get("biais")
  res["aligne_1h_5m"] = bool(b1h is not None and b5m is not None and b1h == b5m)
  return res


# --- Fonctions d'origine conservées ---
def analyser_capture_locale(fichier_img) -> dict | None:
  if fichier_img is None:
    return None
  try:
    from PIL import Image

    fichier_img.seek(0)
    img = Image.open(fichier_img).convert("RGB")
    w, h = img.size
    zone = img.crop(
        (int(w * 0.45), int(h * 0.10), int(w * 0.95), int(h * 0.85))
    )
    arr = np.asarray(zone, dtype=np.int16)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    px_verts = int(np.sum((g > r + 25) & (g > b + 20) & (g > 80)))
    px_rouges = int(np.sum((r > g + 25) & (r > b + 20) & (r > 80)))
    total = px_verts + px_rouges

    if total < 50:
      return {
          "biais": 0,
          "pct_vert": 50.0,
          "resume": "Capture reçue (couleurs bougies peu nettes / neutre)",
      }

    pct_vert = (px_verts / total) * 100.0
    if pct_vert >= 56.0:
      return {
          "biais": 1,
          "pct_vert": pct_vert,
          "resume": f"Capture récente plutôt HAUSSIÈRE ({pct_vert:.0f}% vert)",
      }
    if pct_vert <= 44.0:
      return {
          "biais": -1,
          "pct_vert": pct_vert,
          "resume": (
              f"Capture récente plutôt BAISSIÈRE ({100 - pct_vert:.0f}% rouge)"
          ),
      }
    return {
        "biais": 0,
        "pct_vert": pct_vert,
        "resume": f"Capture équilibrée / indécision ({pct_vert:.0f}% vert)",
    }
  except ImportError:
    return {
        "biais": 0,
        "pct_vert": 50.0,
        "resume": "Installe Pillow (`pip install pillow`) pour lire l'image",
    }
  except Exception:
    return {
        "biais": 0,
        "pct_vert": 50.0,
        "resume": "Capture non lisible (neutre)",
    }


def estimer_biais_visuel_graphique(
    df_graph: pd.DataFrame, atr_1h: float
) -> dict:
  if df_graph is None or len(df_graph) < 12:
    return {
        "biais": 0,
        "pente_pct": 0.0,
        "cible_proj": None,
        "resume": "Graphique trop court",
    }

  fen = df_graph.tail(24)
  closes = fen["Close"].to_numpy(dtype=float)
  highs = fen["High"].to_numpy(dtype=float)
  lows = fen["Low"].to_numpy(dtype=float)
  opens = fen["Open"].to_numpy(dtype=float)

  x = np.arange(len(closes), dtype=float)
  pente = float(np.polyfit(x, closes, 1)[0])
  dernier = float(closes[-1])
  pente_pct = (pente * len(closes) / max(dernier, 1e-9)) * 100.0

  corps_haut = np.maximum(opens, closes)
  corps_bas = np.minimum(opens, closes)
  meche_haut = float(np.sum(np.maximum(0.0, highs[-6:] - corps_haut[-6:])))
  meche_bas = float(np.sum(np.maximum(0.0, corps_bas[-6:] - lows[-6:])))

  score_visuel = 0
  if pente_pct > 0.15:
    score_visuel += 1
  elif pente_pct < -0.15:
    score_visuel -= 1

  if meche_bas > meche_haut * 1.25:
    score_visuel += 1
  elif meche_haut > meche_bas * 1.25:
    score_visuel -= 1

  pas_proj = max(atr_1h * 0.65, dernier * 0.002)
  if score_visuel > 0:
    cible_proj = dernier + pas_proj
    resume = f"Penche HAUSSIER ({pente_pct:+.2f}%, soutien mèches basses)"
  elif score_visuel < 0:
    cible_proj = max(0.0001, dernier - pas_proj)
    resume = f"Penche BAISSIER ({pente_pct:+.2f}%, rejet mèches hautes)"
  else:
    cible_proj = dernier
    resume = f"Équilibré / Range ({pente_pct:+.2f}%)"

  return {
      "biais": score_visuel,
      "pente_pct": pente_pct,
      "cible_proj": cible_proj,
      "resume": resume,
  }


def obtenir_ajustement_auto(cle_mem: str) -> dict:
  if cle_mem not in st.session_state.ajustements_auto:
    st.session_state.ajustements_auto[cle_mem] = {
        "mult_stop_bonus": 0.0,
        "mult_tp1_bonus": 0.0,
        "seuil_confirmation_bonus": 0,
        "marge_entree_bonus": 0.0,
        "wins": 0,
        "losses": 0,
        "tp1_hits": 0,
        "tp2_hits": 0,
        "tp3_hits": 0,
        "entries_hits": 0,
        "repli_ok": 0,
        "repli_ko": 0,
        "bt_essais": 0,
        "bt_tp1_pct": 0.0,
        "bt_stop_pct": 0.0,
        "dernier_ajustement": "Apprentissage continu actif (Yahoo + repère XTB)",
    }
  else:
    aj_ex = st.session_state.ajustements_auto[cle_mem]
    aj_ex.setdefault("mult_tp1_bonus", 0.0)
    aj_ex.setdefault("seuil_confirmation_bonus", 0)
    aj_ex.setdefault("marge_entree_bonus", 0.0)
    aj_ex.setdefault("repli_ok", 0)
    aj_ex.setdefault("repli_ko", 0)
  return st.session_state.ajustements_auto[cle_mem]


def executer_essais_historiques(
    cle_mem: str, df_graph: pd.DataFrame, mult_stop_base: float
) -> dict:
  if df_graph is None or len(df_graph) < 25:
    return {"essais": 0, "tp1_pct": 0.0, "stop_pct": 0.0, "marqueurs": []}

  cle_bt = f"{cle_mem}|{len(df_graph)}|{str(df_graph.index[-1])}"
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

  essais = 0
  tp1_ok_cnt = 0
  stop_ok_cnt = 0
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
      haut_bougie_cible = max(
          float(np.max(highs[max(0, i - 2) : i + 2])),
          entree_i + max(atr_i * 0.65, entree_i * 0.0025),
      )
      tp1_i = entree_i + (haut_bougie_cible - entree_i) * mult_tp1_courant
      stop_i = max(0.0001, entree_i - stop_dist)
    else:
      bas_bougie_cible = min(
          float(np.min(lows[max(0, i - 2) : i + 2])),
          entree_i - max(atr_i * 0.65, entree_i * 0.0025),
      )
      tp1_i = max(
          0.0001, entree_i - (entree_i - bas_bougie_cible) * mult_tp1_courant
      )
      stop_i = entree_i + stop_dist

    essais += 1
    issue = "EN COURS"
    for j in range(i + 1, min(len(df_graph), i + 7)):
      if hausse_i:
        if highs[j] >= tp1_i:
          tp1_ok_cnt += 1
          issue = "TP1 ✓"
          break
        if lows[j] <= stop_i:
          stop_ok_cnt += 1
          issue = "STOP 🛑"
          break
      else:
        if lows[j] <= tp1_i:
          tp1_ok_cnt += 1
          issue = "TP1 ✓"
          break
        if highs[j] >= stop_i:
          stop_ok_cnt += 1
          issue = "STOP 🛑"
          break

    if issue != "EN COURS":
      marqueurs.append({
          "x": idx_arr[i],
          "y": entree_i,
          "issue": issue,
          "sens": "BUY" if hausse_i else "SELL",
      })

  tp1_pct = round((tp1_ok_cnt / essais) * 100.0, 1) if essais > 0 else 0.0
  stop_pct = round((stop_ok_cnt / essais) * 100.0, 1) if essais > 0 else 0.0

  aj["bt_essais"] = essais
  aj["bt_tp1_pct"] = tp1_pct
  aj["bt_stop_pct"] = stop_pct
  if essais > 0:
    if tp1_pct < 48.0:
      aj["mult_stop_bonus"] = round(
          min(0.45, float(aj["mult_stop_bonus"]) + 0.03), 3
      )
      aj["mult_tp1_bonus"] = round(
          max(-0.35, float(aj["mult_tp1_bonus"]) - 0.04), 3
      )
      aj["marge_entree_bonus"] = round(
          min(0.45, float(aj.get("marge_entree_bonus", 0.0)) + 0.04), 3
      )
      aj["seuil_confirmation_bonus"] = int(
          min(3, int(aj.get("seuil_confirmation_bonus", 0)) + 1)
      )
      aj["dernier_ajustement"] = (
          f"Essais bas ({tp1_pct}%) → Entrée reculée, Stop élargi, TP1"
          f" rapproché ({aj['mult_tp1_bonus']:+.2f}) & filtre renforcé"
          f" (+{aj['seuil_confirmation_bonus']})"
      )
    elif tp1_pct >= 65.0:
      aj["mult_stop_bonus"] = round(
          max(-0.15, float(aj["mult_stop_bonus"]) - 0.01), 3
      )
      aj["mult_tp1_bonus"] = round(
          min(0.20, float(aj["mult_tp1_bonus"]) + 0.02), 3
      )
      aj["marge_entree_bonus"] = round(
          max(0.0, float(aj.get("marge_entree_bonus", 0.0)) - 0.02), 3
      )
      aj["seuil_confirmation_bonus"] = int(
          max(0, int(aj.get("seuil_confirmation_bonus", 0)) - 1)
      )
  sauvegarder_memoire_disque()

  res = {
      "essais": essais,
      "tp1_pct": tp1_pct,
      "stop_pct": stop_pct,
      "marqueurs": marqueurs[-25:],
  }
  st.session_state.backtest_cache[cle_bt] = res
  return res


def analyser_anatomie_bougies(df: pd.DataFrame) -> dict:
  if df is None or len(df) < 3:
    return {
        "lecture_bougie": "Lecture neutre",
        "biais_bougie": 0,
        "ratio_corps_pct": 0.0,
    }
  idx_ref = -2 if len(df) >= 4 else -1
  o_v = float(df["Open"].iloc[idx_ref])
  h_v = float(df["High"].iloc[idx_ref])
  l_v = float(df["Low"].iloc[idx_ref])
  c_v = float(df["Close"].iloc[idx_ref])
  amplitude = max(h_v - l_v, 1e-9)
  corps = abs(c_v - o_v)
  meche_haut = max(0.0, h_v - max(o_v, c_v))
  meche_bas = max(0.0, min(o_v, c_v) - l_v)
  ratio_corps_pct = min(100.0, (corps / amplitude) * 100.0)
  ratio_meche_bas = meche_bas / amplitude
  ratio_meche_haut = meche_haut / amplitude
  if corps < amplitude * 0.22 and max(ratio_meche_bas, ratio_meche_haut) > 0.38:
    if ratio_meche_bas > ratio_meche_haut:
      return {
          "lecture_bougie": (
              f"Rejet bas / indécision ({ratio_corps_pct:.0f}% corps)"
          ),
          "biais_bougie": 1,
          "ratio_corps_pct": ratio_corps_pct,
      }
    return {
        "lecture_bougie": (
            f"Rejet haut / indécision ({ratio_corps_pct:.0f}% corps)"
        ),
        "biais_bougie": -1,
        "ratio_corps_pct": ratio_corps_pct,
    }
  if c_v >= o_v and ratio_corps_pct >= 60.0:
    return {
        "lecture_bougie": (
            f"Bougie haussière franche ({ratio_corps_pct:.0f}% corps)"
        ),
        "biais_bougie": 2,
        "ratio_corps_pct": ratio_corps_pct,
    }
  if c_v < o_v and ratio_corps_pct >= 60.0:
    return {
        "lecture_bougie": (
            f"Bougie baissière franche ({ratio_corps_pct:.0f}% corps)"
        ),
        "biais_bougie": -2,
        "ratio_corps_pct": ratio_corps_pct,
    }
  return {
      "lecture_bougie": f"Bougie mixte / IC ({ratio_corps_pct:.0f}% corps)",
      "biais_bougie": 0,
      "ratio_corps_pct": ratio_corps_pct,
  }


def calculer_vwap_serie(df: pd.DataFrame, fenetre: int = 24) -> pd.Series:
  tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
  if "Volume" in df.columns:
    vol = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
    if float(vol.tail(fenetre).sum()) > 0:
      pv_cum = (tp * vol).rolling(window=min(fenetre, len(df)), min_periods=1).sum()
      v_cum = (
          vol.rolling(window=min(fenetre, len(df)), min_periods=1)
          .sum()
          .replace(0, np.nan)
      )
      return (pv_cum / v_cum).bfill().ffill()
  return tp.rolling(window=min(fenetre, len(df)), min_periods=1).mean()


def detecter_rejets_vwap(
    df: pd.DataFrame, vwap_series: pd.Series, atr_v: float
) -> dict:
  if len(df) < 8:
    return {"rejets_haut": 0, "rejets_bas": 0, "note_vwap": "VWAP neutre"}
  highs = df["High"].to_numpy(dtype=float)[-18:]
  lows = df["Low"].to_numpy(dtype=float)[-18:]
  closes = df["Close"].to_numpy(dtype=float)[-18:]
  vwaps = vwap_series.to_numpy(dtype=float)[-18:]
  tol = max(atr_v * 0.28, float(closes[-1]) * 0.0012)
  rejets_haut = sum(
      1
      for i in range(1, len(closes))
      if highs[i] >= vwaps[i] - tol and closes[i] < vwaps[i] - tol * 0.15
  )
  rejets_bas = sum(
      1
      for i in range(1, len(closes))
      if lows[i] <= vwaps[i] + tol and closes[i] > vwaps[i] + tol * 0.15
  )
  if rejets_haut >= 2:
    note_vwap = f"{rejets_haut} rejets sous VWAP → pression vendeuse"
  elif rejets_bas >= 2:
    note_vwap = f"{rejets_bas} rebonds sur VWAP → soutien acheteur"
  else:
    note_vwap = "Surveillance VWAP"
  return {
      "rejets_haut": rejets_haut,
      "rejets_bas": rejets_bas,
      "note_vwap": note_vwap,
  }


def detecter_fvg_imbalance(
    df: pd.DataFrame, prix_act: float, atr_v: float, max_fvg: int = 3
) -> list[dict]:
  if df is None or len(df) < 4:
    return []
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  seuil = max(atr_v * 0.30, prix_act * 0.0012)
  zones = []
  for i in range(max(1, len(df) - 70), len(df) - 1):
    if lows[i + 1] > highs[i - 1] + seuil:
      bas_z, haut_z = float(highs[i - 1]), float(lows[i + 1])
      if float(np.min(lows[i + 1 :])) > bas_z + (haut_z - bas_z) * 0.20:
        zones.append({
            "type": "FVG haussier",
            "bas": bas_z,
            "haut": haut_z,
            "dist": abs(prix_act - 0.5 * (bas_z + haut_z)),
        })
    elif highs[i + 1] < lows[i - 1] - seuil:
      bas_z, haut_z = float(highs[i + 1]), float(lows[i - 1])
      if float(np.max(highs[i + 1 :])) < haut_z - (haut_z - bas_z) * 0.20:
        zones.append({
            "type": "FVG baissier",
            "bas": bas_z,
            "haut": haut_z,
            "dist": abs(prix_act - 0.5 * (bas_z + haut_z)),
        })
  zones.sort(key=lambda z: z["dist"])
  return zones[:max_fvg]


def detecter_orderblocks(
    df: pd.DataFrame, prix_act: float, atr_v: float
) -> dict:
  if df is None or len(df) < 6:
    return {"demand": None, "supply": None}
  opens = df["Open"].to_numpy(dtype=float)
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  demand = supply = None
  seuil = max(atr_v * 0.85, prix_act * 0.0025)
  for i in range(len(df) - 3, max(1, len(df) - 55), -1):
    if demand is None and closes[i] < opens[i]:
      if float(np.max(highs[i + 1 : min(len(df), i + 4)])) - lows[i] >= seuil:
        demand = {
            "bas": float(lows[i]),
            "haut": float(max(opens[i], highs[i])),
            "label": "OB H4 / Demand",
        }
    if supply is None and closes[i] > opens[i]:
      if highs[i] - float(np.min(lows[i + 1 : min(len(df), i + 4)])) >= seuil:
        supply = {
            "bas": float(min(opens[i], lows[i])),
            "haut": float(highs[i]),
            "label": "OB H1 / Supply",
        }
    if demand is not None and supply is not None:
      break
  return {"demand": demand, "supply": supply}


def calculer_zone_fib_equilibre(df: pd.DataFrame, prix_act: float) -> dict:
  fen = df.tail(min(len(df), 60))
  swing_low = float(fen["Low"].min())
  swing_high = float(fen["High"].max())
  amp = max(swing_high - swing_low, 1e-9)
  fen_24 = df.tail(min(len(df), 24))
  eq_50 = swing_low + 0.50 * amp
  return {
      "swing_low": swing_low,
      "swing_high": swing_high,
      "eq_50": eq_50,
      "fib_618": swing_high - 0.618 * amp,
      "fib_705": swing_high - 0.705 * amp,
      "fib_786": swing_high - 0.786 * amp,
      "crt_d_h": float(fen_24["High"].max()),
      "crt_d_l": float(fen_24["Low"].min()),
      "position_txt": (
          "Zone DISCOUNT (< 0.5)" if prix_act <= eq_50 else "Zone PREMIUM (> 0.5)"
      ),
  }


def analyser_structure_smc(
    df: pd.DataFrame, atr_v: float, prix_act: float
) -> dict:
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  n = len(df)
  pics_idx, creux_idx = [], []
  for i in range(max(1, n - 50), n - 1):
    if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]:
      pics_idx.append(i)
    if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]:
      creux_idx.append(i)
  structure_label = "Range (EQH / EQL)"
  biais_structure = None
  evenement_smc = "Surveillance BOS / CHoCH"
  cassure_structure_validee = False
  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    h_prev, h_last = float(highs[pics_idx[-2]]), float(highs[pics_idx[-1]])
    l_prev, l_last = float(lows[creux_idx[-2]]), float(lows[creux_idx[-1]])
    if h_last > h_prev and l_last > l_prev:
      structure_label = "Haussière (HH / HL)"
      if prix_act < l_last - atr_v * 0.05:
        biais_structure, cassure_structure_validee = False, True
        evenement_smc = f"CHoCH baissier ({formater_prix(l_last)})"
      elif prix_act > h_last + atr_v * 0.05:
        biais_structure, cassure_structure_validee = True, True
        evenement_smc = f"BOS haussier ({formater_prix(h_last)})"
      else:
        biais_structure = True
        evenement_smc = "Continuation HH/HL"
    elif h_last < h_prev and l_last < l_prev:
      structure_label = "Baissière (LH / LL)"
      if prix_act > h_last + atr_v * 0.05:
        biais_structure, cassure_structure_validee = True, True
        evenement_smc = f"CHoCH haussier ({formater_prix(h_last)})"
      elif prix_act < l_last - atr_v * 0.05:
        biais_structure, cassure_structure_validee = False, True
        evenement_smc = f"BOS baissier ({formater_prix(l_last)})"
      else:
        biais_structure = False
        evenement_smc = "Continuation LH/LL"
  phase_cycle = (
      "Expansion"
      if (n >= 6 and abs(float(closes[-1] - closes[-6])) > atr_v * 2.2)
      else "Transition / Range"
  )
  return {
      "pics_idx": pics_idx,
      "creux_idx": creux_idx,
      "structure_label": structure_label,
      "biais_structure": biais_structure,
      "evenement_smc": evenement_smc,
      "cassure_structure_validee": cassure_structure_validee,
      "phase_cycle": phase_cycle,
  }


def calculer_liquidite_et_structure(
    df: pd.DataFrame,
    prix_act: float,
    atr_v: float,
    sens_precedent: bool | None = None,
) -> dict:
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  opens = df["Open"].to_numpy(dtype=float)
  n = len(df)
  smc = analyser_structure_smc(df, atr_v, prix_act)
  marge_prix = max(atr_v * 0.25, prix_act * 0.001)
  bsl_c = sorted([
      float(highs[i])
      for i in smc["pics_idx"]
      if float(highs[i]) > prix_act + marge_prix
  ])
  ssl_c = sorted(
      [
          float(lows[i])
          for i in smc["creux_idx"]
          if float(lows[i]) < prix_act - marge_prix
      ],
      reverse=True,
  )
  ecart_min = max(atr_v * 0.35, prix_act * 0.0012)
  bsl_3, ssl_3 = [], []
  for lv in bsl_c:
    if all(abs(lv - x) >= ecart_min for x in bsl_3):
      bsl_3.append(lv)
    if len(bsl_3) == 3:
      break
  for lv in ssl_c:
    if all(abs(lv - x) >= ecart_min for x in ssl_3):
      ssl_3.append(lv)
    if len(ssl_3) == 3:
      break
  pas_base = max(atr_v * 0.65, prix_act * 0.002)
  while len(bsl_3) < 3:
    bsl_3.append(
        (bsl_3[-1] if bsl_3 else prix_act) + pas_base * (0.75 + 0.45 * len(bsl_3))
    )
  while len(ssl_3) < 3:
    ssl_3.append(
        max(
            0.0001,
            (ssl_3[-1] if ssl_3 else prix_act)
            - pas_base * (0.75 + 0.45 * len(ssl_3)),
        )
    )

  vwap_serie = calculer_vwap_serie(df, fenetre=24)
  vwap_info = detecter_rejets_vwap(df, vwap_serie, atr_v)
  anat_info = analyser_anatomie_bougies(df)
  ema_court = float(
      EMAIndicator(close=df["Close"], window=min(9, n)).ema_indicator().iloc[-1]
  )
  ema_21 = float(
      EMAIndicator(close=df["Close"], window=min(21, n)).ema_indicator().iloc[-1]
  )
  rsi_act = float(
      RSIIndicator(close=df["Close"], window=min(14, n)).rsi().iloc[-1]
  )

  bougies_vertes_4 = (
      int(np.sum(closes[-4:] >= opens[-4:])) if n >= 4 else int(closes[-1] >= opens[-1])
  )
  score_h = (
      (2 if smc["biais_structure"] is True else 0)
      + (2 if bougies_vertes_4 >= 3 else 0)
      + (1 if ema_court >= ema_21 else 0)
      + (1 if rsi_act >= 50 else 0)
  )
  score_b = (
      (2 if smc["biais_structure"] is False else 0)
      + (2 if bougies_vertes_4 <= 1 else 0)
      + (1 if ema_court <= ema_21 else 0)
      + (1 if rsi_act <= 50 else 0)
  )
  sens_cible = (
      bool(smc["biais_structure"])
      if smc["biais_structure"] is not None
      else bool(score_h >= score_b)
  )
  haut_zone_6 = float(np.max(highs[-7:-1])) if n >= 7 else float(highs[-1])
  bas_zone_6 = float(np.min(lows[-7:-1])) if n >= 7 else float(lows[-1])

  return {
      "bsl": bsl_3,
      "ssl": ssl_3,
      "fvg_zones": detecter_fvg_imbalance(df, prix_act, atr_v, max_fvg=3),
      "obs": detecter_orderblocks(df, prix_act, atr_v),
      "fib_info": calculer_zone_fib_equilibre(df, prix_act),
      "vwap": float(vwap_serie.iloc[-1]),
      "vwap_info": vwap_info,
      "structure_label": smc["structure_label"],
      "biais_structure": smc["biais_structure"],
      "evenement_smc": smc["evenement_smc"],
      "phase_cycle": smc["phase_cycle"],
      "lecture_bougie": anat_info["lecture_bougie"],
      "sens_brut": sens_cible,
      "retournement_rapide": bool(smc["cassure_structure_validee"]),
      "compression_active": bool((haut_zone_6 - bas_zone_6) < atr_v * 1.45),
      "score_hausse": score_h,
      "score_baisse": score_b,
      "ema_21": ema_court,
      "ema_50": ema_21,
      "rsi_act": rsi_act,
      "structure_txt": f"{smc['structure_label']} | {smc['evenement_smc']}",
      "ralentissement": bool(
          abs(float(closes[-1] - closes[-2])) < atr_v * 0.18
      ),
      "haut_recent": float(np.max(highs[-3:])),
      "bas_recent": float(np.min(lows[-3:])),
      "plus_bas_8": float(np.min(lows[-8:])) if n >= 8 else float(np.min(lows)),
      "plus_haut_8": (
          float(np.max(highs[-8:])) if n >= 8 else float(np.max(highs))
      ),
  }


def evaluer_3_bougies_persistant(
    df,
    sens_brut,
    retournement_rapide,
    ema_rapide,
    ema_lente,
    rsi_val,
    filtre_rsi_tendance,
    verrou_3_bougies,
    forcer_3_sur_3,
):
  if forcer_3_sur_3:
    return sens_brut, 3, True
  closes_3 = df["Close"].iloc[-4:-1].to_numpy(dtype=float)
  opens_3 = df["Open"].iloc[-4:-1].to_numpy(dtype=float)
  validees = (
      int(np.sum(closes_3 >= opens_3))
      if sens_brut
      else int(np.sum(closes_3 <= opens_3))
  )
  return sens_brut, validees, validees >= 3


def est_bsl_franchi(niveau, prix_act, haut_recent):
  return bool(prix_act >= niveau or haut_recent >= niveau)


def est_ssl_franchi(niveau, prix_act, bas_recent):
  return bool(prix_act <= niveau or bas_recent <= niveau)


def formater_statut_bsl(niveau, prix_act, haut_recent):
  if est_bsl_franchi(niveau, prix_act, haut_recent):
    return f'<span class="badge-vert">{formater_prix(niveau)} (FRANCHI ✓)</span>'
  return f'<span class="badge-rouge">{formater_prix(niveau)} (ATTENTE)</span>'


def formater_statut_ssl(niveau, prix_act, bas_recent):
  if est_ssl_franchi(niveau, prix_act, bas_recent):
    return f'<span class="badge-rouge">{formater_prix(niveau)} (CASSÉ)</span>'
  return f'<span class="badge-vert">{formater_prix(niveau)} (INTACT)</span>'


# --- Sidebar (conservée) ---
config_horizon = {
    "1h (moyen)": {"periode": "2mo", "intervalle": "1h", "mult_stop": 1.15},
    "5m (scalp XTB)": {
        "periode": "5d",
        "intervalle": "5m",
        "mult_stop": 1.00,
    },
    "15m (rapide)": {"periode": "10d", "intervalle": "15m", "mult_stop": 1.05},
    "1d (journalier)": {"periode": "1y", "intervalle": "1d", "mult_stop": 1.25},
}
config_chiffres_rapides = {
    "1m (vérifié)": {"periode": "1d", "intervalle": "1m"},
    "5m (vérifié)": {"periode": "5d", "intervalle": "5m"},
}

dt_paris_init = maintenant_paris()
est_we_init = est_weekend_paris(dt_paris_init)
actif_defaut_init = actif_par_defaut_selon_jour(dt_paris_init)

st.sidebar.header("1. BTC, Or & Pétrole")
liste_brute = st.sidebar.text_area(
    "Actifs suivis (BTC, Or, Pétrole)",
    value="BTC-USD, GC=F, BZ=F",
    height=68,
)
tickers_saisis = [t.strip().upper() for t in liste_brute.split(",") if t.strip()] or [
    "BTC-USD",
    "GC=F",
    "BZ=F",
]
tickers = sorted(
    tickers_saisis,
    key=lambda x: (0 if x == actif_defaut_init else 1, tickers_saisis.index(x)),
)

periode_courante = "weekend" if est_we_init else "semaine"
if (
    st.session_state.get("periode_jour_precedente") != periode_courante
    or st.session_state.get("actif_affiche") not in tickers
):
  st.session_state["periode_jour_precedente"] = periode_courante
  st.session_state["actif_affiche"] = (
      actif_defaut_init if actif_defaut_init in tickers else tickers[0]
  )

actif_cible = st.sidebar.selectbox(
    "Actif affiché", options=tickers, key="actif_affiche"
)
mode_lecture_journee = st.sidebar.selectbox(
    "Lecture Journée (1d) vs À l'heure",
    options=[
        "Option B : Côte à côte (Journée 1d + À l'heure)",
        "Option A : Journée (1d) filtre le sens à l'heure",
    ],
    index=0,
)
horizon_choix = st.sidebar.selectbox(
    "Bougies graphique", options=list(config_horizon.keys()), index=0
)
cfg = config_horizon[horizon_choix]
chiffres_choix = st.sidebar.selectbox(
    "Bougies chiffres (1m / 5m)",
    options=list(config_chiffres_rapides.keys()),
    index=0,
)
cfg_rapide = config_chiffres_rapides[chiffres_choix]
contexte_catalyseur = st.sidebar.selectbox(
    "Contexte marché",
    options=[
        "Neutre (lecture graphique pure)",
        "Impulsion / catalyseur favorable",
        "Pression / catalyseur défavorable",
        "Compression / figure fragile (prudence)",
    ],
    index=0,
)

capture_graph = st.sidebar.file_uploader(
    "Capture XTB / TradingView",
    type=["png", "jpg", "jpeg", "webp"],
    key="capture_graph_xtb",
)
info_capture = analyser_capture_locale(capture_graph)
if info_capture is not None:
  st.sidebar.caption(info_capture["resume"])

spread_points = st.sidebar.number_input(
    "Spread estimé",
    min_value=0.0,
    value=141.5 if categorie_actif(actif_cible) == "crypto" else 0.5,
    step=1.0 if categorie_actif(actif_cible) == "crypto" else 0.1,
    key=f"spread_{actif_cible}",
)
afficher_zones_smc = st.sidebar.checkbox("Afficher zones SMC", value=True)
afficher_essais_graph = st.sidebar.checkbox(
    "Afficher essais backtest", value=True
)
bloquer_si_ferme = st.sidebar.checkbox("Alerte marché fermé", value=True)
filtre_rsi_tendance = st.sidebar.checkbox(
    "Exiger RSI + Tendance alignés", value=False
)
verrou_3_bougies = st.sidebar.checkbox("Suivi réactif", value=True)
simuler_3_3 = st.sidebar.checkbox("Test 3/3 bougies", value=False)
reservoir = st.sidebar.number_input(
    "Fonds disponibles (€)", min_value=1.0, value=48.36, step=1.0
)
risque_pct = st.sidebar.slider(
    "Risque / trade (%)", min_value=0.5, max_value=10.0, value=1.5, step=0.5
)
vitesse_sec = st.sidebar.selectbox(
    "Vitesse chiffres",
    options=[2.0, 5.0, 10.0, 0.0],
    format_func=lambda x: "Pause" if x == 0.0 else f"{x:g}s",
    index=0,
)
if st.sidebar.button("Actualiser"):
  st.cache_data.clear()
  st.session_state.backtest_cache.clear()
  st.rerun()


def calculer_actif_auto(
    symbole: str, spread_val: float, contexte_txt: str, mode_journee: str
) -> dict | None:
  df_graph = charger_donnees(
      symbole, cfg["periode"], cfg["intervalle"], min_lignes=20
  )
  if df_graph is None or df_graph.empty:
    return None
  df_calc = charger_donnees(
      symbole, cfg_rapide["periode"], cfg_rapide["intervalle"], min_lignes=20
  )
  if df_calc is None or df_calc.empty:
    df_calc = df_graph

  offset_repere = float(st.session_state.ecarts_reperes.get(symbole, 0.0))
  df_g = df_graph.copy()
  df_c = df_calc.copy()
  if offset_repere != 0.0:
    for col in ("Open", "High", "Low", "Close"):
      df_g[col] = df_g[col] + offset_repere
      df_c[col] = df_c[col] + offset_repere

  df_g["EMA_21"] = EMAIndicator(
      close=df_g["Close"], window=min(21, len(df_g))
  ).ema_indicator()
  df_g["EMA_50"] = EMAIndicator(
      close=df_g["Close"], window=min(50, len(df_g))
  ).ema_indicator()
  df_g["RSI_14"] = RSIIndicator(
      close=df_g["Close"], window=min(14, len(df_g))
  ).rsi()
  df_g["VWAP"] = calculer_vwap_serie(df_g, fenetre=24)

  prix_v = float(df_c["Close"].iloc[-1])
  prix_g = float(df_g["Close"].iloc[-1])
  atr_s = AverageTrueRange(
      high=df_g["High"],
      low=df_g["Low"],
      close=df_g["Close"],
      window=min(14, len(df_g)),
  ).average_true_range()
  atr_g = (
      float(atr_s.iloc[-1])
      if pd.notna(atr_s.iloc[-1]) and atr_s.iloc[-1] > 0
      else prix_g * 0.012
  )

  hier = analyser_hierarchie_ut(symbole, offset_repere)
  liq = calculer_liquidite_et_structure(df_g, prix_g, atr_g)
  choch_info = detecter_choch_6_types(df_g, atr_g, prix_g)
  dist_cup = detecter_distribution_et_cup_handle(df_g, atr_g, prix_g)
  contre_info = detecter_faux_signal_et_contre_signal(
      df_g, atr_g, prix_g, choch_info, dist_cup
  )

  # Application des 4 règles validées
  if contre_info.get("faux_signal") and contre_info.get("contre_sens") is not None:
    est_hausse = bool(contre_info["contre_sens"])
    direction_txt = f"{contre_info['contre_label']} → {'ACHETER' if est_hausse else 'VENDRE'}"
  elif choch_info.get("majeur") and int(choch_info.get("biais", 0)) != 0:
    est_hausse = int(choch_info["biais"]) > 0
    direction_txt = f"RETOURNEMENT {'BUY' if est_hausse else 'SELL'} ({choch_info['type_choch']})"
  elif hier.get("aligne_1h_5m") and (hier.get("1h") or {}).get("biais") is not None:
    est_hausse = bool((hier["1h"] or {})["biais"])
    direction_txt = (
        "SCÉNARIO BUY (1h+5m alignés)"
        if est_hausse
        else "SCÉNARIO SELL (1h+5m alignés)"
    )
  elif (
      dist_cup.get("cup_handle_actif")
      and dist_cup.get("cup_handle_casse")
      and not dist_cup.get("distribution_active")
  ):
    est_hausse = True
    direction_txt = "CONTINUATION BUY (Cup & Handle validé)"
  else:
    est_hausse = liq["sens_brut"]
    direction_txt = (
        "SCÉNARIO BUY (HAUSSE) → ACHETER"
        if est_hausse
        else "SCÉNARIO SELL (BAISSE) → VENDRE"
    )

  aj_auto = obtenir_ajustement_auto(f"{symbole}|{cfg['intervalle']}")
  bt_info = executer_essais_historiques(
      f"{symbole}|{cfg['intervalle']}", df_g, cfg["mult_stop"]
  )
  dist_s = max(
      atr_g * (cfg["mult_stop"] + float(aj_auto["mult_stop_bonus"])),
      prix_v * 0.0025,
  )
  entree_v = (
      prix_v - spread_val * 0.2 if est_hausse else prix_v + spread_val * 0.2
  )
  stop_v = max(0.0001, entree_v - dist_s) if est_hausse else entree_v + dist_s
  tp1_v = (
      entree_v + atr_g * 0.9 if est_hausse else max(0.0001, entree_v - atr_g * 0.9)
  )
  tp2_v = (
      entree_v + atr_g * 1.6 if est_hausse else max(0.0001, entree_v - atr_g * 1.6)
  )
  tp3_v = (
      entree_v + atr_g * 2.4 if est_hausse else max(0.0001, entree_v - atr_g * 2.4)
  )

  risque_v = reservoir * (risque_pct / 100.0)
  qte_v = risque_v / max(abs(entree_v - stop_v), 1e-9)
  gain_v = risque_v * (
      max(0.0, abs(tp1_v - entree_v) - spread_val)
      / max(abs(entree_v - stop_v), 1e-9)
  )

  return {
      "df": df_g,
      "prix": prix_v,
      "offset_repere": offset_repere,
      "heure_bougie": pd.Timestamp(df_c.index[-1]).strftime("%d/%m %H:%M"),
      "source_chiffres_txt": cfg_rapide["intervalle"],
      "entree": entree_v,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "limite": tp1_v,
      "stop": stop_v,
      "qte": qte_v,
      "risque_eur": risque_v,
      "gain_eur": gain_v,
      "est_hausse": est_hausse,
      "direction": direction_txt,
      "liq": liq,
      "hier": hier,
      "choch": choch_info,
      "dist_cup": dist_cup,
      "contre": contre_info,
      "bt_info": bt_info,
      "aj_auto": aj_auto,
      "visuel_info": estimer_biais_visuel_graphique(df_g, atr_g),
  }


def afficher_chiffres_live() -> dict:
  calc = calculer_actif_auto(
      actif_cible,
      float(spread_points),
      contexte_catalyseur,
      mode_lecture_journee,
  )
  if calc is None:
    st.error(f"Données indisponibles pour {actif_cible}.")
    st.stop()
  st.session_state.dernier_calcul_actif[actif_cible] = calc

  marche = statut_marche_actif(actif_cible, maintenant_paris())
  hier = calc["hier"]
  choch = calc["choch"]
  dist_cup = calc["dist_cup"]
  contre = calc["contre"]

  def _ut(k):
    u = hier.get(k)
    if not u:
      return "—"
    return (
        "BUY"
        if u.get("biais") is True
        else ("SELL" if u.get("biais") is False else "RANGE")
    )

  st.markdown(
      f"### 📊 {profil_actif(actif_cible)['nom']} ({actif_cible}) —"
      f" {formater_prix(calc['prix'])} | 🕒 {heure_paris_maintenant()}"
  )
  st.markdown(
      f'<div class="{"box-open" if marche["ouvert"] else "box-closed"}">{marche["label"]}</div>',
      unsafe_allow_html=True,
  )

  if contre.get("faux_signal"):
    st.markdown(
        f'<div class="box-inv-warn">⚡ <b>{contre["contre_label"]}</b> —'
        f' {contre["type_piege"]} → Entrée'
        f' {formater_prix(contre["entree_contre"])} | Stop'
        f' {formater_prix(contre["stop_contre"])} | TP1'
        f' {formater_prix(contre["tp1_contre"])}</div>',
        unsafe_allow_html=True,
    )

  st.markdown(
      f"""
      <div class="box-dual">
        🧭 <b>UT :</b> 1d (contexte) <b>{_ut('1d')}</b> | 1h <b>{_ut('1h')}</b> + 5m <b>{_ut('5m')}</b> ({"ALIGNÉS ✓" if hier.get("aligne_1h_5m") else "MIXTE"}) | 1m (déclencheur) <b>{_ut('1m')}</b><br/>
        🔎 <b>CHoCH :</b> <b>{choch['type_choch']}</b> ({choch['detail']}) | <b>Distribution :</b> {"ACTIVE" if dist_cup["distribution_active"] else "non"} | <b>Cup & Handle :</b> {"ACTIF" if dist_cup["cup_handle_actif"] else "non"}
      </div>
      """,
      unsafe_allow_html=True,
  )

  tag = (
      f'<span class="tag-up">▲ {calc["direction"]}</span>'
      if calc["est_hausse"]
      else f'<span class="tag-down">▼ {calc["direction"]}</span>'
  )
  st.markdown(
      f"""
      <div class="box-signal">
        {tag} <b>{calc['liq']['structure_txt']}</b>
        <div class="chips">
          <div class="chip">🎯 Entrée : {formater_prix(calc['entree'])}</div>
          <div class="chip">🛑 Stop : {formater_prix(calc['stop'])}</div>
          <div class="chip">🎯 TP1 : {formater_prix(calc['tp1'])}</div>
          <div class="chip">🔁 TP2 : {formater_prix(calc['tp2'])}</div>
          <div class="chip">⚡ TP3 : {formater_prix(calc['tp3'])}</div>
          <div class="chip">📐 Taille : {calc['qte']:.4f}</div>
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )
  return calc


def afficher_graphique_seul(calc: dict) -> None:
  df_c = calc["df"]
  fig = make_subplots(
      rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25]
  )
  fig.add_trace(
      go.Candlestick(
          x=df_c.index,
          open=df_c["Open"],
          high=df_c["High"],
          low=df_c["Low"],
          close=df_c["Close"],
          name="Bougies",
      ),
      row=1,
      col=1,
  )
  fig.add_trace(
      go.Scatter(x=df_c.index, y=df_c["EMA_21"], name="EMA 9"), row=1, col=1
  )
  fig.add_trace(
      go.Scatter(x=df_c.index, y=df_c["VWAP"], name="VWAP"), row=1, col=1
  )
  fig.add_hline(y=calc["entree"], line_color="#60a5fa", row=1, col=1)
  fig.add_hline(
      y=calc["tp1"], line_dash="dash", line_color="#34d399", row=1, col=1
  )
  fig.add_hline(
      y=calc["stop"], line_dash="dash", line_color="#f87171", row=1, col=1
  )
  fig.add_trace(
      go.Scatter(x=df_c.index, y=df_c["RSI_14"], name="RSI 14"), row=2, col=1
  )
  fig.update_layout(
      template="plotly_dark",
      height=620,
      xaxis_rangeslider_visible=False,
      uirevision=f"lock_{actif_cible}",
  )
  st.plotly_chart(fig, use_container_width=True)


def afficher_journal_virtuel() -> None:
  with st.expander("🤖 Journal virtuel & mémoire disque", expanded=False):
    if st.session_state.journal_virtuel:
      st.dataframe(
          pd.DataFrame(st.session_state.journal_virtuel),
          use_container_width=True,
          hide_index=True,
      )
    else:
      st.caption(f"Mémoire locale : {FICHIER_MEMOIRE.name}")


def afficher_lexique_sigles() -> None:
  with st.expander("📖 Lexique SMC & Figures", expanded=False):
    st.markdown(
        """
        <table class="table-lexique">
          <thead><tr><th>Règle</th><th>Application</th></tr></thead>
          <tbody>
            <tr><td><b>1h + 5m / 1d / 1m</b></td><td>1h+5m = signal principal ; 1d = contexte ; 1m = déclencheur.</td></tr>
            <tr><td><b>CHoCH (Prop. 1)</b></td><td>Minor = alerte seule ; Major / Sweep + CHoCH / Flip = retournement.</td></tr>
            <tr><td><b>Faux signal (1-B)</b></td><td>Balayage/réintégration → contre-signal explicite.</td></tr>
            <tr><td><b>Cup & Handle (4)</b></td><td>Continuation BUY filtrée ; bloquée/inversée sous Distribution.</td></tr>
          </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )


if (
    hasattr(st, "fragment")
    and vitesse_sec > 0
    and not st.session_state.zoom_pause_active
):
  @st.fragment(run_every=float(vitesse_sec))
  def _fragment_chiffres() -> None:
    afficher_chiffres_live()

  _fragment_chiffres()
else:
  afficher_chiffres_live()

donnees_graph = st.session_state.dernier_calcul_actif.get(actif_cible)
if donnees_graph is not None:
  afficher_graphique_seul(donnees_graph)

afficher_journal_virtuel()
afficher_lexique_sigles()
