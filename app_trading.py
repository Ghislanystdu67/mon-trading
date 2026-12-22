import copy
from datetime import datetime, time
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf


# --- Indicateurs techniques intégrés (remplacent la bibliothèque externe `ta`) ---
class EMAIndicator:
  """Moyenne mobile exponentielle (span = window, comme `ta`)."""

  def __init__(self, close: pd.Series, window: int = 14):
    self._close = pd.to_numeric(close, errors="coerce")
    self._window = max(1, int(window))

  def ema_indicator(self) -> pd.Series:
    return self._close.ewm(
        span=self._window, min_periods=self._window, adjust=False
    ).mean()


class RSIIndicator:
  """RSI de Wilder (lissage alpha = 1/window)."""

  def __init__(self, close: pd.Series, window: int = 14):
    self._close = pd.to_numeric(close, errors="coerce")
    self._window = max(1, int(window))

  def rsi(self) -> pd.Series:
    diff = self._close.diff(1)
    haut = diff.where(diff > 0, 0.0)
    bas = (-diff).where(diff < 0, 0.0)
    alpha = 1.0 / self._window
    m_haut = haut.ewm(alpha=alpha, min_periods=self._window, adjust=False).mean()
    m_bas = bas.ewm(alpha=alpha, min_periods=self._window, adjust=False).mean()
    total = (m_haut + m_bas).replace(0, np.nan)
    rsi = 100.0 * m_haut / total
    return rsi.fillna(50.0).where(m_haut.notna(), np.nan)


class AverageTrueRange:
  """ATR de Wilder (amorcé par la moyenne simple des `window` premiers TR)."""

  def __init__(
      self,
      high: pd.Series,
      low: pd.Series,
      close: pd.Series,
      window: int = 14,
  ):
    self._high = pd.to_numeric(high, errors="coerce")
    self._low = pd.to_numeric(low, errors="coerce")
    self._close = pd.to_numeric(close, errors="coerce")
    self._window = max(1, int(window))

  def average_true_range(self) -> pd.Series:
    n = len(self._close)
    w = self._window
    out = np.full(n, np.nan, dtype=float)
    if n < w:
      return pd.Series(out, index=self._close.index)
    prev = self._close.shift(1).fillna(self._close.mean())
    tr = (
        pd.concat([self._high, prev], axis=1).max(axis=1)
        - pd.concat([self._low, prev], axis=1).min(axis=1)
    ).to_numpy(dtype=float)
    out[w - 1] = np.nanmean(tr[:w])
    for i in range(w, n):
      out[i] = (out[i - 1] * (w - 1) + tr[i]) / w
    return pd.Series(out, index=self._close.index)


PARIS_TZ = ZoneInfo("Europe/Paris")
FICHIER_MEMOIRE = Path(__file__).resolve().parent / "memoire_trading_auto.json"


def maintenant_paris() -> datetime:
  return datetime.now(PARIS_TZ)


def heure_paris_maintenant() -> str:
  return maintenant_paris().strftime("%H:%M:%S")


def est_weekend_paris(dt_paris: datetime | None = None) -> bool:
  dt_ref = dt_paris if dt_paris is not None else maintenant_paris()
  return dt_ref.weekday() in (5, 6)


def actif_par_defaut_selon_jour(dt_paris: datetime | None = None) -> str:
  return "BTC-USD" if est_weekend_paris(dt_paris) else "GC=F"


st.set_page_config(
    page_title="Trading Live H24 — BTC, Or & Pétrole",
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
      .box-favori { background: rgba(59, 130, 246, 0.14); border: 1px solid #3b82f6; border-radius: 12px; padding: 10px 14px; margin: 8px 0 12px 0; color: #dbeafe; font-size: 0.92rem; }
      .box-opp { background: #11192c; border: 1px solid #2b3b5a; border-radius: 12px; padding: 10px 14px; margin: 8px 0 12px 0; color: #e2e8f0; font-size: 0.9rem; }
      .box-dual { background: #10192b; border: 1px solid #2a3d5e; border-radius: 12px; padding: 10px 14px; margin: 8px 0 12px 0; font-size: 0.9rem; }
      .box-liq { background: #0f172a; border: 1px solid #1e293b; border-radius: 12px; padding: 10px 14px; margin: 8px 0 12px 0; font-size: 0.9rem; }
      .box-closed { background: rgba(239, 68, 68, 0.14); border: 1px solid #ef4444; border-radius: 12px; padding: 10px 14px; margin: 6px 0 10px 0; color: #fca5a5; font-weight: 600; }
      .box-open { background: rgba(16, 185, 129, 0.12); border: 1px solid #10b981; border-radius: 12px; padding: 8px 14px; margin: 6px 0 10px 0; color: #6ee7b7; font-size: 0.9rem; }
      .box-inv-ok { background: rgba(16, 185, 129, 0.14); border: 1px solid #10b981; border-radius: 12px; padding: 11px 15px; margin: 8px 0 12px 0; color: #a7f3d0; font-size: 0.94rem; }
      .box-inv-warn { background: rgba(245, 158, 11, 0.20); border: 2px solid #f59e0b; border-radius: 12px; padding: 12px 15px; margin: 8px 0 12px 0; color: #fef08a; font-weight: 800; font-size: 0.98rem; }
      .box-inv-hit { background: rgba(239, 68, 68, 0.25); border: 2px solid #ef4444; border-radius: 12px; padding: 12px 15px; margin: 8px 0 12px 0; color: #fecaca; font-weight: 800; font-size: 0.98rem; }
      .tag-up { display: inline-block; background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
      .tag-down { display: inline-block; background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
      .tag-wait { display: inline-block; background: rgba(245, 158, 11, 0.18); color: #fbbf24; border: 1px solid #f59e0b; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.82rem; margin-left: 6px; }
      .tag-ok { display: inline-block; background: rgba(16, 185, 129, 0.18); color: #34d399; border: 1px solid #10b981; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.82rem; margin-left: 6px; }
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
  return {"ajustements_auto": {}, "journal_virtuel": []}


def sauvegarder_memoire_disque() -> None:
  try:
    payload = {
        "ajustements_auto": st.session_state.get("ajustements_auto", {}),
        "journal_virtuel": st.session_state.get("journal_virtuel", [])[:60],
    }
    tmp = FICHIER_MEMOIRE.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tmp.replace(FICHIER_MEMOIRE)
  except Exception:
    pass


def ajouter_entree_journal(entree: dict) -> None:
  entree_norm = dict(entree)
  entree_norm.setdefault("Date", maintenant_paris().strftime("%d/%m/%Y"))
  st.session_state.journal_virtuel.insert(0, entree_norm)
  st.session_state.journal_virtuel = st.session_state.journal_virtuel[:60]
  sauvegarder_memoire_disque()


memoire_init = charger_memoire_disque()

for cle_etat, val_defaut in [
    ("plans_actifs", {}),
    ("dernier_df_valide", {}),
    ("zoom_pause_active", False),
    ("ecarts_reperes", {}),
    ("dernier_calcul_actif", {}),
    ("trades_virtuels", {}),
    ("journal_virtuel", memoire_init.get("journal_virtuel", [])),
    ("ajustements_auto", memoire_init.get("ajustements_auto", {})),
    ("backtest_cache", {}),
    ("cache_frequences_histo", {}),
    ("cache_tick_rapide", {}),
]:
  if cle_etat not in st.session_state:
    st.session_state[cle_etat] = copy.deepcopy(val_defaut)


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
        "focus": "1h+5m sens, 1d contexte, 1m déclencheur & contre-signal SMC.",
    }
  if cat == "or":
    return {
        "nom": "Or (GC=F)",
        "focus": "1h+5m sens, CHoCH/Sweep/Flip, Distribution & Cup & Handle.",
    }
  return {
      "nom": "Pétrole Brent (BZ=F)",
      "focus": "1h+5m sens, 1d contexte, 1m déclencheur & paliers TP1→TP3.",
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
          "detail": "Pré-ouverture puis négociation standard.",
      }
    return {
        "ouvert": True,
        "label": "NÉGOCIATION STANDARD BTC / CRYPTO (04:00 - 00:00)",
        "detail": "Séance active H24.",
    }
  if jour in (5, 6):
    return {
        "ouvert": False,
        "label": f"FERMÉ (Week-end — {profil_actif(symbole)['nom']})",
        "detail": "Fermé le week-end (Europe/Paris).",
    }
  if heure_t >= time(23, 0):
    return {
        "ouvert": False,
        "label": "FERMÉ / PAUSE QUOTIDIENNE (23:00 - 00:00)",
        "detail": "Coupure journalière.",
    }
  return {
      "ouvert": True,
      "label": "OUVERT (Flux actif)",
      "detail": "Séance ouverte.",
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
  if not {"Open", "High", "Low", "Close"}.issubset(set(df.columns)):
    return False
  closes = pd.to_numeric(df["Close"], errors="coerce")
  return not closes.isna().all() and float(closes.iloc[-1]) > 0


@st.cache_data(ttl=15, show_spinner=False)
def _recuperer_tick_rapide_yahoo(symbole: str) -> float | None:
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


def recuperer_dernier_tick_rapide(symbole: str) -> float | None:
  cache = st.session_state.setdefault("cache_tick_rapide", {})
  maintenant = datetime.now().timestamp()
  entree = cache.get(symbole)
  if entree is not None and (maintenant - float(entree["t"])) < 10.0:
    return entree["v"]
  valeur = _recuperer_tick_rapide_yahoo(symbole)
  cache[symbole] = {"t": maintenant, "v": valeur}
  return valeur


def _telecharger_brut(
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
  if intervalle in ("1d", "5d", "1wk", "1mo", "3mo"):
    df_tmp.index = idx.tz_localize(None) if idx.tz is not None else idx
    return df_tmp
  idx = (
      idx.tz_localize("UTC").tz_convert("Europe/Paris")
      if idx.tz is None
      else idx.tz_convert("Europe/Paris")
  )
  df_tmp.index = idx.tz_localize(None)
  return df_tmp


def _fabriquer_chargeur(ttl_sec: float):
  @st.cache_data(ttl=ttl_sec, show_spinner=False)
  def _charger(symbole: str, periode: str, intervalle: str) -> pd.DataFrame:
    return _telecharger_brut(symbole, periode, intervalle)

  return _charger


_CHARGEURS = {
    "1m": _fabriquer_chargeur(5),
    "2m": _fabriquer_chargeur(5),
    "5m": _fabriquer_chargeur(15),
    "15m": _fabriquer_chargeur(30),
    "30m": _fabriquer_chargeur(30),
    "1h": _fabriquer_chargeur(60),
    "1d": _fabriquer_chargeur(600),
}
_CHARGEUR_DEFAUT = _fabriquer_chargeur(30)


def charger_donnees(
    symbole: str, periode: str, intervalle: str, min_lignes: int = 20
) -> pd.DataFrame:
  cle_cache = f"{symbole}|{periode}|{intervalle}"
  df_fresh = _CHARGEURS.get(intervalle, _CHARGEUR_DEFAUT)(
      symbole, periode, intervalle
  )
  if verifier_df_valide(df_fresh, min_lignes=min_lignes):
    tick = recuperer_dernier_tick_rapide(symbole)
    if tick is not None and tick > 0:
      dernier_close = float(df_fresh["Close"].iloc[-1])
      if abs(tick - dernier_close) / max(dernier_close, 1e-9) < 0.05:
        df_fresh = df_fresh.copy()
        idx_last = df_fresh.index[-1]
        df_fresh.loc[idx_last, "Close"] = tick
        df_fresh.loc[idx_last, "High"] = max(
            float(df_fresh.loc[idx_last, "High"]), tick
        )
        df_fresh.loc[idx_last, "Low"] = min(
            float(df_fresh.loc[idx_last, "Low"]), tick
        )
    st.session_state.dernier_df_valide[cle_cache] = df_fresh
    return df_fresh
  return st.session_state.dernier_df_valide.get(cle_cache, pd.DataFrame())


AJUSTEMENTS_DEFAUTS = {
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
    "bt_derniere_bougie": "",
    "figures_stats": {},
    "dernier_ajustement": "Apprentissage continu actif",
}


def obtenir_ajustement_auto(cle_mem: str) -> dict:
  aj = st.session_state.ajustements_auto.get(cle_mem)
  if not isinstance(aj, dict):
    aj = {}
    st.session_state.ajustements_auto[cle_mem] = aj
  for k, v in AJUSTEMENTS_DEFAUTS.items():
    if k not in aj:
      aj[k] = copy.deepcopy(v)
  return aj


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
  highs, lows, closes = (
      fen["High"].to_numpy(dtype=float),
      fen["Low"].to_numpy(dtype=float),
      fen["Close"].to_numpy(dtype=float),
  )
  n = len(closes)
  atr = max(float(atr_v), prix_act * 0.0015, 1e-9)
  if n >= 30:
    montee = float(highs[n // 2] - lows[0]) > atr * 2.5
    box_h, box_l = float(np.max(highs[-22:-4])), float(np.min(lows[-22:-4]))
    if montee and 0 < (box_h - box_l) <= atr * 3.2 and prix_act >= box_l - atr * 0.4:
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
  highs, lows, closes = (
      df["High"].to_numpy(dtype=float),
      df["Low"].to_numpy(dtype=float),
      df["Close"].to_numpy(dtype=float),
  )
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
  if choch_info.get("majeur") and int(choch_info.get("biais", 0)) != 0:
    b_c = int(choch_info["biais"]) > 0
    return {
        "faux_signal": False,
        "type_piege": choch_info["type_choch"],
        "contre_sens": b_c,
        "contre_label": (
            f"RETOURNEMENT {'BUY' if b_c else 'SELL'}"
            f" ({choch_info['type_choch']})"
        ),
        "entree_contre": prix_act,
        "stop_contre": prix_act - atr * 0.9 if b_c else prix_act + atr * 0.9,
        "tp1_contre": (
            prix_act + atr * 1.2 if b_c else max(0.0001, prix_act - atr * 1.2)
        ),
    }
  return vide


def analyser_structure_smc(
    df: pd.DataFrame, atr_v: float, prix_act: float
) -> dict:
  highs, lows, closes = (
      df["High"].to_numpy(dtype=float),
      df["Low"].to_numpy(dtype=float),
      df["Close"].to_numpy(dtype=float),
  )
  n = len(df)
  pics_idx, creux_idx = _pivots_swing(highs, lows, ordre=1)
  structure_label = "Range (EQH / EQL)"
  biais_structure: bool | None = None
  evenement_smc = "Surveillance BOS / CHoCH"
  cassure_validee = False
  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    h_prev, h_last = float(highs[pics_idx[-2]]), float(highs[pics_idx[-1]])
    l_prev, l_last = float(lows[creux_idx[-2]]), float(lows[creux_idx[-1]])
    if h_last > h_prev and l_last > l_prev:
      structure_label = "Haussière (HH / HL)"
      if prix_act < l_last - atr_v * 0.05:
        biais_structure, cassure_validee = False, True
        evenement_smc = f"CHoCH baissier ({formater_prix(l_last)})"
      elif prix_act > h_last + atr_v * 0.05:
        biais_structure, cassure_validee = True, True
        evenement_smc = f"BOS haussier ({formater_prix(h_last)})"
      else:
        biais_structure = True
        evenement_smc = "Continuation HH/HL"
    elif h_last < h_prev and l_last < l_prev:
      structure_label = "Baissière (LH / LL)"
      if prix_act > h_last + atr_v * 0.05:
        biais_structure, cassure_validee = True, True
        evenement_smc = f"CHoCH haussier ({formater_prix(h_last)})"
      elif prix_act < l_last - atr_v * 0.05:
        biais_structure, cassure_validee = False, True
        evenement_smc = f"BOS baissier ({formater_prix(l_last)})"
      else:
        biais_structure = False
        evenement_smc = "Continuation LH/LL"
  ema_ref = float(
      EMAIndicator(close=df["Close"], window=min(21, n)).ema_indicator().iloc[-1]
  )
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
      "cassure_structure_validee": cassure_validee,
      "phase_cycle": phase_cycle,
      "ema_ref": ema_ref,
  }


def calculer_vwap_serie(df: pd.DataFrame, fenetre: int = 24) -> pd.Series:
  tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
  return tp.rolling(window=min(fenetre, len(df)), min_periods=1).mean()


def analyser_hierarchie_ut(symbole: str, offset_repere: float) -> dict:
  res = {"1d": None, "1h": None, "5m": None, "1m": None, "aligne_1h_5m": False}
  for ut, per in [("1d", "1y"), ("1h", "1mo"), ("5m", "5d"), ("1m", "1d")]:
    df_u = charger_donnees(symbole, per, ut, min_lignes=20)
    if df_u is None or df_u.empty:
      continue
    df_c = df_u.copy()
    if offset_repere != 0.0:
      for col in ("Open", "High", "Low", "Close"):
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


# --- Sidebar ---
dt_paris_init = maintenant_paris()
est_we_init = est_weekend_paris(dt_paris_init)
actif_defaut_init = actif_par_defaut_selon_jour(dt_paris_init)

st.sidebar.header("1. BTC, Or & Pétrole")
liste_brute = st.sidebar.text_area(
    "Actifs suivis", value="BTC-USD, GC=F, BZ=F", height=68
)
tickers_saisis = [t.strip().upper() for t in liste_brute.split(",") if t.strip()]
if not tickers_saisis:
  tickers_saisis = ["BTC-USD", "GC=F", "BZ=F"]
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
horizon_choix = st.sidebar.selectbox(
    "Bougies graphique",
    options=["1h (moyen)", "5m (scalp XTB)", "15m (rapide)", "1d (journalier)"],
    index=0,
)
cfg_map = {
    "1h (moyen)": ("2mo", "1h", 1.15),
    "5m (scalp XTB)": ("5d", "5m", 1.00),
    "15m (rapide)": ("10d", "15m", 1.05),
    "1d (journalier)": ("1y", "1d", 1.25),
}
periode_g, intervalle_g, mult_stop = cfg_map[horizon_choix]

spread_points = st.sidebar.number_input(
    "Spread estimé",
    min_value=0.0,
    value=141.5 if categorie_actif(actif_cible) == "crypto" else 0.5,
    step=1.0 if categorie_actif(actif_cible) == "crypto" else 0.1,
    key=f"spread_{actif_cible}",
)
reservoir = st.sidebar.number_input(
    "Fonds disponibles (€)", min_value=1.0, value=48.36, step=1.0
)
risque_pct = st.sidebar.slider(
    "Risque / trade (%)", min_value=0.5, max_value=10.0, value=1.0, step=0.5
)
vitesse_sec = st.sidebar.selectbox(
    "Vitesse chiffres",
    options=[2.0, 5.0, 10.0, 0.0],
    format_func=lambda x: "Pause" if x == 0.0 else f"{x:g}s",
    index=0,
)
if st.sidebar.button("Actualiser"):
  st.cache_data.clear()
  st.rerun()


def calculer_et_afficher() -> None:
  df_g = charger_donnees(actif_cible, periode_g, intervalle_g, min_lignes=20)
  if df_g is None or df_g.empty:
    st.error(f"Données indisponibles pour {actif_cible}.")
    return

  offset = float(st.session_state.ecarts_reperes.get(actif_cible, 0.0))
  df_c = df_g.copy()
  if offset != 0.0:
    for col in ("Open", "High", "Low", "Close"):
      df_c[col] = df_c[col] + offset

  df_c["EMA_21"] = EMAIndicator(
      df_c["Close"], min(21, len(df_c))
  ).ema_indicator()
  df_c["EMA_50"] = EMAIndicator(
      df_c["Close"], min(50, len(df_c))
  ).ema_indicator()
  df_c["RSI_14"] = RSIIndicator(df_c["Close"], min(14, len(df_c))).rsi()
  df_c["VWAP"] = calculer_vwap_serie(df_c, 24)

  prix_act = float(df_c["Close"].iloc[-1])
  atr_s = AverageTrueRange(
      df_c["High"], df_c["Low"], df_c["Close"], min(14, len(df_c))
  ).average_true_range()
  atr_v = (
      float(atr_s.iloc[-1])
      if pd.notna(atr_s.iloc[-1]) and atr_s.iloc[-1] > 0
      else prix_act * 0.01
  )

  hier = analyser_hierarchie_ut(actif_cible, offset)
  smc = analyser_structure_smc(df_c, atr_v, prix_act)
  choch = detecter_choch_6_types(df_c, atr_v, prix_act)
  dist_cup = detecter_distribution_et_cup_handle(df_c, atr_v, prix_act)
  contre = detecter_faux_signal_et_contre_signal(
      df_c, atr_v, prix_act, choch, dist_cup
  )

  # Règles validées : 1-B contre-signal, 2-Option 1 (1h+5m), 3-CHoCH majeur/sweep/flip, 4-Cup & Handle filtré
  if contre.get("faux_signal") and contre.get("contre_sens") is not None:
    est_hausse = bool(contre["contre_sens"])
  elif choch.get("majeur") and int(choch.get("biais", 0)) != 0:
    est_hausse = int(choch["biais"]) > 0
  elif hier.get("aligne_1h_5m") and (hier.get("1h") or {}).get("biais") is not None:
    est_hausse = bool((hier["1h"] or {})["biais"])
  elif (
      dist_cup.get("cup_handle_actif")
      and dist_cup.get("cup_handle_casse")
      and not dist_cup.get("distribution_active")
  ):
    est_hausse = True
  else:
    est_hausse = (
        bool(smc["biais_structure"])
        if smc["biais_structure"] is not None
        else True
    )

  dist_s = max(atr_v * mult_stop, prix_act * 0.0025)
  entree = (
      prix_act - spread_points * 0.2
      if est_hausse
      else prix_act + spread_points * 0.2
  )
  stop = max(0.0001, entree - dist_s) if est_hausse else entree + dist_s
  tp1 = (
      entree + atr_v * 0.9
      if est_hausse
      else max(0.0001, entree - atr_v * 0.9)
  )
  tp2 = (
      entree + atr_v * 1.6
      if est_hausse
      else max(0.0001, entree - atr_v * 1.6)
  )
  tp3 = (
      entree + atr_v * 2.4
      if est_hausse
      else max(0.0001, entree - atr_v * 2.4)
  )

  risque_eur = reservoir * (min(risque_pct, 1.0) / 100.0)
  qte = risque_eur / max(abs(entree - stop), 1e-9)

  marche = statut_marche_actif(actif_cible, maintenant_paris())
  st.markdown(
      f"### 📊 {profil_actif(actif_cible)['nom']} ({actif_cible}) —"
      f" {formater_prix(prix_act)} | 🕒 {heure_paris_maintenant()}"
  )
  st.markdown(
      f'<div class="{"box-open" if marche["ouvert"] else "box-closed"}">{marche["label"]}</div>',
      unsafe_allow_html=True,
  )

  if contre.get("faux_signal"):
    st.markdown(
        f'<div class="box-inv-warn">⚡ <b>{contre["contre_label"]}</b> —'
        f' {contre["type_piege"]}</div>',
        unsafe_allow_html=True,
    )

  tag = (
      '<span class="tag-up">▲ BUY</span>'
      if est_hausse
      else '<span class="tag-down">▼ SELL</span>'
  )
  st.markdown(
      f"""
      <div class="box-signal">
        {tag} <b>{smc['structure_label']}</b> | CHoCH : <b>{choch['type_choch']}</b>
        <div class="chips">
          <div class="chip">🎯 Entrée : {formater_prix(entree)}</div>
          <div class="chip">🛑 Stop : {formater_prix(stop)}</div>
          <div class="chip">🎯 TP1 : {formater_prix(tp1)}</div>
          <div class="chip">🔁 TP2 : {formater_prix(tp2)}</div>
          <div class="chip">⚡ TP3 : {formater_prix(tp3)}</div>
          <div class="chip">📐 Taille : {qte:.4f}</div>
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )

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
      go.Scatter(x=df_c.index, y=df_c["EMA_21"], name="EMA 21"), row=1, col=1
  )
  fig.add_trace(
      go.Scatter(x=df_c.index, y=df_c["VWAP"], name="VWAP"), row=1, col=1
  )
  fig.add_hline(y=entree, line_color="#60a5fa", row=1, col=1)
  fig.add_hline(y=tp1, line_dash="dash", line_color="#34d399", row=1, col=1)
  fig.add_hline(y=stop, line_dash="dash", line_color="#f87171", row=1, col=1)
  fig.add_trace(
      go.Scatter(x=df_c.index, y=df_c["RSI_14"], name="RSI 14"), row=2, col=1
  )
  fig.update_layout(
      template="plotly_dark",
      height=600,
      xaxis_rangeslider_visible=False,
      uirevision=actif_cible,
  )
  st.plotly_chart(fig, use_container_width=True)


if (
    hasattr(st, "fragment")
    and vitesse_sec > 0
    and not st.session_state.zoom_pause_active
):
  @st.fragment(run_every=float(vitesse_sec))
  def _frag():
    calculer_et_afficher()

  _frag()
else:
  calculer_et_afficher()
