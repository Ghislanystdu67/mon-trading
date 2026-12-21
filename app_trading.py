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
    st.session_state.pop("_alerte_sauvegarde_affichee", None)
  except Exception as exc:
    if not st.session_state.get("_alerte_sauvegarde_affichee"):
      st.session_state["_alerte_sauvegarde_affichee"] = True
      try:
        st.warning(
            "⚠️ Impossible d'enregistrer la mémoire locale"
            f" ({FICHIER_MEMOIRE.name}) : {exc}. L'application continue,"
            " mais les apprentissages ne seront pas conservés après"
            " fermeture."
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
if "cache_frequences_histo" not in st.session_state:
  st.session_state.cache_frequences_histo = {}
if "cache_tick_rapide" not in st.session_state:
  st.session_state.cache_tick_rapide = {}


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
    return {
        "nom": "Bitcoin (BTC)",
        "focus": (
            "BTC : sens aligné sur la structure, l'ancrage 1h et le mouvement"
            " récent."
        ),
    }
  if cat == "or":
    return {
        "nom": "Or (GC=F)",
        "focus": (
            "Or : sens aligné sur le graphique + ancrage 1h, CRT-D-H/L, OB"
            " H1/H4, $$$ et Fib 0.5–0.786."
        ),
    }
  return {
      "nom": "Pétrole Brent (BZ=F)",
      "focus": (
          "Pétrole : sens aligné sur le graphique + ancrage 1h, avec suivi des"
          " paliers TP1→TP3."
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
  if heure_t >= time(23, 0):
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
  if closes.isna().all() or not (float(closes.iloc[-1]) > 0):
    return False
  return True


TICK_RAPIDE_TTL_SEC = 10.0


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
  """Tick rapide Yahoo, mis en cache 10 s par symbole (toutes unités de temps)."""
  cache = st.session_state.setdefault("cache_tick_rapide", {})
  maintenant = datetime.now().timestamp()
  entree = cache.get(symbole)
  if entree is not None and (maintenant - float(entree["t"])) < TICK_RAPIDE_TTL_SEC:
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
    # Bougies journalières : dates sans heure, pas de conversion de fuseau.
    df_tmp.index = idx.tz_localize(None) if idx.tz is not None else idx
    return df_tmp
  if idx.tz is None:
    idx = idx.tz_localize("UTC").tz_convert("Europe/Paris")
  else:
    idx = idx.tz_convert("Europe/Paris")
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


def charger_donnees_brutes(
    symbole: str, periode: str, intervalle: str
) -> pd.DataFrame:
  chargeur = _CHARGEURS.get(intervalle, _CHARGEUR_DEFAUT)
  return chargeur(symbole, periode, intervalle)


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
    "dernier_ajustement": "Apprentissage continu actif (Yahoo + repère XTB)",
}


def obtenir_ajustement_auto(cle_mem: str) -> dict:
  """Retourne l'état d'ajustement en complétant les clés manquantes.

  Une mémoire écrite par une ancienne version peut ne pas avoir les
  compteurs récents : on ajoute chaque défaut sans écraser l'existant.
  """
  ajustements = st.session_state.ajustements_auto
  aj = ajustements.get(cle_mem)
  if not isinstance(aj, dict):
    aj = {}
    ajustements[cle_mem] = aj
  for cle, defaut in AJUSTEMENTS_DEFAUTS.items():
    if cle not in aj:
      aj[cle] = copy.deepcopy(defaut)
  return aj

def executer_essais_historiques(
    cle_mem: str, df_graph: pd.DataFrame, mult_stop_base: float
) -> dict:
  if df_graph is None or len(df_graph) < 25:
    return {
        "essais": 0,
        "tp1_pct": 0.0,
        "stop_pct": 0.0,
        "marqueurs": [],
    }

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
          float(np.max(highs[max(0, i - 2) : i + 1])),
          entree_i + max(atr_i * 0.65, entree_i * 0.0025),
      )
      tp1_i = entree_i + (haut_bougie_cible - entree_i) * mult_tp1_courant
      stop_i = max(0.0001, entree_i - stop_dist)
    else:
      bas_bougie_cible = min(
          float(np.min(lows[max(0, i - 2) : i + 1])),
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
        if lows[j] <= stop_i:
          stop_ok_cnt += 1
          issue = "STOP 🛑"
          break
        if highs[j] >= tp1_i:
          tp1_ok_cnt += 1
          issue = "TP1 ✓"
          break
      else:
        if highs[j] >= stop_i:
          stop_ok_cnt += 1
          issue = "STOP 🛑"
          break
        if lows[j] <= tp1_i:
          tp1_ok_cnt += 1
          issue = "TP1 ✓"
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

  avant_stats = (aj.get("bt_essais"), aj.get("bt_tp1_pct"), aj.get("bt_stop_pct"))
  aj["bt_essais"] = essais
  aj["bt_tp1_pct"] = tp1_pct
  aj["bt_stop_pct"] = stop_pct
  bougie_ref = str(idx_arr[-1])
  ajustement_applique = False
  # Un seul ajustement par nouvelle bougie : on mémorise l'horodatage de la
  # dernière bougie qui a servi à régler les paramètres. Si rien n'a changé
  # (même historique), on ne réajuste plus.
  if essais > 0 and str(aj.get("bt_derniere_bougie", "")) != bougie_ref:
    if tp1_pct < 48.0:
      aj["mult_stop_bonus"] = round(
          min(0.45, float(aj.get("mult_stop_bonus", 0.0)) + 0.03), 3
      )
      aj["mult_tp1_bonus"] = round(
          max(-0.35, float(aj.get("mult_tp1_bonus", 0.0)) - 0.04), 3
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
          max(-0.15, float(aj.get("mult_stop_bonus", 0.0)) - 0.01), 3
      )
      aj["mult_tp1_bonus"] = round(
          min(0.20, float(aj.get("mult_tp1_bonus", 0.0)) + 0.02), 3
      )
      aj["marge_entree_bonus"] = round(
          max(0.0, float(aj.get("marge_entree_bonus", 0.0)) - 0.02), 3
      )
      aj["seuil_confirmation_bonus"] = int(
          max(0, int(aj.get("seuil_confirmation_bonus", 0)) - 1)
      )
    aj["bt_derniere_bougie"] = bougie_ref
    ajustement_applique = True
  if ajustement_applique or avant_stats != (essais, tp1_pct, stop_pct):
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
              f"Rejet bas / indécision ({ratio_corps_pct:.0f}% corps, mèche"
              " basse marquée → acheteurs réagissent)"
          ),
          "biais_bougie": 1,
          "ratio_corps_pct": ratio_corps_pct,
      }
    return {
        "lecture_bougie": (
            f"Rejet haut / indécision ({ratio_corps_pct:.0f}% corps, mèche"
            " haute marquée → vendeurs réagissent)"
        ),
        "biais_bougie": -1,
        "ratio_corps_pct": ratio_corps_pct,
    }

  if c_v >= o_v and ratio_corps_pct >= 60.0:
    return {
        "lecture_bougie": (
            f"Bougie haussière franche ({ratio_corps_pct:.0f}% corps →"
            " poussée acheteurs)"
        ),
        "biais_bougie": 2,
        "ratio_corps_pct": ratio_corps_pct,
    }
  if c_v < o_v and ratio_corps_pct >= 60.0:
    return {
        "lecture_bougie": (
            f"Bougie baissière franche ({ratio_corps_pct:.0f}% corps →"
            " poussée vendeurs)"
        ),
        "biais_bougie": -2,
        "ratio_corps_pct": ratio_corps_pct,
    }

  return {
      "lecture_bougie": (
          f"Bougie mixte / indécision IC ({ratio_corps_pct:.0f}% corps)"
      ),
      "biais_bougie": 0,
      "ratio_corps_pct": ratio_corps_pct,
  }


PERTE_PREVUE_PCT_MAX = 1.0
STOPS_JOUR_REDUCTION = 1
STOPS_JOUR_ARRET = 2


def _pivots_swing(
    highs: np.ndarray, lows: np.ndarray, ordre: int = 2
) -> tuple[list[int], list[int]]:
  """Indices des sommets et creux locaux (sur bougies fermées)."""
  n = len(highs)
  pics: list[int] = []
  creux: list[int] = []
  for i in range(ordre, n - ordre):
    # Strict à gauche, tolérant à droite : un plateau ne donne qu'un pivot.
    gauche_h = highs[i - ordre : i]
    droite_h = highs[i + 1 : i + ordre + 1]
    if highs[i] > float(np.max(gauche_h)) and highs[i] >= float(np.max(droite_h)):
      pics.append(i)
    gauche_l = lows[i - ordre : i]
    droite_l = lows[i + 1 : i + ordre + 1]
    if lows[i] < float(np.min(gauche_l)) and lows[i] <= float(np.min(droite_l)):
      creux.append(i)
  return pics, creux


def detecter_figures_reversement(
    df: pd.DataFrame,
    atr_v: float,
    prix_act: float,
    stats_figures: dict | None = None,
) -> dict:
  """Détecte les figures de retournement (Top 10) sur les dernières bougies.

  Chaque figure rend un biais (+1 haussier / -1 baissier), un neckline et un
  extremum. Le neckline sert de niveau d'invalidation (Stop). L'historique
  mémorisé par figure (`stats_figures`) réduit son poids si elle échoue
  souvent : l'application « apprend » des résultats passés.
  """
  vide = {
      "figures": [],
      "biais": 0.0,
      "resume": "Aucune figure de retournement nette",
      "noms_haussiers": [],
      "noms_baissiers": [],
      "plus_bas_haussier": None,
      "plus_haut_baissier": None,
  }
  if df is None or len(df) < 20:
    return vide

  fen = df.tail(min(len(df), 90))
  highs = fen["High"].to_numpy(dtype=float)
  lows = fen["Low"].to_numpy(dtype=float)
  closes = fen["Close"].to_numpy(dtype=float)
  n = len(closes)
  atr = max(float(atr_v), prix_act * 0.0015, 1e-9)
  tol = max(atr * 0.55, prix_act * 0.0025)

  # Pivots sur les bougies fermées (la dernière bougie peut encore bouger).
  pics, creux = _pivots_swing(highs[:-1], lows[:-1], ordre=2)
  figures: list[dict] = []

  def ajouter(
      nom: str,
      biais: int,
      statut: str,
      niveau: float,
      extremum: float,
      phrase: str,
  ) -> None:
    if any(f["nom"] == nom for f in figures):
      return
    poids = 1.0
    fiab_txt = "pas encore d'historique"
    s = (stats_figures or {}).get(nom)
    if isinstance(s, dict):
      ok = int(s.get("ok", 0))
      ko = int(s.get("ko", 0))
      if ok + ko >= 3:
        fiab = ok / float(ok + ko)
        poids = float(np.clip((fiab - 0.35) / 0.30, 0.0, 1.0))
        fiab_txt = f"historique {ok}✓/{ko}✕"
    figures.append({
        "nom": nom,
        "biais": biais,
        "statut": statut,
        "niveau": float(niveau),
        "extremum": float(extremum),
        "phrase": phrase,
        "poids": poids,
        "fiabilite_txt": fiab_txt,
    })

  # --- Sommets : triple sommet, épaule-tête-épaule, double sommet ---
  if len(pics) >= 2:
    i2, i3 = pics[-2], pics[-1]
    h2, h3 = float(highs[i2]), float(highs[i3])
    creux_23 = float(np.min(lows[i2 : i3 + 1]))
    if len(pics) >= 3:
      i1 = pics[-3]
      h1 = float(highs[i1])
      creux_12 = float(np.min(lows[i1 : i2 + 1]))
      if (
          abs(h3 - h1) <= tol
          and abs(h2 - h1) <= tol
          and creux_12 <= min(h1, h2) - atr * 0.6
          and creux_23 <= min(h2, h3) - atr * 0.6
      ):
        neck = min(creux_12, creux_23)
        ajouter(
            "Triple sommet",
            -1,
            "validée" if prix_act < neck else "en formation",
            neck,
            max(h1, h2, h3),
            "Triple sommet : trois échecs au même niveau → baisse probable.",
        )
      elif (
          h2 >= max(h1, h3) + tol * 0.8
          and abs(h1 - h3) <= tol * 1.3
          and creux_12 <= min(h1, h2) - atr * 0.6
          and creux_23 <= min(h2, h3) - atr * 0.6
      ):
        neck = min(creux_12, creux_23)
        ajouter(
            "Épaule-tête-épaule",
            -1,
            "validée" if prix_act < neck else "en formation",
            neck,
            h2,
            "Épaule-tête-épaule : la tête domine, le neckline cède → baisse.",
        )
    if not any(f["biais"] == -1 for f in figures):
      if abs(h3 - h2) <= tol and creux_23 <= min(h2, h3) - atr * 0.6:
        ajouter(
            "Double sommet",
            -1,
            "validée" if prix_act < creux_23 else "en formation",
            creux_23,
            max(h2, h3),
            "Double sommet : deux échecs au même sommet → baisse si le creux cède.",
        )

  # --- Creux : triple creux, épaule-tête-épaule inversée, double creux ---
  if len(creux) >= 2:
    j2, j3 = creux[-2], creux[-1]
    b2, b3 = float(lows[j2]), float(lows[j3])
    sommet_23 = float(np.max(highs[j2 : j3 + 1]))
    if len(creux) >= 3:
      j1 = creux[-3]
      b1 = float(lows[j1])
      sommet_12 = float(np.max(highs[j1 : j2 + 1]))
      if (
          abs(b3 - b1) <= tol
          and abs(b2 - b1) <= tol
          and sommet_12 >= max(b1, b2) + atr * 0.6
          and sommet_23 >= max(b2, b3) + atr * 0.6
      ):
        neck = max(sommet_12, sommet_23)
        ajouter(
            "Triple creux",
            1,
            "validée" if prix_act > neck else "en formation",
            neck,
            min(b1, b2, b3),
            "Triple creux : trois appuis au même niveau → hausse probable.",
        )
      elif (
          b2 <= min(b1, b3) - tol * 0.8
          and abs(b1 - b3) <= tol * 1.3
          and sommet_12 >= max(b1, b2) + atr * 0.6
          and sommet_23 >= max(b2, b3) + atr * 0.6
      ):
        neck = max(sommet_12, sommet_23)
        ajouter(
            "Épaule-tête-épaule inversée",
            1,
            "validée" if prix_act > neck else "en formation",
            neck,
            b2,
            "Épaule-tête-épaule inversée : la tête plonge, le neckline cède → hausse.",
        )
    if not any(f["biais"] == 1 for f in figures):
      if abs(b3 - b2) <= tol and sommet_23 >= max(b2, b3) + atr * 0.6:
        ajouter(
            "Double creux",
            1,
            "validée" if prix_act > sommet_23 else "en formation",
            sommet_23,
            min(b2, b3),
            "Double creux : deux appuis au même niveau → hausse si le sommet cède.",
        )

  # --- Coins (wedges) : bornes qui se resserrent ---
  if len(pics) >= 2 and len(creux) >= 2:
    jp1, jp2 = pics[-2], pics[-1]
    jc1, jc2 = creux[-2], creux[-1]
    if jp2 >= n - 18 and jc2 >= n - 18 and jp2 > jp1 and jc2 > jc1:
      pente_h = (highs[jp2] - highs[jp1]) / float(jp2 - jp1)
      pente_l = (lows[jc2] - lows[jc1]) / float(jc2 - jc1)
      if (
          abs(highs[jp2] - highs[jp1]) > atr * 0.4
          and abs(lows[jc2] - lows[jc1]) > atr * 0.4
      ):
        ref = min(jp1, jc1)
        res_ref = float(highs[jp1]) + pente_h * (ref - jp1)
        sup_ref = float(lows[jc1]) + pente_l * (ref - jc1)
        res_last = float(highs[jp1]) + pente_h * (n - 1 - jp1)
        sup_last = float(lows[jc1]) + pente_l * (n - 1 - jc1)
        ecart_ref = res_ref - sup_ref
        ecart_last = res_last - sup_last
        if pente_h > 0 and pente_l > 0 and ecart_ref > 0 and 0 < ecart_last < ecart_ref * 0.85:
          ajouter(
              "Coin ascendant (rising wedge)",
              -1,
              "validée" if prix_act < sup_last else "en formation",
              sup_last,
              float(max(highs[jp1], highs[jp2])),
              "Coin ascendant : hausse qui s'essouffle → cassure du support = baisse.",
          )
        if pente_h < 0 and pente_l < 0 and ecart_ref > 0 and 0 < ecart_last < ecart_ref * 0.85:
          ajouter(
              "Coin descendant (falling wedge)",
              1,
              "validée" if prix_act > res_last else "en formation",
              res_last,
              float(min(lows[jc1], lows[jc2])),
              "Coin descendant : baisse qui s'essouffle → cassure de la résistance = hausse.",
          )

  # --- Arrondi par le bas (rounding bottom) ---
  if n >= 30:
    fen_r = closes[-36:] if n >= 36 else closes
    m = len(fen_r)
    xr = np.arange(m, dtype=float)
    try:
      a_r, b_r, _c_r = np.polyfit(xr, fen_r, 2)
    except Exception:
      a_r, b_r = 0.0, 0.0
    if a_r > 0:
      sommet_courbe = -b_r / (2.0 * a_r)
      if 0.25 * m <= sommet_courbe <= 0.75 * m:
        y_min = float(np.min(fen_r))
        if fen_r[-1] > y_min + atr * 0.5 and fen_r[-1] > fen_r[0] - atr * 0.2:
          largeur = max(2, m // 3)
          neck = float(np.max(highs[-m:][:largeur]))
          ajouter(
              "Arrondi par le bas (rounding bottom)",
              1,
              "validée" if prix_act > neck else "en formation",
              neck,
              float(np.min(lows[-m:])),
              "Arrondi par le bas : creux en U, retournement lent vers le haut.",
          )

  # --- Sommet élargi (broadening top) ---
  if len(pics) >= 3 and len(creux) >= 3:
    hp = [float(highs[i]) for i in pics[-3:]]
    lp = [float(lows[i]) for i in creux[-3:]]
    if (
        hp[1] > hp[0] + atr * 0.3
        and hp[2] > hp[1] + atr * 0.3
        and lp[1] < lp[0] - atr * 0.3
        and lp[2] < lp[1] - atr * 0.3
    ):
      ajouter(
          "Sommet élargi (broadening top)",
          -1,
          "validée" if prix_act < lp[2] else "en formation",
          lp[2],
          hp[2],
          "Sommet élargi : hauts qui montent, bas qui descendent → baisse probable.",
      )

  if not figures:
    return vide

  figures.sort(key=lambda f: 0 if f["statut"] == "validée" else 1)
  figures = figures[:3]
  poids_total = sum(f["poids"] for f in figures if f["poids"] > 0)
  biais = (
      sum(f["biais"] * f["poids"] for f in figures) / poids_total
      if poids_total > 0
      else 0.0
  )
  haussiers = [
      f for f in figures if f["biais"] == 1 and f["poids"] > 0
  ]
  baissiers = [
      f for f in figures if f["biais"] == -1 and f["poids"] > 0
  ]
  resume = " | ".join(
      f"{f['nom']} ({f['statut']}, neckline {formater_prix(f['niveau'])})"
      for f in figures
  )
  return {
      "figures": figures,
      "biais": round(float(biais), 2),
      "resume": resume,
      "noms_haussiers": [f["nom"] for f in haussiers],
      "noms_baissiers": [f["nom"] for f in baissiers],
      "plus_bas_haussier": (
          min(f["extremum"] for f in haussiers) if haussiers else None
      ),
      "plus_haut_baissier": (
          max(f["extremum"] for f in baissiers) if baissiers else None
      ),
  }


def ajuster_stop_selon_figures(
    hausse_b: bool,
    entree_v: float,
    stop_v: float,
    dist_s: float,
    atr_g: float,
    prix_v: float,
    figures_info: dict,
) -> tuple[float, str]:
  """Place le Stop derrière la figure de retournement détectée.

  - Figure dans le sens du trade : Stop derrière son extremum (bas de la
    figure pour un BUY, haut pour un SELL).
  - Figure opposée en formation : Stop resserré derrière son neckline (sa
    cassure confirme le retournement).
  """
  figures = [
      f
      for f in (figures_info or {}).get("figures", [])
      if float(f.get("poids", 1.0)) > 0
  ]
  if not figures:
    return stop_v, ""
  marge = max(atr_g * 0.25, prix_v * 0.0012)
  dist_min = max(atr_g * 0.45, prix_v * 0.0015)
  dist_max = max(dist_s * 1.6, dist_min * 1.1)
  sens_fig = 1 if hausse_b else -1
  meme_sens = [f for f in figures if int(f.get("biais", 0)) == sens_fig]
  oppose = [f for f in figures if int(f.get("biais", 0)) == -sens_fig]
  oppose.sort(key=lambda f: 0 if f.get("statut") == "validée" else 1)

  for f in meme_sens:
    extremum = f.get("extremum")
    if extremum is None:
      continue
    cible = float(extremum) - marge if hausse_b else float(extremum) + marge
    distance = (entree_v - cible) if hausse_b else (cible - entree_v)
    if dist_min <= distance <= dist_max:
      stop_v = max(0.0001, cible)
      cote = "sous le bas" if hausse_b else "au-dessus du haut"
      return stop_v, (
          f"Stop placé {cote} de la figure « {f['nom']} »"
          f" ({formater_prix(stop_v)})"
      )

  for f in oppose:
    niveau = f.get("niveau")
    if niveau is None:
      continue
    cible = float(niveau) - marge if hausse_b else float(niveau) + marge
    distance = (entree_v - cible) if hausse_b else (cible - entree_v)
    if not (dist_min <= distance <= dist_max * 0.9):
      continue
    if hausse_b and cible > stop_v:
      return max(0.0001, cible), (
          f"Stop resserré sous le neckline de « {f['nom']} » : cassure ="
          " retournement confirmé"
      )
    if (not hausse_b) and cible < stop_v:
      return cible, (
          f"Stop resserré au-dessus du neckline de « {f['nom']} » : cassure ="
          " retournement confirmé"
      )
  return stop_v, ""


def enregistrer_resultat_figures(
    aj: dict, noms: list, gagne: bool
) -> None:
  """Met à jour l'historique réussite/échec de chaque figure (apprentissage)."""
  stats = aj.get("figures_stats")
  if not isinstance(stats, dict):
    stats = {}
    aj["figures_stats"] = stats
  cle = "ok" if gagne else "ko"
  for nom in noms or []:
    s = stats.get(nom)
    if not isinstance(s, dict):
      s = {"ok": 0, "ko": 0}
      stats[nom] = s
    s[cle] = int(s.get(cle, 0)) + 1


def compter_stops_du_jour(journal_virtuel: list, date_txt: str) -> int:
  """Nombre de Stop Loss touchés aujourd'hui (journal virtuel, tous actifs)."""
  total = 0
  for e in journal_virtuel or []:
    if not isinstance(e, dict):
      continue
    if str(e.get("Date", "")) != date_txt:
      continue
    if str(e.get("Résultat", "")).startswith("PERDU STOP"):
      total += 1
  return total


def evaluer_regles_avant_trade(
    est_hausse: bool,
    prix_v: float,
    entree_v: float,
    stop_v: float,
    atr_g: float,
    df_graph: pd.DataFrame,
    figures_info: dict,
    signal_confirme: bool,
    invalidation_touchee: bool,
    invalidation_proche: bool,
    tp1_atteint: bool,
    risque_eur: float,
    reservoir: float,
    risque_pct: float,
    stops_du_jour: int,
) -> dict:
  """Règles « Avant le trade suivant » (Hyvirtus) appliquées au plan.

  1. Règle d'entrée relue : si c'est non, pas de trade (et pas de FOMO).
  2. Ne jamais risquer plus que la perte prévue (plafond de 1 % du capital).
  3. Après un Stop Loss : moins de trades (taille ÷ 2) ; après deux : repos.
  """
  sens_fig = 1 if est_hausse else -1

  # --- Piège 1 : FOMO (courir après une grosse bougie déjà partie) ---
  fomo = False
  fomo_txt = ""
  if df_graph is not None and len(df_graph) >= 2:
    opens_g = df_graph["Open"].to_numpy(dtype=float)
    highs_g = df_graph["High"].to_numpy(dtype=float)
    lows_g = df_graph["Low"].to_numpy(dtype=float)
    closes_g = df_graph["Close"].to_numpy(dtype=float)
    corps = abs(closes_g[-1] - opens_g[-1])
    amplitude = max(highs_g[-1] - lows_g[-1], 0.0)
    bougie_sens = (
        (closes_g[-1] >= opens_g[-1])
        if est_hausse
        else (closes_g[-1] <= opens_g[-1])
    )
    impulsive = bool(
        bougie_sens and (corps >= atr_g * 1.0 or amplitude >= atr_g * 1.5)
    )
    etendu = bool(
        (prix_v - entree_v) >= atr_g * 0.55
        if est_hausse
        else (entree_v - prix_v) >= atr_g * 0.55
    )
    if impulsive and etendu:
      fomo = True
      fomo_txt = (
          "Bougie impulsive déjà partie loin de l'entrée idéale : ne pas courir"
          " après (FOMO). Rater un mouvement ne coûte rien ; attendre le repli"
          f" vers {formater_prix(entree_v)}."
      )

  # --- Figures de retournement opposées au sens du trade ---
  figures = [
      f
      for f in (figures_info or {}).get("figures", [])
      if float(f.get("poids", 1.0)) > 0
  ]
  oppose_validee = [
      f["nom"]
      for f in figures
      if int(f.get("biais", 0)) == -sens_fig and f.get("statut") == "validée"
  ]
  oppose_formation = [
      f["nom"]
      for f in figures
      if int(f.get("biais", 0)) == -sens_fig and f.get("statut") != "validée"
  ]
  meme_sens = [
      f["nom"] for f in figures if int(f.get("biais", 0)) == sens_fig
  ]
  conflit_valide = bool(oppose_validee)
  if oppose_validee:
    conflit_txt = (
        "Figure de retournement validée contre le sens du trade"
        f" ({', '.join(oppose_validee)}) : pas de trade."
    )
  elif oppose_formation:
    conflit_txt = (
        f"Figure opposée en formation ({', '.join(oppose_formation)}) : Stop"
        " placé derrière son neckline, prudence."
    )
  else:
    conflit_txt = ""

  # --- Règle 1 : règle d'entrée relue ---
  raisons = []
  if not signal_confirme:
    raisons.append("signal pas encore confirmé")
  if invalidation_touchee:
    raisons.append("Stop / invalidation touché")
  if invalidation_proche:
    raisons.append("zone fragile, Stop proche")
  if tp1_atteint:
    raisons.append("TP1 déjà atteint, entrée initiale dépassée")
  if fomo:
    raisons.append("FOMO : bougie impulsive déjà partie, attendre le repli")
  if conflit_valide:
    raisons.append(
        "figure de retournement validée contre le sens"
        f" ({', '.join(oppose_validee)})"
    )
  regle_entree_ok = not raisons
  if regle_entree_ok:
    texte_entree = (
        "OUI : signal confirmé, prix dans la zone d'entrée, aucune figure"
        " validée contre le sens."
    )
    if meme_sens:
      texte_entree += f" Figure(s) dans le sens : {', '.join(meme_sens)}."
    if oppose_formation:
      texte_entree += f" {conflit_txt}"
  else:
    texte_entree = "NON : " + " ; ".join(raisons) + "."

  # --- Règle 2 : ne pas risquer plus que la perte prévue ---
  pct_planifie = min(float(risque_pct), PERTE_PREVUE_PCT_MAX)
  perte_prevue_eur = max(0.0, float(reservoir)) * (pct_planifie / 100.0)
  facteur_perte = perte_prevue_eur / max(float(risque_eur), 1e-9)
  facteur_perte = float(np.clip(facteur_perte, 0.0, 1.0))
  texte_perte = (
      f"Perte prévue max : {perte_prevue_eur:.2f} € ({pct_planifie:g} % du"
      f" capital) — Stop à {formater_prix(stop_v)}, la taille est calculée"
      " pour ne jamais risquer plus."
  )
  if float(risque_pct) > PERTE_PREVUE_PCT_MAX + 1e-9:
    texte_perte += (
        f" Réglage à {float(risque_pct):g} % plafonné à"
        f" {PERTE_PREVUE_PCT_MAX:g} %."
    )
  regle_perte_ok = bool(perte_prevue_eur > 0 and abs(entree_v - stop_v) > 0)

  # --- Règle 3 : Stop Loss touché aujourd'hui (anti-revanche) ---
  if stops_du_jour >= STOPS_JOUR_ARRET:
    texte_revanche = (
        f"{stops_du_jour} Stop Loss aujourd'hui → aucun trade de plus"
        " aujourd'hui. Repos."
    )
    facteur_revanche = 0.0
  elif stops_du_jour >= STOPS_JOUR_REDUCTION:
    texte_revanche = (
        f"{stops_du_jour} Stop Loss aujourd'hui → moins de trades et taille"
        " divisée par 2."
    )
    facteur_revanche = 0.5
  else:
    texte_revanche = "Aucun Stop Loss aujourd'hui : tu peux suivre le plan."
    facteur_revanche = 1.0
  regle_revanche_ok = stops_du_jour < STOPS_JOUR_REDUCTION

  raisons_blocage = list(raisons)
  if stops_du_jour >= STOPS_JOUR_ARRET:
    raisons_blocage.append(
        f"{stops_du_jour} Stop Loss aujourd'hui (règle anti-revanche : repos)"
    )
  trade_autorise = bool(
      regle_entree_ok and stops_du_jour < STOPS_JOUR_ARRET
  )
  facteur_taille = (
      facteur_perte * facteur_revanche if trade_autorise else 0.0
  )

  regles = [
      {
          "n": 1,
          "titre": "Règle d'entrée relue",
          "ok": bool(regle_entree_ok),
          "phrase": "Tu relis ta règle d'entrée. Si c'est non, pas de trade.",
          "texte": texte_entree,
      },
      {
          "n": 2,
          "titre": "Perte prévue",
          "ok": bool(regle_perte_ok),
          "phrase": (
              "Si c'est oui, tu ne risques pas plus que ta perte prévue."
          ),
          "texte": texte_perte,
      },
      {
          "n": 3,
          "titre": "Stop Loss & émotion",
          "ok": bool(regle_revanche_ok),
          "phrase": (
              "Si ce Stop Loss t'a énervé, tu prends moins de trades ce"
              " jour-là, ou aucun."
          ),
          "texte": texte_revanche,
      },
  ]

  return {
      "fomo": fomo,
      "fomo_txt": fomo_txt,
      "conflit_valide": conflit_valide,
      "conflit_txt": conflit_txt,
      "regle_entree_ok": regle_entree_ok,
      "regle_perte_ok": regle_perte_ok,
      "regle_revanche_ok": regle_revanche_ok,
      "trade_autorise": trade_autorise,
      "raison_blocage": " ; ".join(raisons_blocage),
      "facteur_taille": float(facteur_taille),
      "perte_prevue_eur": float(perte_prevue_eur),
      "stops_du_jour": int(stops_du_jour),
      "regles": regles,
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
  rejets_haut = 0
  rejets_bas = 0

  for i in range(1, len(closes)):
    if highs[i] >= vwaps[i] - tol and closes[i] < vwaps[i] - tol * 0.15:
      rejets_haut += 1
    if lows[i] <= vwaps[i] + tol and closes[i] > vwaps[i] + tol * 0.15:
      rejets_bas += 1

  if rejets_haut >= 2:
    note_vwap = f"{rejets_haut} rejets sous VWAP → pression vendeuse active"
  elif rejets_bas >= 2:
    note_vwap = f"{rejets_bas} rebonds sur VWAP → soutien acheteur actif"
  else:
    note_vwap = "Surveillance VWAP (pas de répétition nette)"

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

  debut = max(1, len(df) - 70)
  for i in range(debut, len(df) - 1):
    if lows[i + 1] > highs[i - 1] + seuil:
      bas_z = float(highs[i - 1])
      haut_z = float(lows[i + 1])
      if float(np.min(lows[i + 1 :])) > bas_z + (haut_z - bas_z) * 0.20:
        zones.append({
            "type": "FVG / Imbalance haussier (Demand)",
            "bas": bas_z,
            "haut": haut_z,
            "dist": abs(prix_act - 0.5 * (bas_z + haut_z)),
        })
    elif highs[i + 1] < lows[i - 1] - seuil:
      bas_z = float(highs[i + 1])
      haut_z = float(lows[i - 1])
      if float(np.max(highs[i + 1 :])) < haut_z - (haut_z - bas_z) * 0.20:
        zones.append({
            "type": "FVG / Imbalance baissier (Supply)",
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

  demand = None
  supply = None
  seuil_impulsion = max(atr_v * 0.85, prix_act * 0.0025)

  for i in range(len(df) - 3, max(1, len(df) - 55), -1):
    if demand is None and closes[i] < opens[i]:
      if (
          float(np.max(highs[i + 1 : min(len(df), i + 4)])) - lows[i]
          >= seuil_impulsion
      ):
        demand = {
            "bas": float(lows[i]),
            "haut": float(max(opens[i], highs[i])),
            "label": "OB H4 / Demand",
        }
    if supply is None and closes[i] > opens[i]:
      if (
          highs[i] - float(np.min(lows[i + 1 : min(len(df), i + 4)]))
          >= seuil_impulsion
      ):
        supply = {
            "bas": float(min(opens[i], lows[i])),
            "haut": float(highs[i]),
            "label": "OB H1 / Supply",
        }
    if demand is not None and supply is not None:
      break

  return {"demand": demand, "supply": supply}


def calculer_zone_fib_equilibre(df: pd.DataFrame, prix_act: float) -> dict:
  if df is None or len(df) < 10:
    return {
        "swing_low": prix_act * 0.98,
        "swing_high": prix_act * 1.02,
        "eq_50": prix_act,
        "fib_618": prix_act * 0.995,
        "fib_705": prix_act * 0.99,
        "fib_786": prix_act * 0.985,
        "crt_d_h": prix_act * 1.015,
        "crt_d_l": prix_act * 0.985,
        "position_txt": "Équilibre (0.5)",
    }

  fen = df.tail(min(len(df), 60))
  swing_low = float(fen["Low"].min())
  swing_high = float(fen["High"].max())
  amp = max(swing_high - swing_low, 1e-9)

  fen_24 = df.tail(min(len(df), 24))
  crt_d_h = float(fen_24["High"].max())
  crt_d_l = float(fen_24["Low"].min())

  eq_50 = swing_low + 0.50 * amp
  fib_618 = swing_high - 0.618 * amp
  fib_705 = swing_high - 0.705 * amp
  fib_786 = swing_high - 0.786 * amp

  if prix_act <= eq_50:
    position_txt = "Zone DISCOUNT (< 0.5 — favorable retest & rebond)"
  else:
    position_txt = "Zone PREMIUM (> 0.5 — favorable prises de profit)"

  return {
      "swing_low": swing_low,
      "swing_high": swing_high,
      "eq_50": eq_50,
      "fib_618": fib_618,
      "fib_705": fib_705,
      "fib_786": fib_786,
      "position_txt": position_txt,
      "crt_d_h": crt_d_h,
      "crt_d_l": crt_d_l,
  }


def analyser_structure_smc(
    df: pd.DataFrame, atr_v: float, prix_act: float
) -> dict:
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  n = len(df)

  pics_idx = []
  creux_idx = []
  for i in range(max(1, n - 50), n - 1):
    if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]:
      pics_idx.append(i)
    if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]:
      creux_idx.append(i)

  structure_label = "Range (EQH / EQL — consolidation)"
  biais_structure: bool | None = None
  evenement_smc = "Surveillance BOS / CHoCH"
  cassure_structure_validee = False

  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    h_prev, h_last = float(highs[pics_idx[-2]]), float(highs[pics_idx[-1]])
    l_prev, l_last = float(lows[creux_idx[-2]]), float(lows[creux_idx[-1]])

    if h_last > h_prev and l_last > l_prev:
      structure_label = "Haussière (HH / HL)"
      if prix_act < l_last - atr_v * 0.05:
        biais_structure = False
        cassure_structure_validee = True
        evenement_smc = (
            f"CHoCH baissier (cassure dernier creux HL {formater_prix(l_last)})"
        )
      elif prix_act > h_last + atr_v * 0.05:
        biais_structure = True
        cassure_structure_validee = True
        evenement_smc = (
            f"BOS haussier (cassure dernier sommet HH {formater_prix(h_last)})"
        )
      else:
        biais_structure = True
        evenement_smc = (
            "Continuation HH/HL (surveillance BOS au-dessus de"
            f" {formater_prix(h_last)})"
        )
    elif h_last < h_prev and l_last < l_prev:
      structure_label = "Baissière (LH / LL)"
      if prix_act > h_last + atr_v * 0.05:
        biais_structure = True
        cassure_structure_validee = True
        evenement_smc = (
            f"CHoCH haussier (cassure dernier sommet LH {formater_prix(h_last)})"
        )
      elif prix_act < l_last - atr_v * 0.05:
        biais_structure = False
        cassure_structure_validee = True
        evenement_smc = (
            f"BOS baissier (cassure dernier creux LL {formater_prix(l_last)})"
        )
      else:
        biais_structure = False
        evenement_smc = (
            "Continuation LH/LL (surveillance BOS sous"
            f" {formater_prix(l_last)})"
        )
    else:
      if prix_act < min(l_prev, l_last):
        biais_structure = False
        cassure_structure_validee = True
        structure_label = "Poussée baissière sous creux récent"
        evenement_smc = f"Cassure sous {formater_prix(min(l_prev, l_last))}"
      elif prix_act > max(h_prev, h_last):
        biais_structure = True
        cassure_structure_validee = True
        structure_label = "Poussée haussière au-dessus du sommet récent"
        evenement_smc = (
            f"Cassure au-dessus de {formater_prix(max(h_prev, h_last))}"
        )
      else:
        structure_label = "Range / Transition (EQH / EQL)"
        evenement_smc = "Attente cassure nette (BOS) ou retournement (CHoCH)"

  amp_recente = (
      float(np.max(highs[-6:]) - np.min(lows[-6:])) if n >= 6 else atr_v
  )
  amp_fond = (
      float(np.max(highs[-24:-6]) - np.min(lows[-24:-6]))
      if n >= 24
      else amp_recente
  )

  ema_ref = float(
      EMAIndicator(close=df["Close"], window=min(21, n)).ema_indicator().iloc[-1]
  )
  if amp_recente < max(amp_fond * 0.55, atr_v * 1.1):
    phase_cycle = "Consolidation / Range"
  elif abs(float(closes[-1] - closes[-6])) > atr_v * 2.2 if n >= 6 else False:
    phase_cycle = "Expansion / Impulsion"
  elif biais_structure is True and float(closes[-1]) < ema_ref:
    phase_cycle = "Retracement / Correction"
  elif biais_structure is False and float(closes[-1]) > ema_ref:
    phase_cycle = "Retracement / Correction"
  else:
    phase_cycle = "Renversement / Transition"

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
  pics_idx = smc["pics_idx"]
  creux_idx = smc["creux_idx"]

  marge_prix = max(atr_v * 0.25, prix_act * 0.001)
  bsl_candidats = sorted([
      float(highs[i]) for i in pics_idx if float(highs[i]) > prix_act + marge_prix
  ])
  ssl_candidats = sorted(
      [
          float(lows[i])
          for i in creux_idx
          if float(lows[i]) < prix_act - marge_prix
      ],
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

  fvg_zones = detecter_fvg_imbalance(df, prix_act, atr_v, max_fvg=3)
  obs = detecter_orderblocks(df, prix_act, atr_v)
  fib_info = calculer_zone_fib_equilibre(df, prix_act)
  vwap_serie = calculer_vwap_serie(df, fenetre=24)
  vwap_act = float(vwap_serie.iloc[-1])
  vwap_info = detecter_rejets_vwap(df, vwap_serie, atr_v)
  anat_info = analyser_anatomie_bougies(df)

  derniers_closes = closes[-4:] if n >= 4 else closes
  derniers_opens = opens[-4:] if n >= 4 else opens
  bougies_vertes_4 = int(np.sum(derniers_closes >= derniers_opens))
  pente_2 = float(closes[-1] - closes[-2]) if n >= 2 else 0.0
  pente_3 = float(closes[-1] - closes[-3]) if n >= 3 else 0.0
  pente_5 = float(closes[-1] - closes[-5]) if n >= 5 else pente_3
  dernier_haut_3 = float(np.max(highs[-4:-1])) if n >= 4 else float(highs[-1])
  dernier_bas_3 = float(np.min(lows[-4:-1])) if n >= 4 else float(lows[-1])

  haut_zone_6 = float(np.max(highs[-7:-1])) if n >= 7 else dernier_haut_3
  bas_zone_6 = float(np.min(lows[-7:-1])) if n >= 7 else dernier_bas_3
  compression_active = bool((haut_zone_6 - bas_zone_6) < atr_v * 1.45)

  seuil_bascule = max(atr_v * 0.15, prix_act * 0.0006)
  cassure_hausse = (
      float(closes[-1]) > dernier_haut_3 + seuil_bascule and pente_3 > 0
  )
  cassure_baisse = (
      float(closes[-1]) < dernier_bas_3 - seuil_bascule and pente_3 < 0
  )

  ema_court = float(
      EMAIndicator(close=df["Close"], window=9).ema_indicator().iloc[-1]
  )
  ema_21 = float(
      EMAIndicator(close=df["Close"], window=21).ema_indicator().iloc[-1]
  )
  rsi_series = RSIIndicator(close=df["Close"], window=14).rsi()
  rsi_act = float(rsi_series.iloc[-1])

  score_hausse = 0
  if pente_3 > seuil_bascule or pente_5 > seuil_bascule * 1.5:
    score_hausse += 2
  if bougies_vertes_4 >= 3:
    score_hausse += 2
  if cassure_hausse or float(closes[-1]) > float(opens[-1]):
    score_hausse += 1
  if cassure_hausse:
    score_hausse += 1
  if ema_court >= ema_21:
    score_hausse += 1
  if rsi_act >= 50:
    score_hausse += 1
  if vwap_info["rejets_bas"] >= 2 and prix_act >= vwap_act:
    score_hausse += 1
  if anat_info["biais_bougie"] > 0:
    score_hausse += 1
  if smc["biais_structure"] is True:
    score_hausse += 2

  score_baisse = 0
  if pente_3 < -seuil_bascule or pente_5 < -seuil_bascule * 1.5:
    score_baisse += 2
  if bougies_vertes_4 <= 1:
    score_baisse += 2
  if cassure_baisse or float(closes[-1]) < float(opens[-1]):
    score_baisse += 1
  if cassure_baisse:
    score_baisse += 1
  if ema_court <= ema_21:
    score_baisse += 1
  if rsi_act <= 50:
    score_baisse += 1
  if vwap_info["rejets_haut"] >= 2 and prix_act <= vwap_act:
    score_baisse += 1
  if anat_info["biais_bougie"] < 0:
    score_baisse += 1
  if smc["biais_structure"] is False:
    score_baisse += 2

  retournement_structurel = bool(
      smc["cassure_structure_validee"]
      or cassure_hausse
      or cassure_baisse
      or (score_hausse >= score_baisse + 2)
      or (score_baisse >= score_hausse + 2)
  )

  corps_moyen_3 = (
      float(np.mean(np.abs(closes[-4:-1] - opens[-4:-1])))
      if n >= 4
      else abs(pente_2)
  )
  ralentissement = bool(
      corps_moyen_3 < atr_v * 0.35 or abs(pente_2) < atr_v * 0.18
  )

  if smc["biais_structure"] is True and score_hausse >= score_baisse:
    sens_cible = True
  elif smc["biais_structure"] is False and score_baisse >= score_hausse:
    sens_cible = False
  elif cassure_hausse or score_hausse >= score_baisse + 2:
    sens_cible = True
  elif cassure_baisse or score_baisse >= score_hausse + 2:
    sens_cible = False
  elif smc["biais_structure"] is not None:
    sens_cible = smc["biais_structure"]
  else:
    sens_cible = bool(score_hausse >= score_baisse)

  return {
      "bsl": bsl_3,
      "ssl": ssl_3,
      "fvg_zones": fvg_zones,
      "obs": obs,
      "fib_info": fib_info,
      "vwap": vwap_act,
      "vwap_serie": vwap_serie,
      "vwap_info": vwap_info,
      "structure_label": smc["structure_label"],
      "biais_structure": smc["biais_structure"],
      "evenement_smc": smc["evenement_smc"],
      "phase_cycle": smc["phase_cycle"],
      "lecture_bougie": anat_info["lecture_bougie"],
      "sens_brut": sens_cible,
      "retournement_rapide": retournement_structurel,
      "compression_active": compression_active,
      "score_hausse": score_hausse,
      "score_baisse": score_baisse,
      "ema_9": ema_court,
      "ema_21": ema_21,
      "rsi_act": rsi_act,
      "structure_txt": f"{smc['structure_label']} | {smc['evenement_smc']}",
      "ralentissement": ralentissement,
      "haut_recent": float(np.max(highs[-3:])),
      "bas_recent": float(np.min(lows[-3:])),
      "plus_bas_8": float(np.min(lows[-8:])) if n >= 8 else float(np.min(lows)),
      "plus_haut_8": (
          float(np.max(highs[-8:])) if n >= 8 else float(np.max(highs))
      ),
  }


def evaluer_3_bougies_persistant(
    df: pd.DataFrame,
    sens_brut: bool,
    retournement_rapide: bool,
    ema_rapide: float,
    ema_lente: float,
    rsi_val: float,
    filtre_rsi_tendance: bool,
    verrou_3_bougies: bool,
    forcer_3_sur_3: bool,
) -> tuple[bool, int, bool]:
  if forcer_3_sur_3:
    return sens_brut, 3, True
  if len(df) < 5:
    return sens_brut, 0, False

  closes_3 = df["Close"].iloc[-4:-1].to_numpy(dtype=float)
  opens_3 = df["Open"].iloc[-4:-1].to_numpy(dtype=float)
  validees = (
      int(np.sum(closes_3 >= opens_3))
      if sens_brut
      else int(np.sum(closes_3 <= opens_3))
  )
  trois_validees = validees >= 3

  if retournement_rapide:
    return sens_brut, validees, trois_validees
  if filtre_rsi_tendance and not trois_validees and not verrou_3_bougies:
    if sens_brut and not (ema_rapide >= ema_lente and rsi_val >= 30.0):
      return False, validees, False
    if not sens_brut and not (ema_rapide <= ema_lente and rsi_val <= 70.0):
      return True, validees, False
  return sens_brut, validees, trois_validees


def est_bsl_franchi(niveau: float, prix_act: float, haut_recent: float) -> bool:
  return bool(prix_act >= niveau or haut_recent >= niveau)


def est_ssl_franchi(niveau: float, prix_act: float, bas_recent: float) -> bool:
  return bool(prix_act <= niveau or bas_recent <= niveau)


def formater_statut_bsl(
    niveau: float, prix_act: float, haut_recent: float
) -> str:
  if est_bsl_franchi(niveau, prix_act, haut_recent):
    return f'<span class="badge-vert">{formater_prix(niveau)} (FRANCHI ✓)</span>'
  return (
      f'<span class="badge-rouge">{formater_prix(niveau)} (PAS ENCORE'
      " ATTEINT)</span>"
  )


def formater_statut_ssl(
    niveau: float, prix_act: float, bas_recent: float
) -> str:
  if est_ssl_franchi(niveau, prix_act, bas_recent):
    return (
        f'<span class="badge-rouge">{formater_prix(niveau)} (CASSÉ /'
        " FRANCHI)</span>"
    )
  return (
      f'<span class="badge-vert">{formater_prix(niveau)} (PAS ENCORE'
      " ATTEINT)</span>"
  )


def calculer_entree_et_tp1_bougie(
    hausse_b: bool,
    prix_v: float,
    atr_g: float,
    spread_val: float,
    liq: dict,
    dist_s: float,
    df_ref: pd.DataFrame,
    marge_bonus: float = 0.0,
    mode_scalp_5m: bool = False,
) -> tuple[float, str, float]:
  fib_info = liq["fib_info"]
  obs = liq["obs"]
  mult_marge = 0.35 if mode_scalp_5m else 0.45
  marge_stop = max(
      atr_g * (mult_marge + marge_bonus), dist_s * 0.35, prix_v * 0.0012
  )
  facteur_repli = float(np.clip(0.35 + marge_bonus, 0.15, 0.85))

  highs_arr = (
      df_ref["High"].to_numpy(dtype=float)
      if len(df_ref) >= 1
      else np.array([prix_v])
  )
  lows_arr = (
      df_ref["Low"].to_numpy(dtype=float)
      if len(df_ref) >= 1
      else np.array([prix_v])
  )
  opens_arr = (
      df_ref["Open"].to_numpy(dtype=float)
      if len(df_ref) >= 1
      else np.array([prix_v])
  )

  haut_bougie_actuelle = max(float(highs_arr[-1]), float(opens_arr[-1]), prix_v)
  bas_bougie_actuelle = min(float(lows_arr[-1]), float(opens_arr[-1]), prix_v)
  ouverture_actuelle = float(opens_arr[-1])
  amp_bougie = max(haut_bougie_actuelle - bas_bougie_actuelle, atr_g * 0.25)

  haut_bougies_3 = (
      float(np.max(highs_arr[-3:]))
      if len(highs_arr) >= 3
      else haut_bougie_actuelle
  )
  bas_bougies_3 = (
      float(np.min(lows_arr[-3:]))
      if len(lows_arr) >= 3
      else bas_bougie_actuelle
  )

  if hausse_b:
    repli_bougie = min(
        ouverture_actuelle,
        haut_bougie_actuelle - amp_bougie * facteur_repli,
    )
    candidats_bas = [repli_bougie, bas_bougie_actuelle]
    if fib_info["fib_618"] < prix_v:
      candidats_bas.append(float(fib_info["fib_618"]))
    if obs.get("demand"):
      haut_dem = float(obs["demand"]["haut"])
      if haut_dem < prix_v:
        candidats_bas.append(haut_dem)

    cible_basse = min(candidats_bas)
    stop_estime = max(0.0001, cible_basse - dist_s)
    if cible_basse <= stop_estime + marge_stop:
      cible_basse = min(prix_v, stop_estime + marge_stop)
    entree_ideale = max(0.0001, cible_basse + spread_val)

    cibles_haut = [
        x
        for x in [haut_bougie_actuelle, haut_bougies_3] + list(liq["bsl"])
        if float(x) > entree_ideale + max(atr_g * 0.22, prix_v * 0.0010)
    ]
    tp1_bougie = (
        min(cibles_haut)
        if cibles_haut
        else entree_ideale + max(atr_g * 0.65, prix_v * 0.0022)
    )

    if prix_v <= entree_ideale + max(atr_g * 0.15, prix_v * 0.0008):
      etat_entree = "Bas de bougie atteint (entrée BUY optimisée)"
    else:
      etat_entree = (
          f"Attendre repli bas de bougie ({formater_prix(entree_ideale)})"
      )
    return entree_ideale, etat_entree, tp1_bougie

  rebond_bougie = max(
      ouverture_actuelle,
      bas_bougie_actuelle + amp_bougie * facteur_repli,
  )
  candidats_hauts = [rebond_bougie, haut_bougie_actuelle]
  if fib_info["eq_50"] > prix_v:
    candidats_hauts.append(float(fib_info["eq_50"]))
  if fib_info["fib_618"] > prix_v:
    candidats_hauts.append(float(fib_info["fib_618"]))
  if obs.get("supply"):
    bas_sup = float(obs["supply"]["bas"])
    if bas_sup > prix_v:
      candidats_hauts.append(bas_sup)

  cible_haute = max(candidats_hauts)
  stop_estime = cible_haute + dist_s
  if cible_haute >= stop_estime - marge_stop:
    cible_haute = max(prix_v, stop_estime - marge_stop)
  entree_ideale = max(0.0001, cible_haute)

  cibles_bas = [
      x
      for x in [bas_bougie_actuelle, bas_bougies_3] + list(liq["ssl"])
      if float(x) < entree_ideale - max(atr_g * 0.22, prix_v * 0.0010)
  ]
  tp1_bougie = (
      max(0.0001, max(cibles_bas))
      if cibles_bas
      else max(0.0001, entree_ideale - max(atr_g * 0.65, prix_v * 0.0022))
  )

  if prix_v >= entree_ideale - max(atr_g * 0.15, prix_v * 0.0008):
    etat_entree = "Haut de bougie atteint (entrée SELL optimisée)"
  else:
    etat_entree = (
        f"Attendre rebond haut de bougie ({formater_prix(entree_ideale)})"
    )
  return entree_ideale, etat_entree, tp1_bougie


def extremes_depuis(
    df: pd.DataFrame, t_ref, prix_v: float, etat: dict
) -> tuple[float, float]:
  """Plus haut / plus bas rencontrés depuis la création de l'état `etat`."""
  haut = max(float(prix_v), float(etat.get("h_run", prix_v)))
  bas = min(float(prix_v), float(etat.get("l_run", prix_v)))
  if df is not None and len(df) and t_ref is not None:
    apres = df.loc[df.index > t_ref]
    if not apres.empty:
      haut = max(haut, float(apres["High"].max()))
      bas = min(bas, float(apres["Low"].min()))
  etat["h_run"] = haut
  etat["l_run"] = bas
  return haut, bas


def evaluer_et_suivre_repli(
    cle_plan: str,
    cle_mem: str,
    symbole: str,
    est_hausse: bool,
    prix_v: float,
    haut_rapide: float,
    bas_rapide: float,
    stop_v: float,
    tp1_v: float,
    atr_g: float,
    liq: dict,
    df_calc: pd.DataFrame,
    aj: dict,
) -> dict:
  fib_info = liq["fib_info"]
  obs = liq["obs"]
  vwap_v = float(liq["vwap"])
  lows = (
      df_calc["Low"].to_numpy(dtype=float)
      if len(df_calc) >= 1
      else np.array([prix_v])
  )
  highs = (
      df_calc["High"].to_numpy(dtype=float)
      if len(df_calc) >= 1
      else np.array([prix_v])
  )

  bas_bougie = float(lows[-1])
  haut_bougie = float(highs[-1])
  bas_3 = float(np.min(lows[-3:])) if len(lows) >= 3 else bas_bougie
  haut_3 = float(np.max(highs[-3:])) if len(highs) >= 3 else haut_bougie

  repli_ok_cnt = int(aj.get("repli_ok", 0))
  repli_ko_cnt = int(aj.get("repli_ko", 0))
  total_repli = repli_ok_cnt + repli_ko_cnt
  taux_repli = (repli_ok_cnt / total_repli) if total_repli > 0 else 0.55

  descente_max_realiste = max(atr_g * 0.75, prix_v * 0.0022)
  if total_repli >= 2 and taux_repli < 0.45:
    descente_max_realiste *= 0.72

  repli_ajuste = False
  if est_hausse:
    cible_brute = min(
        prix_v - max(atr_g * 0.25, prix_v * 0.0008),
        float(fib_info["fib_618"])
        if float(fib_info["fib_618"]) < prix_v
        else prix_v - max(atr_g * 0.35, prix_v * 0.0012),
    )
    if obs.get("demand"):
      haut_dem = float(obs["demand"]["haut"])
      if haut_dem < prix_v:
        cible_brute = min(cible_brute, haut_dem)

    plancher_cred = max(
        prix_v - descente_max_realiste,
        min(bas_3, vwap_v) if min(bas_3, vwap_v) < prix_v else bas_bougie,
        stop_v + max(atr_g * 0.25, prix_v * 0.001),
    )
    if cible_brute < plancher_cred:
      cible_repli = plancher_cred
      repli_ajuste = True
    else:
      cible_repli = min(cible_brute, prix_v)

    repli_stop = max(0.0001, cible_repli - max(atr_g * 0.35, prix_v * 0.0012))
    repli_tp1 = max(
        cible_repli + max(atr_g * 0.25, prix_v * 0.001),
        min(tp1_v, haut_3 if haut_3 > cible_repli else tp1_v),
    )
    credibilite_ok = (not liq["compression_active"]) and (
        liq["score_baisse"] >= 2 or not liq["ralentissement"]
    )
    priorite_txt = (
        "PRIORITÉ NORMALE (descente crédible)"
        if credibilite_ok and not repli_ajuste
        else (
            "PRIORITÉ MODÉRÉE (repli remonté à un niveau plus réaliste)"
            if repli_ajuste
            else "PRIORITÉ RÉDUITE (descente incertaine / peu marquée)"
        )
    )
    point_retest_graph = max(
        stop_v + abs(cible_repli - stop_v) * 0.20, cible_repli
    )
  else:
    cible_brute = max(
        prix_v + max(atr_g * 0.25, prix_v * 0.0008),
        float(fib_info["eq_50"])
        if float(fib_info["eq_50"]) > prix_v
        else prix_v + max(atr_g * 0.35, prix_v * 0.0012),
    )
    if obs.get("supply"):
      bas_sup = float(obs["supply"]["bas"])
      if bas_sup > prix_v:
        cible_brute = max(cible_brute, bas_sup)

    plafond_cred = min(
        prix_v + descente_max_realiste,
        max(haut_3, vwap_v) if max(haut_3, vwap_v) > prix_v else haut_bougie,
        stop_v - max(atr_g * 0.25, prix_v * 0.001),
    )
    if cible_brute > plafond_cred:
      cible_repli = plafond_cred
      repli_ajuste = True
    else:
      cible_repli = max(cible_brute, prix_v)

    repli_stop = cible_repli + max(atr_g * 0.35, prix_v * 0.0012)
    repli_tp1 = max(
        0.0001,
        min(
            cible_repli - max(atr_g * 0.25, prix_v * 0.001),
            max(tp1_v, bas_3 if bas_3 < cible_repli else tp1_v),
        ),
    )
    credibilite_ok = (not liq["compression_active"]) and (
        liq["score_hausse"] >= 2 or not liq["ralentissement"]
    )
    priorite_txt = (
        "PRIORITÉ NORMALE (rebond/mouvement crédible)"
        if credibilite_ok and not repli_ajuste
        else (
            "PRIORITÉ MODÉRÉE (niveau ajusté au plus réaliste)"
            if repli_ajuste
            else "PRIORITÉ RÉDUITE (mouvement incertain)"
        )
    )
    point_retest_graph = min(
        stop_v - abs(stop_v - cible_repli) * 0.20, cible_repli
    )

  cle_repli = f"suivi_repli_{cle_plan}"
  etat_mem = st.session_state.get(cle_repli)
  if (
      etat_mem is None
      or etat_mem.get("est_hausse") != est_hausse
      or etat_mem.get("statut") in ("REPLI ATTEINT ✓", "REPLI RATÉ / TROP BAS ✕")
  ):
    etat_mem = {
        "est_hausse": est_hausse,
        "cible": cible_repli,
        "stop": repli_stop,
        "tp1": repli_tp1,
        "statut": "EN COURS (SURVEILLÉ)",
        "t_ref": df_calc.index[-1] if len(df_calc) else None,
    }
    st.session_state[cle_repli] = etat_mem

  if etat_mem.get("t_ref") is not None:
    haut_rapide, bas_rapide = extremes_depuis(
        df_calc, etat_mem["t_ref"], prix_v, etat_mem
    )

  cible_suivie = float(etat_mem["cible"])
  stop_suivi = float(etat_mem["stop"])
  tp1_suivi = float(etat_mem["tp1"])

  offset_repere = float(st.session_state.ecarts_reperes.get(symbole, 0.0))
  source_flux = (
      f"Repère XTB ({offset_repere:+.4f})"
      if offset_repere != 0.0
      else "Yahoo Finance (décalé auto)"
  )
  sens_repli_txt = "BUY (descente)" if est_hausse else "SELL (rebond)"

  if etat_mem["statut"] == "EN COURS (SURVEILLÉ)":
    if est_hausse:
      niveau_atteint = prix_v <= cible_suivie or bas_rapide <= cible_suivie
      niveau_rate = (
          prix_v >= tp1_suivi
          or haut_rapide >= tp1_suivi
          or prix_v <= stop_suivi
          or bas_rapide <= stop_suivi
      )
      mot_ok, mot_ko = "Repli", "Repli"
      suite_ko = " remontée & marge entrée ajustée"
    else:
      niveau_atteint = prix_v >= cible_suivie or haut_rapide >= cible_suivie
      niveau_rate = (
          prix_v <= tp1_suivi
          or bas_rapide <= tp1_suivi
          or prix_v >= stop_suivi
          or haut_rapide >= stop_suivi
      )
      mot_ok, mot_ko = "Rebond", "Niveau"
      suite_ko = " ajustée"

    resultat_journal = ""
    if niveau_atteint:
      etat_mem["statut"] = "REPLI ATTEINT ✓"
      aj["repli_ok"] = int(aj.get("repli_ok", 0)) + 1
      aj["dernier_ajustement"] = (
          f"{mot_ok} {formater_prix(cible_suivie)} atteint ✓ → niveau validé"
      )
      resultat_journal = "REPLI ATTEINT ✓"
    elif niveau_rate:
      etat_mem["statut"] = "REPLI RATÉ / TROP BAS ✕"
      aj["repli_ko"] = int(aj.get("repli_ko", 0)) + 1
      aj["marge_entree_bonus"] = round(
          min(0.45, float(aj.get("marge_entree_bonus", 0.0)) + 0.05), 3
      )
      aj["dernier_ajustement"] = (
          f"{mot_ko} {formater_prix(cible_suivie)} non atteint ✕ → cible"
          f"{suite_ko}"
      )
      resultat_journal = "REPLI RATÉ / TROP BAS ✕"

    if resultat_journal:
      ajouter_entree_journal({
          "Heure": heure_paris_maintenant(),
          "Actif": symbole,
          "Flux": source_flux,
          "Sens": sens_repli_txt,
          "Entrée": formater_prix(cible_suivie),
          "Stop": formater_prix(stop_suivi),
          "TP1/2/3": (
              f"{formater_prix(tp1_suivi)} / {formater_prix(tp1_v)} /"
              f" {formater_prix(tp1_v)}"
          ),
          "Résultat": resultat_journal,
          "Ajustement": aj["dernier_ajustement"],
      })

  return {
      "cible_repli": cible_suivie,
      "stop_repli": stop_suivi,
      "tp1_repli": tp1_suivi,
      "statut_repli": etat_mem["statut"],
      "repli_ajuste": repli_ajuste,
      "priorite_repli": priorite_txt,
      "point_retest_graph": float(point_retest_graph),
      "repli_ok": int(aj.get("repli_ok", 0)),
      "repli_ko": int(aj.get("repli_ko", 0)),
  }


def evaluer_mouvement_et_timing(
    df_calc: pd.DataFrame,
    prix_v: float,
    entree_v: float,
    stop_v: float,
    tp1_v: float,
    atr_g: float,
    est_hausse: bool,
    compression_active: bool,
    signal_confirme: bool,
    invalidation_touchee: bool,
    invalidation_proche: bool,
    tp1_atteint: bool,
) -> dict:
  highs = df_calc["High"].to_numpy(dtype=float)
  lows = df_calc["Low"].to_numpy(dtype=float)
  closes = df_calc["Close"].to_numpy(dtype=float)

  amps_recentes = (
      highs[-6:] - lows[-6:]
      if len(df_calc) >= 6
      else np.array([max(atr_g * 0.5, 1e-6)])
  )
  amp_moy_bougie = max(float(np.mean(amps_recentes)), prix_v * 0.0005, 1e-6)
  amp_derniere = (
      float(highs[-1] - lows[-1]) if len(df_calc) >= 1 else amp_moy_bougie
  )
  ratio_expansion = amp_derniere / amp_moy_bougie

  score_mvt = 35
  if compression_active:
    score_mvt += 22
  if ratio_expansion >= 1.25:
    score_mvt += 22
  elif ratio_expansion < 0.65:
    score_mvt -= 12
  if len(closes) >= 4:
    pente_rapide = abs(float(closes[-1] - closes[-4])) / max(atr_g, 1e-6)
    if pente_rapide >= 0.9:
      score_mvt += 15
    elif pente_rapide < 0.25:
      score_mvt -= 10
  score_mvt = int(np.clip(score_mvt, 10, 95))

  if score_mvt >= 70:
    etat_mvt = (
        f"MOUVEMENT ACTIF / RÉVEIL DÉTECTÉ ({score_mvt}/100 — expansion"
        f" {ratio_expansion:.1f}x)"
    )
  elif compression_active and score_mvt >= 50:
    etat_mvt = (
        f"COMPRESSION / RESSORT TENDU ({score_mvt}/100 — cassure à surveiller)"
    )
  else:
    etat_mvt = f"RYTHME CALME / MODÉRÉ ({score_mvt}/100)"

  dist_tp1 = max(abs(tp1_v - prix_v), 1e-9)
  dist_stop = max(abs(prix_v - stop_v), 1e-9)
  ratio_tp1_stop = dist_tp1 / dist_stop

  if tp1_atteint:
    allure_tp1 = "TP1 déjà validé ✓"
  else:
    nb_bougies_est = float(np.clip(dist_tp1 / amp_moy_bougie, 0.5, 25.0))
    if nb_bougies_est <= 3.0:
      allure_tp1 = f"TP1 à portée rapide (~{nb_bougies_est:.1f} bougies)"
    elif nb_bougies_est <= 8.0:
      allure_tp1 = f"TP1 accessible (~{nb_bougies_est:.1f} bougies)"
    else:
      allure_tp1 = (
          f"TP1 lointain (~{nb_bougies_est:.0f} bougies — patience requise)"
      )

  ecart_entree_pct = abs(prix_v - entree_v) / max(prix_v, 1e-9) * 100.0
  zone_entree_stricte = ecart_entree_pct <= max(
      0.22, (atr_g / max(prix_v, 1e-9)) * 75.0
  )

  if invalidation_touchee or invalidation_proche:
    verdict_timing = "NE PAS ENTRER MAINTENANT — Zone fragile / Stop proche"
    bon_moment = False
  elif tp1_atteint:
    verdict_timing = (
        "TROP TARD POUR L'ENTRÉE INITIALE — TP1 atteint, surveille TP2/TP3"
        " ou un nouveau repli"
    )
    bon_moment = False
  elif not signal_confirme:
    verdict_timing = (
        "ATTENDRE CONFIRMATION STRICTE — Signal pas encore assez appuyé"
    )
    bon_moment = False
  elif zone_entree_stricte and ratio_tp1_stop >= 0.85:
    verdict_timing = (
        "BON MOMENT POUR ENTRER — Repli/zone stricte validée & TP1 cohérent"
        f" ({allure_tp1})"
    )
    bon_moment = True
  elif not zone_entree_stricte:
    sens_repli = "repli vers l'entrée" if est_hausse else "rebond vers l'entrée"
    verdict_timing = (
        f"ATTENDRE UN {sens_repli.upper()} PROPRE — Prix éloigné de"
        f" {formater_prix(entree_v)} ({allure_tp1})"
    )
    bon_moment = False
  else:
    verdict_timing = (
        "PRUDENCE SUR LA CIBLE TP1 — Distance TP1/Stop serrée ; surveille la"
        f" réaction ({allure_tp1})"
    )
    bon_moment = False

  return {
      "score_mvt": score_mvt,
      "etat_mvt": etat_mvt,
      "allure_tp1": allure_tp1,
      "verdict_timing": verdict_timing,
      "bon_moment": bon_moment,
  }


SEUIL_CAS_MIN = 20
HORIZON_REJEU = {
    "1m": 60,
    "5m": 48,
    "15m": 32,
    "1h": 24,
    "1d": 10,
}


def _probas_historiques_vides(intervalle: str, horizon: int) -> dict:
  return {
      "p_entree": None,
      "p_tp1": None,
      "p_tp2": None,
      "p_tp3": None,
      "p_stop": None,
      "n_cas": 0,
      "n_par_palier": {
          "entree": 0,
          "tp1": 0,
          "tp2": 0,
          "tp3": 0,
          "stop": 0,
      },
      "seuil_min": SEUIL_CAS_MIN,
      "fiable": False,
      "horizon": int(horizon),
      "intervalle": intervalle,
  }


def calculer_probabilites_paliers(
    symbole: str,
    intervalle: str,
    df_graph: pd.DataFrame,
    mult_stop: float = 1.0,
    mult_tp1: float = 1.0,
) -> dict:
  """Fréquences historiques mesurées par rejeu sur les bougies passées.

  Pour chaque bougie i (données jusqu'à i inclus uniquement) :
  - sens déduit d'une règle fixe et reproductible (EMA 9/21, RSI 14, bougie) ;
  - entrée, Stop, TP1, TP2, TP3 calculés à partir de l'ATR disponible en i ;
  - puis avancée bougie par bougie après i (horizon limité) pour voir si
    l'entrée est touchée, puis si le Stop ou TP1/TP2/TP3 est touché d'abord.
  Les pourcentages sont des cas favorables / nombre total de cas.
  Utilise les indicateurs intégrés (EMAIndicator, RSIIndicator,
  AverageTrueRange), sans la bibliothèque externe `ta`.
  """
  horizon = int(HORIZON_REJEU.get(intervalle, 24))
  if df_graph is None or len(df_graph) < 45:
    return _probas_historiques_vides(intervalle, horizon)

  cle_cache = f"{symbole}|{intervalle}|{len(df_graph)}"
  if "cache_frequences_histo" not in st.session_state:
    st.session_state.cache_frequences_histo = {}
  cache = st.session_state.cache_frequences_histo
  if cle_cache in cache:
    return cache[cle_cache]

  df_ref = df_graph[["Open", "High", "Low", "Close"]].dropna().copy()
  n = len(df_ref)
  if n < 45:
    res_vide = _probas_historiques_vides(intervalle, horizon)
    cache[cle_cache] = res_vide
    return res_vide

  opens = df_ref["Open"].to_numpy(dtype=float)
  highs = df_ref["High"].to_numpy(dtype=float)
  lows = df_ref["Low"].to_numpy(dtype=float)
  closes = df_ref["Close"].to_numpy(dtype=float)

  atr_s = AverageTrueRange(
      high=df_ref["High"],
      low=df_ref["Low"],
      close=df_ref["Close"],
      window=14,
  ).average_true_range()
  ema9_s = EMAIndicator(close=df_ref["Close"], window=9).ema_indicator()
  ema21_s = EMAIndicator(close=df_ref["Close"], window=21).ema_indicator()
  rsi_s = RSIIndicator(close=df_ref["Close"], window=14).rsi()

  atr_arr = atr_s.to_numpy(dtype=float)
  ema9 = ema9_s.to_numpy(dtype=float)
  ema21 = ema21_s.to_numpy(dtype=float)
  rsi = rsi_s.to_numpy(dtype=float)

  debut = 30
  n_cas = 0
  n_entree = 0
  n_tp1 = 0
  n_tp2 = 0
  n_tp3 = 0
  n_stop = 0

  for i in range(debut, n - 1):
    if not (
        np.isfinite(atr_arr[i])
        and np.isfinite(ema9[i])
        and np.isfinite(ema21[i])
        and np.isfinite(rsi[i])
    ):
      continue

    score_h = 0
    if ema9[i] > ema21[i]:
      score_h += 1
    if closes[i] > ema21[i]:
      score_h += 1
    if rsi[i] >= 50.0:
      score_h += 1
    if closes[i] > opens[i]:
      score_h += 1
    if score_h == 2:
      continue
    hausse = score_h >= 3

    atr_i = float(atr_arr[i])
    if atr_i <= 0:
      atr_i = float(closes[i]) * 0.01
    close_i = float(closes[i])

    # Entrée = léger repli par rapport au close de la bougie i (même esprit
    # que le plan : on attend un repli avant d'entrer).
    entree_i = (
        close_i - max(atr_i * 0.25, close_i * 0.001)
        if hausse
        else close_i + max(atr_i * 0.25, close_i * 0.001)
    )
    if entree_i <= 0:
      continue

    stop_dist = max(atr_i * float(mult_stop), entree_i * 0.0025)
    pas_tp1 = max(atr_i * 0.65 * float(mult_tp1), entree_i * 0.002)
    pas_suivant = max(atr_i * 0.65, entree_i * 0.002)

    if hausse:
      stop_i = entree_i - stop_dist
      tp1_i = entree_i + pas_tp1
      tp2_i = tp1_i + pas_suivant
      tp3_i = tp2_i + pas_suivant
    else:
      stop_i = entree_i + stop_dist
      tp1_i = entree_i - pas_tp1
      tp2_i = tp1_i - pas_suivant
      tp3_i = tp2_i - pas_suivant

    n_cas += 1
    entree_touchee = False
    tp1_ok = False
    tp2_ok = False
    tp3_ok = False
    stop_ok = False

    fin = min(n, i + 1 + horizon)
    for j in range(i + 1, fin):
      if not entree_touchee:
        if hausse:
          if lows[j] <= entree_i:
            entree_touchee = True
          else:
            continue
        else:
          if highs[j] >= entree_i:
            entree_touchee = True
          else:
            continue

      if hausse:
        # Stop testé en premier (hypothèse prudente si Stop et TP sur la même
        # bougie).
        if lows[j] <= stop_i:
          stop_ok = True
          break
        if highs[j] >= tp3_i:
          tp1_ok = True
          tp2_ok = True
          tp3_ok = True
          break
        if highs[j] >= tp1_i:
          tp1_ok = True
        if highs[j] >= tp2_i:
          tp2_ok = True
      else:
        if highs[j] >= stop_i:
          stop_ok = True
          break
        if lows[j] <= tp3_i:
          tp1_ok = True
          tp2_ok = True
          tp3_ok = True
          break
        if lows[j] <= tp1_i:
          tp1_ok = True
        if lows[j] <= tp2_i:
          tp2_ok = True

    if entree_touchee:
      n_entree += 1
    if tp1_ok:
      n_tp1 += 1
    if tp2_ok:
      n_tp2 += 1
    if tp3_ok:
      n_tp3 += 1
    if stop_ok:
      n_stop += 1

  # Ordre logique garanti : un TP ne peut pas être touché plus souvent que
  # le palier précédent. On borne les compteurs (aucun chiffre inventé) :
  # p_entree >= p_tp1 >= p_tp2 >= p_tp3.
  n_entree = min(n_entree, n_cas)
  n_tp1 = min(n_tp1, n_entree)
  n_tp2 = min(n_tp2, n_tp1)
  n_tp3 = min(n_tp3, n_tp2)
  n_stop = min(n_stop, n_cas)

  def _pct(val: int) -> float | None:
    if n_cas <= 0:
      return None
    return round((val / n_cas) * 100.0, 1)

  res = {
      "p_entree": _pct(n_entree),
      "p_tp1": _pct(n_tp1),
      "p_tp2": _pct(n_tp2),
      "p_tp3": _pct(n_tp3),
      "p_stop": _pct(n_stop),
      "n_cas": int(n_cas),
      "n_par_palier": {
          "entree": int(n_entree),
          "tp1": int(n_tp1),
          "tp2": int(n_tp2),
          "tp3": int(n_tp3),
          "stop": int(n_stop),
      },
      "seuil_min": SEUIL_CAS_MIN,
      "fiable": bool(n_cas >= SEUIL_CAS_MIN),
      "horizon": horizon,
      "intervalle": intervalle,
  }
  cache[cle_cache] = res
  return res


def formater_frequence(probas: dict, cle: str, libelle: str = "") -> str:
  """Texte honnête : pourcentage + nombre de cas, ou 'peu de cas' si n < 20."""
  n_cas = int(probas.get("n_cas", 0) or 0)
  seuil = int(probas.get("seuil_min", SEUIL_CAS_MIN))
  val = probas.get(cle)
  prefixe = f"{libelle} " if libelle else ""
  if n_cas <= 0:
    return f"{prefixe}—".strip()
  if n_cas < seuil or val is None:
    return f"{prefixe}peu de cas (n={n_cas})".strip()
  return f"{prefixe}{float(val):.0f}% (n={n_cas})".strip()


def mettre_a_jour_trade_virtuel(
    cle_plan: str,
    cle_mem: str,
    symbole: str,
    horizon_txt: str,
    est_hausse: bool,
    entree_v: float,
    stop_v: float,
    tp1_v: float,
    tp2_v: float,
    tp3_v: float,
    prix_v: float,
    haut_rapide: float,
    bas_rapide: float,
    offset_repere: float,
    figures_actives: list[str] | None = None,
    df_calc: pd.DataFrame | None = None,
) -> dict:
  aj = obtenir_ajustement_auto(cle_mem)
  tv = st.session_state.trades_virtuels.get(cle_plan)
  source_flux = (
      f"Repère XTB ({offset_repere:+.4f})"
      if offset_repere != 0.0
      else "Yahoo Finance (décalé auto)"
  )
  modifie = False

  if (
      tv is None
      or tv["statut"] in ("GAGNÉ (TP3)", "PERDU (STOP)")
      or (not tv["entree_touchee"] and tv["est_hausse"] != est_hausse)
  ):
    tv = {
        "id": f"{symbole}-{horizon_txt}-{heure_paris_maintenant()}",
        "symbole": symbole,
        "horizon": horizon_txt,
        "sens": "BUY" if est_hausse else "SELL",
        "est_hausse": est_hausse,
        "entree": entree_v,
        "stop": stop_v,
        "tp1": tp1_v,
        "tp2": tp2_v,
        "tp3": tp3_v,
        "offset_suivi": offset_repere,
        "source_flux": source_flux,
        "statut": "EN ATTENTE D'ENTRÉE",
        "entree_touchee": False,
        "tp1_ok": False,
        "tp2_ok": False,
        "tp3_ok": False,
        "figures_actives": list(figures_actives or []),
        "maj": heure_paris_maintenant(),
    }
    tv["t_ref"] = (
        df_calc.index[-1] if df_calc is not None and len(df_calc) else None
    )
    st.session_state.trades_virtuels[cle_plan] = tv

  if df_calc is not None and tv.get("t_ref") is not None:
    haut_rapide, bas_rapide = extremes_depuis(
        df_calc, tv["t_ref"], prix_v, tv
    )

  if abs(float(tv.get("offset_suivi", 0.0)) - offset_repere) > 1e-9:
    delta_off = offset_repere - float(tv.get("offset_suivi", 0.0))
    tv["entree"] += delta_off
    tv["stop"] += delta_off
    tv["tp1"] += delta_off
    tv["tp2"] += delta_off
    tv["tp3"] += delta_off
    tv["offset_suivi"] = offset_repere
    tv["source_flux"] = source_flux

  if not tv["entree_touchee"] and tv["est_hausse"] == est_hausse:
    tv["entree"] = entree_v
    tv["stop"] = stop_v
    tv["tp1"] = tp1_v
    tv["tp2"] = tp2_v
    tv["tp3"] = tp3_v

  sens_txt = "BUY" if tv["est_hausse"] else "SELL"
  if tv["est_hausse"]:
    entree_atteinte = prix_v <= tv["entree"] or bas_rapide <= tv["entree"]
    stop_atteint = prix_v <= tv["stop"] or bas_rapide <= tv["stop"]

    def tp_atteint(niveau: float) -> bool:
      return prix_v >= niveau or haut_rapide >= niveau
  else:
    entree_atteinte = prix_v >= tv["entree"] or haut_rapide >= tv["entree"]
    stop_atteint = prix_v >= tv["stop"] or haut_rapide >= tv["stop"]

    def tp_atteint(niveau: float) -> bool:
      return prix_v <= niveau or bas_rapide <= niveau

  if not tv["entree_touchee"] and entree_atteinte:
    tv["entree_touchee"] = True
    aj["entries_hits"] = int(aj.get("entries_hits", 0)) + 1
    tv["statut"] = "EN COURS (ENTRÉE TOUCHÉE)"
    modifie = True

  if tv["entree_touchee"]:
    if not tv["tp1_ok"] and tp_atteint(tv["tp1"]):
      tv["tp1_ok"] = True
      aj["tp1_hits"] = int(aj.get("tp1_hits", 0)) + 1
      modifie = True
    if not tv["tp2_ok"] and tp_atteint(tv["tp2"]):
      tv["tp2_ok"] = True
      aj["tp2_hits"] = int(aj.get("tp2_hits", 0)) + 1
      modifie = True
    if tp_atteint(tv["tp3"]):
      tv["tp3_ok"] = True
      aj["tp3_hits"] = int(aj.get("tp3_hits", 0)) + 1
      tv["statut"] = "GAGNÉ (TP3)"
      aj["wins"] = int(aj.get("wins", 0)) + 1
      aj["mult_stop_bonus"] = round(
          max(-0.15, float(aj.get("mult_stop_bonus", 0.0)) - 0.03), 3
      )
      aj["mult_tp1_bonus"] = round(
          min(0.20, float(aj.get("mult_tp1_bonus", 0.0)) + 0.02), 3
      )
      aj["seuil_confirmation_bonus"] = int(
          max(0, int(aj.get("seuil_confirmation_bonus", 0)) - 1)
      )
      aj["dernier_ajustement"] = (
          f"TP3 atteint ✓ → Stop resserré ({aj['mult_stop_bonus']:+.2f}),"
          f" TP1 ({aj['mult_tp1_bonus']:+.2f}) & filtre assoupli"
      )
      enregistrer_resultat_figures(aj, tv.get("figures_actives", []), True)
      ajouter_entree_journal({
          "Date": maintenant_paris().strftime("%d/%m/%Y"),
          "Heure": heure_paris_maintenant(),
          "Actif": symbole,
          "Flux": tv["source_flux"],
          "Sens": sens_txt,
          "Entrée": formater_prix(tv["entree"]),
          "Stop": formater_prix(tv["stop"]),
          "TP1/2/3": (
              f"{formater_prix(tv['tp1'])} / {formater_prix(tv['tp2'])} /"
              f" {formater_prix(tv['tp3'])}"
          ),
          "Résultat": "GAGNÉ TP3 ✓",
          "Ajustement": aj["dernier_ajustement"],
      })
      modifie = True
    elif stop_atteint:
      tv["statut"] = "PERDU (STOP)"
      aj["losses"] = int(aj.get("losses", 0)) + 1
      aj["mult_stop_bonus"] = round(
          min(0.60, float(aj.get("mult_stop_bonus", 0.0)) + 0.12), 3
      )
      aj["mult_tp1_bonus"] = round(
          max(-0.35, float(aj.get("mult_tp1_bonus", 0.0)) - 0.06), 3
      )
      aj["seuil_confirmation_bonus"] = int(
          min(3, int(aj.get("seuil_confirmation_bonus", 0)) + 1)
      )
      aj["marge_entree_bonus"] = round(
          min(0.45, float(aj.get("marge_entree_bonus", 0.0)) + 0.08), 3
      )
      aj["dernier_ajustement"] = (
          "Stop touché 🛑 → Entrée reculée, Stop élargi (+0.12), TP1"
          f" rapproché ({aj['mult_tp1_bonus']:+.2f}) & filtre durci"
          f" (+{aj['seuil_confirmation_bonus']})"
      )
      enregistrer_resultat_figures(aj, tv.get("figures_actives", []), False)
      ajouter_entree_journal({
          "Date": maintenant_paris().strftime("%d/%m/%Y"),
          "Heure": heure_paris_maintenant(),
          "Actif": symbole,
          "Flux": tv["source_flux"],
          "Sens": sens_txt,
          "Entrée": formater_prix(tv["entree"]),
          "Stop": formater_prix(tv["stop"]),
          "TP1/2/3": (
              f"{formater_prix(tv['tp1'])} / {formater_prix(tv['tp2'])} /"
              f" {formater_prix(tv['tp3'])}"
          ),
          "Résultat": "PERDU STOP 🛑",
          "Ajustement": aj["dernier_ajustement"],
      })
      modifie = True
    elif tv["tp2_ok"]:
      tv["statut"] = "EN COURS (TP2 ✓ → vise TP3)"
    elif tv["tp1_ok"]:
      tv["statut"] = "EN COURS (TP1 ✓ → vise TP2)"

  tv["maj"] = heure_paris_maintenant()
  if modifie:
    sauvegarder_memoire_disque()
  return {**tv, **aj}


def construire_autres_opportunites(
    prix_v: float,
    atr_g: float,
    spread_val: float,
    liq: dict,
    est_hausse_principal: bool,
    repli_info: dict,
) -> list[str]:
  opp = []
  pas_court = max(atr_g * 0.45, prix_v * 0.0015)

  opp.append(
      f"Jambe repli / descente suivie [{repli_info['priorite_repli']}] :"
      f" cible {formater_prix(repli_info['cible_repli'])} | Stop"
      f" {formater_prix(repli_info['stop_repli'])} | TP1"
      f" {formater_prix(repli_info['tp1_repli'])} → {repli_info['statut_repli']}"
  )

  if est_hausse_principal:
    cible_sell_court = max(0.0001, prix_v - pas_court)
    stop_sell_court = prix_v + pas_court * 0.9
    gain_court_pct = max(
        0.02,
        (abs(prix_v - cible_sell_court) - spread_val * 0.2)
        / max(prix_v, 1e-9)
        * 100.0,
    )
    opp.append(
        f"Petit SELL rapide (rebond/repli court) : entrée ~{formater_prix(prix_v)}"
        f" → TP1 court {formater_prix(cible_sell_court)} (~{gain_court_pct:.2f}%"
        f" mouvement, Stop {formater_prix(stop_sell_court)})"
    )
  else:
    cible_buy_court = prix_v + pas_court
    stop_buy_court = max(0.0001, prix_v - pas_court * 0.9)
    gain_court_pct = max(
        0.02,
        (abs(cible_buy_court - prix_v) - spread_val * 0.2)
        / max(prix_v, 1e-9)
        * 100.0,
    )
    opp.append(
        f"Petit BUY rapide (rebond court) : entrée ~{formater_prix(prix_v)} →"
        f" TP1 court {formater_prix(cible_buy_court)} (~{gain_court_pct:.2f}%"
        f" mouvement, Stop {formater_prix(stop_buy_court)})"
    )

  vwap_v = float(liq["vwap"])
  opp.append(
      f"Pivot VWAP ({formater_prix(vwap_v)}) : {liq['vwap_info']['note_vwap']}"
  )
  return opp[:3]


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
    "Actif affiché (auto: Or semaine / BTC week-end)",
    options=tickers,
    key="actif_affiche",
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
    "Bougies graphique ('à l'heure' / 5m)",
    options=[
        "1h (moyen)",
        "5m (scalp XTB)",
        "15m (rapide)",
        "1d (journalier)",
    ],
    index=0,
)
cfg = config_horizon[horizon_choix]
mode_scalp_5m = cfg["intervalle"] == "5m"

chiffres_choix = st.sidebar.selectbox(
    "Bougies chiffres (1m / 5m)",
    options=["1m (vérifié)", "5m (vérifié)"],
    index=0,
)
cfg_rapide = config_chiffres_rapides[chiffres_choix]

contexte_catalyseur = st.sidebar.selectbox(
    "Contexte marché (BTC / Or / Pétrole)",
    options=[
        "Neutre (lecture graphique pure)",
        "Impulsion / catalyseur favorable",
        "Pression / catalyseur défavorable",
        "Compression / figure fragile (prudence)",
    ],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.subheader("📸 Lecture de capture (XTB / TradingView)")
capture_graph = st.sidebar.file_uploader(
    "Dépose une image de graphique (optionnel)",
    type=["png", "jpg", "jpeg", "webp"],
    key="capture_graph_xtb",
)
info_capture = analyser_capture_locale(capture_graph)
if info_capture is not None:
  st.sidebar.image(
      capture_graph,
      caption=info_capture["resume"],
      use_container_width=True,
  )

df_rapide_apercu = charger_donnees(
    actif_cible, cfg_rapide["periode"], cfg_rapide["intervalle"], min_lignes=20
)
if df_rapide_apercu is None or df_rapide_apercu.empty:
  df_rapide_apercu = charger_donnees(actif_cible, "5d", "5m", min_lignes=20)

prix_brut_repere = (
    float(df_rapide_apercu["Close"].iloc[-1])
    if df_rapide_apercu is not None and not df_rapide_apercu.empty
    else 0.0
)
ecart_actuel = float(st.session_state.ecarts_reperes.get(actif_cible, 0.0))

cle_input_repere = f"repere_val_{actif_cible}"
cle_actif_repere = "repere_actif_courant"
if (
    st.session_state.get(cle_actif_repere) != actif_cible
    or cle_input_repere not in st.session_state
):
  st.session_state[cle_actif_repere] = actif_cible
  st.session_state[cle_input_repere] = float(
      round(prix_brut_repere + ecart_actuel, 4) if prix_brut_repere > 0 else 0.0
  )

mode_flux_repere = (
    f"Calé XTB ({ecart_actuel:+.4f})"
    if ecart_actuel != 0.0
    else "Yahoo Finance brut (décalé)"
)
st.sidebar.caption(
    f"Flux : {mode_flux_repere} | Brut : {formater_prix(prix_brut_repere)}"
)

prix_repere_saisi = st.sidebar.number_input(
    "Prix repère manuel (XTB — 0 = auto)",
    min_value=0.0,
    step=0.1 if prix_brut_repere >= 100 else 0.01,
    format="%.4f",
    key=cle_input_repere,
)

col_r1, col_r2 = st.sidebar.columns(2)
if col_r1.button("Caler repère"):
  if prix_repere_saisi > 0 and prix_brut_repere > 0:
    st.session_state.ecarts_reperes[actif_cible] = float(
        prix_repere_saisi - prix_brut_repere
    )
    for k in [
        k for k in st.session_state.plans_actifs if k.startswith(f"{actif_cible}|")
    ]:
      st.session_state.plans_actifs.pop(k, None)
    st.session_state.dernier_calcul_actif.pop(actif_cible, None)
    st.rerun()
if col_r2.button("Reset repère"):
  st.session_state.ecarts_reperes.pop(actif_cible, None)
  st.session_state[cle_input_repere] = float(
      round(prix_brut_repere, 4) if prix_brut_repere > 0 else 0.0
  )
  for k in [
      k for k in st.session_state.plans_actifs if k.startswith(f"{actif_cible}|")
  ]:
    st.session_state.plans_actifs.pop(k, None)
  st.session_state.dernier_calcul_actif.pop(actif_cible, None)
  st.rerun()

spread_points = st.sidebar.number_input(
    "Spread estimé (unités / points)",
    min_value=0.0,
    value=141.5 if categorie_actif(actif_cible) == "crypto" else 0.5,
    step=1.0 if categorie_actif(actif_cible) == "crypto" else 0.1,
    format="%.2f",
    key=f"spread_{actif_cible}",
)

afficher_zones_smc = st.sidebar.checkbox(
    "Afficher zones TradingView (OB / CRT / $$$ / Fib)", value=True
)
afficher_essais_graph = st.sidebar.checkbox(
    "Afficher les essais backtest sur le graphique", value=True
)
bloquer_si_ferme = st.sidebar.checkbox(
    "Alerter automatiquement quand le marché est fermé", value=True
)
filtre_rsi_tendance = st.sidebar.checkbox(
    "Exiger RSI (14) + Tendance alignés", value=False
)
verrou_3_bougies = st.sidebar.checkbox(
    "Suivi réactif sur structure & bougies actuelles", value=True
)
simuler_3_3 = st.sidebar.checkbox(
    "Test rapide : afficher 3/3 bougies validées", value=False
)

st.sidebar.header("2. Capital & Risque")
reservoir = st.sidebar.number_input(
    "Fonds disponibles (€)", min_value=1.0, value=48.36, step=1.0
)
risque_pct = st.sidebar.slider(
    "Risque / trade (%)", min_value=0.5, max_value=10.0, value=1.0, step=0.5
)
st.sidebar.caption(
    "Règle : ne jamais risquer plus que la perte prévue (1 % du capital ="
    " 20 € sur 2 000 €). Au-delà, la taille est plafonnée automatiquement."
)

st.sidebar.header("3. Flux direct & Zoom")
vitesse_sec = st.sidebar.selectbox(
    "Vitesse des chiffres (direct)",
    options=[2.0, 5.0, 10.0, 0.0],
    format_func=lambda x: (
        "Pause manuelle (zoom libre)"
        if x == 0.0
        else f"Chiffres direct : toutes les {x:g} sec"
    ),
    index=0,
)

col_z1, col_z2 = st.sidebar.columns(2)
if col_z1.button("🔍 Figer graphique"):
  st.session_state.zoom_pause_active = not st.session_state.zoom_pause_active
  st.rerun()
if col_z2.button("Actualiser"):
  st.cache_data.clear()
  st.session_state.backtest_cache.clear()
  st.session_state.dernier_calcul_actif.clear()
  st.session_state.setdefault("cache_frequences_histo", {}).clear()
  st.session_state.setdefault("cache_tick_rapide", {}).clear()
  st.rerun()


def analyser_journee_1d(symbole: str, offset_repere: float) -> dict:
  df_1d = charger_donnees(symbole, "1y", "1d", min_lignes=25)
  if df_1d is None or df_1d.empty:
    return {
        "dispo": False,
        "biais_jour": None,
        "sens_txt": "Journée non disponible",
        "structure": "—",
        "phase": "—",
        "evenement": "—",
    }

  df_j = df_1d.copy()
  if offset_repere != 0.0:
    for col in ("Open", "High", "Low", "Close"):
      if col in df_j.columns:
        df_j[col] = df_j[col] + offset_repere

  prix_j = float(df_j["Close"].iloc[-1])
  atr_j_s = AverageTrueRange(
      high=df_j["High"],
      low=df_j["Low"],
      close=df_j["Close"],
      window=min(14, len(df_j)),
  ).average_true_range()
  atr_j = (
      float(atr_j_s.iloc[-1])
      if pd.notna(atr_j_s.iloc[-1]) and atr_j_s.iloc[-1] > 0
      else prix_j * 0.02
  )

  smc_j = analyser_structure_smc(df_j, atr_j, prix_j)
  biais_j = smc_j["biais_structure"]
  if biais_j is True:
    sens_txt = "HAUSSIER (direction probable : vers le haut / BSL)"
  elif biais_j is False:
    sens_txt = "BAISSIER (direction probable : vers le bas / SSL)"
  else:
    sens_txt = "RANGE / NEUTRE (attendre sortie de bornes)"

  return {
      "dispo": True,
      "biais_jour": biais_j,
      "sens_txt": sens_txt,
      "structure": smc_j["structure_label"],
      "phase": smc_j["phase_cycle"],
      "evenement": smc_j["evenement_smc"],
  }


def calculer_actif_auto(
    symbole: str, spread_val: float, contexte_txt: str, mode_journee: str
) -> dict | None:
  df_graph = charger_donnees(
      symbole, cfg["periode"], cfg["intervalle"], min_lignes=20
  )
  if df_graph is None or df_graph.empty:
    return None

  df_calc = charger_donnees(
      symbole,
      cfg_rapide["periode"],
      cfg_rapide["intervalle"],
      min_lignes=20,
  )
  source_chiffres_txt = cfg_rapide["intervalle"]
  if df_calc is None or df_calc.empty:
    df_calc = charger_donnees(symbole, "5d", "5m", min_lignes=20)
    source_chiffres_txt = "5m"
  if df_calc is None or df_calc.empty:
    df_calc = df_graph
    source_chiffres_txt = cfg["intervalle"]

  offset_repere = float(st.session_state.ecarts_reperes.get(symbole, 0.0))
  journee_info = analyser_journee_1d(symbole, offset_repere)

  df_graph_out = df_graph.copy()
  df_calc_out = df_calc.copy()
  if offset_repere != 0.0:
    for col in ("Open", "High", "Low", "Close"):
      if col in df_graph_out.columns:
        df_graph_out[col] = df_graph_out[col] + offset_repere
      if col in df_calc_out.columns:
        df_calc_out[col] = df_calc_out[col] + offset_repere

  close_g = df_graph_out["Close"]
  high_g = df_graph_out["High"]
  low_g = df_graph_out["Low"]

  df_graph_out["EMA_21"] = EMAIndicator(
      close=close_g, window=min(21, len(df_graph_out))
  ).ema_indicator()
  df_graph_out["EMA_50"] = EMAIndicator(
      close=close_g, window=min(50, len(df_graph_out))
  ).ema_indicator()
  df_graph_out["RSI_14"] = RSIIndicator(
      close=close_g, window=min(14, len(df_graph_out))
  ).rsi()
  df_graph_out["VWAP"] = calculer_vwap_serie(df_graph_out, fenetre=24)

  atr_g_s = AverageTrueRange(
      high=high_g,
      low=low_g,
      close=close_g,
      window=min(14, len(df_graph_out)),
  ).average_true_range()

  prix_v = float(df_calc_out["Close"].iloc[-1])
  prix_g = float(close_g.iloc[-1])
  prix_brut_v = prix_v - offset_repere
  atr_g = (
      float(atr_g_s.iloc[-1])
      if pd.notna(atr_g_s.iloc[-1]) and atr_g_s.iloc[-1] > 0
      else prix_g * 0.012
  )

  # Ancrage horaire (1h) pour éviter les micro-TP1 collés au bruit 1m/5m
  df_1h_ref = charger_donnees(symbole, "1mo", "1h", min_lignes=20)
  if df_1h_ref is not None and not df_1h_ref.empty:
    df_1h_out = df_1h_ref.copy()
    if offset_repere != 0.0:
      for col in ("Open", "High", "Low", "Close"):
        if col in df_1h_out.columns:
          df_1h_out[col] = df_1h_out[col] + offset_repere
    atr_1h_s = AverageTrueRange(
        high=df_1h_out["High"],
        low=df_1h_out["Low"],
        close=df_1h_out["Close"],
        window=min(14, len(df_1h_out)),
    ).average_true_range()
    atr_1h = (
        float(atr_1h_s.iloc[-1])
        if pd.notna(atr_1h_s.iloc[-1]) and atr_1h_s.iloc[-1] > 0
        else atr_g
    )
    liq_1h = calculer_liquidite_et_structure(
        df_1h_out, float(df_1h_out["Close"].iloc[-1]), atr_1h
    )
  else:
    atr_1h = atr_g
    liq_1h = None

  visuel_info = estimer_biais_visuel_graphique(df_graph_out, atr_1h)

  cle_prix_brut = f"prix_brut_{symbole}"
  cle_maj_prix = f"maj_prix_{symbole}"
  prix_brut_prec = st.session_state.get(cle_prix_brut)
  if prix_brut_prec is None or abs(prix_brut_v - float(prix_brut_prec)) > 1e-9:
    st.session_state[cle_prix_brut] = prix_brut_v
    st.session_state[cle_maj_prix] = heure_paris_maintenant()
  dernier_chgt_brut = st.session_state.get(
      cle_maj_prix, heure_paris_maintenant()
  )

  cle_mem = f"{symbole}|{cfg['intervalle']}"
  offset_bucket = round(offset_repere, 2)
  cle_plan = f"{symbole}|{cfg['intervalle']}|xtb:{offset_bucket}"

  aj_auto = obtenir_ajustement_auto(cle_mem)
  bt_info = executer_essais_historiques(cle_mem, df_graph_out, cfg["mult_stop"])

  plan_existant = st.session_state.plans_actifs.get(cle_plan)
  sens_prec = (
      bool(plan_existant["est_hausse"]) if plan_existant is not None else None
  )

  liq = calculer_liquidite_et_structure(
      df_graph_out, prix_g, atr_g, sens_precedent=sens_prec
  )
  if liq_1h is None:
    liq_1h = liq

  hausse_b, bougies_validees, trois_validees = evaluer_3_bougies_persistant(
      df_graph_out,
      liq["sens_brut"],
      liq["retournement_rapide"],
      liq["ema_9"],
      liq["ema_21"],
      liq["rsi_act"],
      filtre_rsi_tendance,
      verrou_3_bougies,
      simuler_3_3,
  )

  biais_j = journee_info["biais_jour"]
  aligne_journee = (
      True if biais_j is None else (bool(biais_j) == bool(hausse_b))
  )

  if mode_journee.startswith("Option A") and biais_j is not None:
    if (
        not aligne_journee
        and not liq["retournement_rapide"]
        and not trois_validees
    ):
      hausse_b = bool(biais_j)
      aligne_journee = True

  if aligne_journee and biais_j is not None:
    alignement_txt = "ALIGNÉ AVEC LA JOURNÉE (1d)"
  elif biais_j is None:
    alignement_txt = "JOURNÉE EN RANGE / NEUTRE"
  else:
    alignement_txt = "À CONTRE-SENS DE LA JOURNÉE (1d — prudence)"

  bsl = sorted(liq["bsl"])
  ssl = sorted(liq["ssl"], reverse=True)
  mult_stop_effectif = max(
      0.5, cfg["mult_stop"] + float(aj_auto["mult_stop_bonus"])
  )
  dist_s = max(atr_g * mult_stop_effectif, prix_v * 0.0025)
  pas_secours = max(atr_g * (0.65 if mode_scalp_5m else 0.85), prix_v * 0.003)

  tp1_atteint_plan = False
  tp2_atteint_plan = False
  tp3_franchi_plan = False
  stop_touche_plan = False
  recalibre_apres_stop = False
  note_paliers = (
      f"Plan fluide XTB {cfg['intervalle']} (ancré 1h + garde-fou spread)"
  )

  haut_rapide = float(df_calc_out["High"].iloc[-3:].max())
  bas_rapide = float(df_calc_out["Low"].iloc[-3:].min())

  entree_calc, etat_entree_txt, tp1_bougie_calc = calculer_entree_et_tp1_bougie(
      hausse_b,
      prix_v,
      atr_g,
      spread_val,
      liq,
      dist_s,
      df_calc_out,
      marge_bonus=float(aj_auto["marge_entree_bonus"]),
      mode_scalp_5m=mode_scalp_5m,
  )

  # Moyenne pondérée TP1 avec l'ancrage 1h + garde-fou anti-micro-TP1
  gain_min_u = max(
      spread_val * 2.2,
      atr_g * (0.65 if mode_scalp_5m else 0.50),
      atr_1h * 0.22,
      prix_v * 0.0018,
  )
  if hausse_b:
    cibles_h = [
        x for x in liq_1h["bsl"] if float(x) > entree_calc + gain_min_u * 0.6
    ]
    tp1_h = min(cibles_h) if cibles_h else entree_calc + atr_1h * 0.55
    poids_court = 0.50 if mode_scalp_5m else 0.70
    tp1_moy = poids_court * tp1_bougie_calc + (1.0 - poids_court) * tp1_h
    tp1_bougie_calc = max(tp1_moy, entree_calc + gain_min_u)
  else:
    cibles_b = [
        x for x in liq_1h["ssl"] if float(x) < entree_calc - gain_min_u * 0.6
    ]
    tp1_h = (
        max(cibles_b) if cibles_b else max(0.0001, entree_calc - atr_1h * 0.55)
    )
    poids_court = 0.50 if mode_scalp_5m else 0.70
    tp1_moy = poids_court * tp1_bougie_calc + (1.0 - poids_court) * tp1_h
    tp1_bougie_calc = max(0.0001, min(tp1_moy, entree_calc - gain_min_u))

  mult_tp1_effectif = float(
      np.clip(1.0 + float(aj_auto.get("mult_tp1_bonus", 0.0)), 0.55, 1.35)
  )
  tp1_bougie_calc = (
      entree_calc + (tp1_bougie_calc - entree_calc) * mult_tp1_effectif
  )

  if plan_existant is not None:
    est_h_prev = bool(plan_existant["est_hausse"])
    if est_h_prev:
      tp1_atteint_plan = (
          prix_v >= plan_existant["tp1"] or haut_rapide >= plan_existant["tp1"]
      )
      tp2_atteint_plan = (
          prix_v >= plan_existant["tp2"] or haut_rapide >= plan_existant["tp2"]
      )
      tp3_franchi_plan = (
          prix_v >= plan_existant["tp3"] or haut_rapide >= plan_existant["tp3"]
      )
      stop_touche_plan = (
          prix_v <= plan_existant["stop"] or bas_rapide <= plan_existant["stop"]
      )
    else:
      tp1_atteint_plan = (
          prix_v <= plan_existant["tp1"] or bas_rapide <= plan_existant["tp1"]
      )
      tp2_atteint_plan = (
          prix_v <= plan_existant["tp2"] or bas_rapide <= plan_existant["tp2"]
      )
      tp3_franchi_plan = (
          prix_v <= plan_existant["tp3"] or bas_rapide <= plan_existant["tp3"]
      )
      stop_touche_plan = (
          prix_v >= plan_existant["stop"] or haut_rapide >= plan_existant["stop"]
      )

    retour_dans_sens_prevu = (
        stop_touche_plan
        and est_h_prev == hausse_b
        and (
            (est_h_prev and prix_v > plan_existant["stop"])
            or ((not est_h_prev) and prix_v < plan_existant["stop"])
        )
    )

    if retour_dans_sens_prevu:
      recalibre_apres_stop = True
      hausse_b = est_h_prev
      entree_v = entree_calc
      if hausse_b:
        base_bas = min(liq["plus_bas_8"], plan_existant["stop"])
        stop_v = max(
            0.0001, base_bas - max(atr_g * 0.55, pas_secours * 0.4)
        )
        tp1_v = max(tp1_bougie_calc, entree_v + pas_secours * 0.55)
        tp2_v = max(tp1_v + pas_secours * 0.65, bsl[1])
        tp3_v = max(tp2_v + pas_secours * 0.65, bsl[2])
        lim_v = tp1_v
        direction_txt = "SCÉNARIO BUY RECALIBRÉ (APRÈS STOP) → ACHETER"
      else:
        base_haut = max(liq["plus_haut_8"], plan_existant["stop"])
        stop_v = base_haut + max(atr_g * 0.55, pas_secours * 0.4)
        tp1_v = max(0.0001, min(tp1_bougie_calc, entree_v - pas_secours * 0.55))
        tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.65, ssl[1]))
        tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.65, ssl[2]))
        lim_v = tp1_v
        direction_txt = "SCÉNARIO SELL RECALIBRÉ (APRÈS STOP) → VENDRE"
      note_paliers = (
          "Stop touché puis retour dans le sens prévu → Stop élargi & TP1-TP3"
          " recalibrés"
      )
    elif not tp3_franchi_plan and est_h_prev == hausse_b:
      entree_v = entree_calc
      tp1_v = tp1_bougie_calc if not tp1_atteint_plan else plan_existant["tp1"]
      lim_v = tp1_v
      if hausse_b:
        stop_v = (
            max(plan_existant["stop"], entree_v - dist_s * 0.85)
            if tp1_atteint_plan
            else plan_existant["stop"]
        )
      else:
        stop_v = (
            min(plan_existant["stop"], entree_v + dist_s * 0.85)
            if tp1_atteint_plan
            else plan_existant["stop"]
        )
      direction_txt = plan_existant["direction"]

      if tp1_atteint_plan:
        facteur_allure = 0.65 if liq["ralentissement"] else 1.15
        if hausse_b:
          tp2_v = max(
              tp1_v + pas_secours * 0.5 * facteur_allure,
              bsl[1]
              if len(bsl) > 1
              else tp1_v + pas_secours * facteur_allure,
          )
          tp3_v = max(
              tp2_v + pas_secours * 0.5 * facteur_allure,
              bsl[2]
              if len(bsl) > 2
              else tp2_v + pas_secours * facteur_allure,
          )
        else:
          tp2_v = max(
              0.0001,
              min(
                  tp1_v - pas_secours * 0.5 * facteur_allure,
                  ssl[1]
                  if len(ssl) > 1
                  else tp1_v - pas_secours * facteur_allure,
              ),
          )
          tp3_v = max(
              0.0001,
              min(
                  tp2_v - pas_secours * 0.5 * facteur_allure,
                  ssl[2]
                  if len(ssl) > 2
                  else tp2_v - pas_secours * facteur_allure,
              ),
          )
        note_paliers = (
            "TP1 validé ✓ → mouvement ralenti : TP2/TP3 rapprochés"
            if liq["ralentissement"]
            else "TP1 validé ✓ → poussée active : TP2/TP3 étendus"
        )
      else:
        if hausse_b:
          tp2_v = max(tp1_v + pas_secours * 0.65, bsl[1])
          tp3_v = max(tp2_v + pas_secours * 0.65, bsl[2])
        else:
          tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.65, ssl[1]))
          tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.65, ssl[2]))
    else:
      entree_v = entree_calc
      if hausse_b:
        tp1_v = tp1_bougie_calc
        tp2_v = max(tp1_v + pas_secours * 0.65, bsl[1])
        tp3_v = max(tp2_v + pas_secours * 0.65, bsl[2])
        lim_v = tp1_v
        stop_v = max(0.0001, entree_v - dist_s)
        direction_txt = "SCÉNARIO BUY (HAUSSE) → ACHETER"
      else:
        tp1_v = tp1_bougie_calc
        tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.65, ssl[1]))
        tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.65, ssl[2]))
        lim_v = tp1_v
        stop_v = entree_v + dist_s
        direction_txt = "SCÉNARIO SELL (BAISSE) → VENDRE"
  else:
    entree_v = entree_calc
    if hausse_b:
      tp1_v = tp1_bougie_calc
      tp2_v = max(tp1_v + pas_secours * 0.65, bsl[1])
      tp3_v = max(tp2_v + pas_secours * 0.65, bsl[2])
      lim_v = tp1_v
      stop_v = max(0.0001, entree_v - dist_s)
      direction_txt = "SCÉNARIO BUY (HAUSSE) → ACHETER"
    else:
      tp1_v = tp1_bougie_calc
      tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.65, ssl[1]))
      tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.65, ssl[2]))
      lim_v = tp1_v
      stop_v = entree_v + dist_s
      direction_txt = "SCÉNARIO SELL (BAISSE) → VENDRE"

  figures_info = detecter_figures_reversement(
      df_graph_out, atr_g, prix_g, aj_auto.get("figures_stats")
  )
  stop_v, note_figure_stop = ajuster_stop_selon_figures(
      hausse_b, entree_v, stop_v, dist_s, atr_g, prix_v, figures_info
  )
  if note_figure_stop:
    note_paliers = f"{note_paliers} | {note_figure_stop}"

  etat_niveaux_txt = (
      f"TP1: {'✓' if tp1_atteint_plan else '⏳'} | "
      f"TP2: {'✓' if tp2_atteint_plan else '⏳'} | "
      f"TP3: {'✓' if tp3_franchi_plan else '⏳'} | "
      f"Stop: {'⚠️ touché (recalibré)' if recalibre_apres_stop else ('🛑 touché' if stop_touche_plan else '✓ intact')}"
  )

  st.session_state.plans_actifs[cle_plan] = {
      "est_hausse": hausse_b,
      "entree": entree_v,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "limite": lim_v,
      "stop": stop_v,
      "direction": direction_txt,
  }

  suivi_virtuel = mettre_a_jour_trade_virtuel(
      cle_plan=cle_plan,
      cle_mem=cle_mem,
      symbole=symbole,
      horizon_txt=cfg["intervalle"],
      est_hausse=hausse_b,
      entree_v=entree_v,
      stop_v=stop_v,
      tp1_v=tp1_v,
      tp2_v=tp2_v,
      tp3_v=tp3_v,
      prix_v=prix_v,
      haut_rapide=haut_rapide,
      bas_rapide=bas_rapide,
      offset_repere=offset_repere,
      figures_actives=(
          figures_info["noms_haussiers"]
          if hausse_b
          else figures_info["noms_baissiers"]
      ),
      df_calc=df_calc_out,
  )

  repli_info = evaluer_et_suivre_repli(
      cle_plan=cle_plan,
      cle_mem=cle_mem,
      symbole=symbole,
      est_hausse=hausse_b,
      prix_v=prix_v,
      haut_rapide=haut_rapide,
      bas_rapide=bas_rapide,
      stop_v=stop_v,
      tp1_v=tp1_v,
      atr_g=atr_g,
      liq=liq,
      df_calc=df_calc_out,
      aj=aj_auto,
  )

  base_score = liq["score_hausse"] if hausse_b else liq["score_baisse"]
  probas = calculer_probabilites_paliers(
      symbole=symbole,
      intervalle=cfg["intervalle"],
      df_graph=df_graph_out,
      mult_stop=cfg["mult_stop"],
      mult_tp1=float(mult_tp1_effectif),
  )

  seuil_conf_requis = 4 + int(
      suivi_virtuel.get("seuil_confirmation_bonus", 0)
  )
  deux_facteurs_ok = (
      (hausse_b and liq["score_hausse"] >= seuil_conf_requis)
      or ((not hausse_b) and liq["score_baisse"] >= seuil_conf_requis)
  ) and (not liq["compression_active"])
  signal_confirme = bool(
      trois_validees
      or (
          liq["retournement_rapide"]
          and int(suivi_virtuel.get("seuil_confirmation_bonus", 0)) <= 1
      )
      or deux_facteurs_ok
  )
  statut_confirmation = (
      "SIGNAL CONFIRMÉ (2+ FACTEURS)"
      if signal_confirme
      else "À SURVEILLER (CONFIRMATION)"
  )

  marge_alerte = max(atr_g * 0.25, prix_v * 0.0015)

  freq_entree = formater_frequence(probas, "p_entree")
  freq_tp1 = formater_frequence(probas, "p_tp1")
  freq_tp2 = formater_frequence(probas, "p_tp2")
  freq_tp3 = formater_frequence(probas, "p_tp3")
  freq_stop = formater_frequence(probas, "p_stop")

  if hausse_b:
    invalidation_touchee = (prix_v <= stop_v) and not recalibre_apres_stop
    invalidation_proche = (not invalidation_touchee) and (
        prix_v <= stop_v + marge_alerte
        or "fragile" in contexte_txt.lower()
        or "défavorable" in contexte_txt.lower()
    )
    scenario_favori = (
        f"[{statut_confirmation} | {alignement_txt}] HAUSSE (BUY) — Entrée"
        f" idéale {formater_prix(entree_v)} (fréquence historique {freq_entree})"
        f" → TP1 {formater_prix(tp1_v)} (fréquence historique {freq_tp1}) → TP2"
        f" {formater_prix(tp2_v)} (fréquence historique {freq_tp2}) → TP3"
        f" {formater_prix(tp3_v)} (fréquence historique {freq_tp3}) | Fréquence"
        f" historique Stop : {freq_stop}"
    )
    scenarios = [
        (
            "Scénario 1 (Entrée basse & BUY) : viser l'entrée idéale autour"
            f" de {formater_prix(entree_v)} (fréquence historique {freq_entree})"
            f" puis TP1 {formater_prix(tp1_v)} (fréquence historique {freq_tp1})"
            f" → TP2 {formater_prix(tp2_v)} (fréquence historique {freq_tp2})"
            f" → TP3 {formater_prix(tp3_v)} (fréquence historique {freq_tp3})."
        ),
        (
            "Scénario 2 (BOS / CHoCH & OB) : surveiller"
            f" {liq['evenement_smc']}, la zone OB/FVG et le VWAP"
            f" ({formater_prix(liq['vwap'])})."
        ),
        (
            "Scénario 3 (Invalidation BUY) : passage sous"
            f" {formater_prix(stop_v)} (fréquence historique Stop {freq_stop})"
            " → scénario BUY annulé."
        ),
    ]
  else:
    invalidation_touchee = (prix_v >= stop_v) and not recalibre_apres_stop
    invalidation_proche = (not invalidation_touchee) and (
        prix_v >= stop_v - marge_alerte
        or "fragile" in contexte_txt.lower()
        or "défavorable" in contexte_txt.lower()
    )
    scenario_favori = (
        f"[{statut_confirmation} | {alignement_txt}] BAISSE (SELL) — Entrée"
        f" idéale {formater_prix(entree_v)} (fréquence historique {freq_entree})"
        f" → TP1 {formater_prix(tp1_v)} (fréquence historique {freq_tp1}) → TP2"
        f" {formater_prix(tp2_v)} (fréquence historique {freq_tp2}) → TP3"
        f" {formater_prix(tp3_v)} (fréquence historique {freq_tp3}) | Fréquence"
        f" historique Stop : {freq_stop}"
    )
    scenarios = [
        (
            "Scénario 1 (Entrée haute & SELL) : viser l'entrée idéale autour"
            f" de {formater_prix(entree_v)} (fréquence historique {freq_entree})"
            f" puis TP1 {formater_prix(tp1_v)} (fréquence historique {freq_tp1})"
            f" → TP2 {formater_prix(tp2_v)} (fréquence historique {freq_tp2})"
            f" → TP3 {formater_prix(tp3_v)} (fréquence historique {freq_tp3})."
        ),
        (
            "Scénario 2 (BOS / CHoCH & OB) : surveiller"
            f" {liq['evenement_smc']}, la zone Supply/FVG et le VWAP"
            f" ({formater_prix(liq['vwap'])})."
        ),
        (
            "Scénario 3 (Invalidation SELL) : reprise au-dessus de"
            f" {formater_prix(stop_v)} (fréquence historique Stop {freq_stop})"
            " → scénario SELL annulé."
        ),
    ]

  if recalibre_apres_stop:
    invalidation_txt = (
        "RECALIBRÉ APRÈS STOP — Stop précédent touché mais marché reparti"
        f" dans le bon sens : nouveau Stop {formater_prix(stop_v)} & TP1"
        f" {formater_prix(tp1_v)}."
    )
  elif invalidation_touchee:
    invalidation_txt = (
        "SCÉNARIO ANNULÉ — Stop / Invalidation franchi(e) à"
        f" {formater_prix(stop_v)} : ne plus suivre ce sens."
    )
  elif invalidation_proche:
    invalidation_txt = (
        "PRUDENCE — NE PAS ENTRER TOUT DE SUITE : zone fragile ou proche de"
        f" l'invalidation ({formater_prix(stop_v)})."
    )
  else:
    invalidation_txt = (
        f"SCÉNARIO VALIDE — Stop / Invalidation à {formater_prix(stop_v)}"
        f" (fréquence historique Stop {freq_stop}) pas encore touché(e)."
    )

  date_jour_txt = maintenant_paris().strftime("%d/%m/%Y")
  risque_v = reservoir * (risque_pct / 100.0)
  stops_du_jour = compter_stops_du_jour(
      st.session_state.journal_virtuel, date_jour_txt
  )
  regles_info = evaluer_regles_avant_trade(
      est_hausse=hausse_b,
      prix_v=prix_v,
      entree_v=entree_v,
      stop_v=stop_v,
      atr_g=atr_g,
      df_graph=df_graph_out,
      figures_info=figures_info,
      signal_confirme=signal_confirme,
      invalidation_touchee=invalidation_touchee,
      invalidation_proche=invalidation_proche,
      tp1_atteint=tp1_atteint_plan,
      risque_eur=risque_v,
      reservoir=reservoir,
      risque_pct=risque_pct,
      stops_du_jour=stops_du_jour,
  )

  timing_info = evaluer_mouvement_et_timing(
      df_calc=df_calc_out,
      prix_v=prix_v,
      entree_v=entree_v,
      stop_v=stop_v,
      tp1_v=tp1_v,
      atr_g=atr_g,
      est_hausse=hausse_b,
      compression_active=liq["compression_active"],
      signal_confirme=signal_confirme,
      invalidation_touchee=invalidation_touchee,
      invalidation_proche=invalidation_proche,
      tp1_atteint=tp1_atteint_plan,
  )
  if not regles_info["trade_autorise"]:
    timing_info["bon_moment"] = False
    timing_info["verdict_timing"] = (
        "PAS DE TRADE — " + regles_info["raison_blocage"]
    )

  autres_opp = construire_autres_opportunites(
      prix_v=prix_v,
      atr_g=atr_g,
      spread_val=spread_val,
      liq=liq,
      est_hausse_principal=hausse_b,
      repli_info=repli_info,
  )

  risque_u = max(abs(entree_v - stop_v), 1e-9)
  risque_effectif = risque_v * float(regles_info["facteur_taille"])
  qte_v = (
      (risque_effectif / risque_u) if regles_info["trade_autorise"] else 0.0
  )
  gain_net_u = max(0.0, abs(lim_v - entree_v) - spread_val)
  gain_v = (
      risque_effectif * (gain_net_u / risque_u)
      if regles_info["trade_autorise"]
      else 0.0
  )

  return {
      "df": df_graph_out,
      "df_calc": df_calc_out,
      "source_chiffres_txt": source_chiffres_txt,
      "journee_info": journee_info,
      "alignement_txt": alignement_txt,
      "prix": prix_v,
      "dernier_chgt_brut": dernier_chgt_brut,
      "offset_repere": offset_repere,
      "spread_val": spread_val,
      "contexte_txt": contexte_txt,
      "heure_bougie": pd.Timestamp(df_calc_out.index[-1]).strftime("%d/%m %H:%M"),
      "entree": entree_v,
      "etat_entree_txt": etat_entree_txt,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "limite": lim_v,
      "stop": stop_v,
      "qte": qte_v,
      "risque_eur": risque_v,
      "risque_effectif_eur": risque_effectif,
      "perte_prevue_eur": regles_info["perte_prevue_eur"],
      "trade_autorise": regles_info["trade_autorise"],
      "raison_blocage": regles_info["raison_blocage"],
      "figures_info": figures_info,
      "regles_info": regles_info,
      "stops_du_jour": stops_du_jour,
      "gain_eur": gain_v,
      "est_hausse": hausse_b,
      "direction": direction_txt,
      "signal_confirme": signal_confirme,
      "statut_confirmation": statut_confirmation,
      "invalidation": invalidation_txt,
      "invalidation_touchee": invalidation_touchee,
      "invalidation_proche": invalidation_proche,
      "tp1_atteint": tp1_atteint_plan,
      "tp2_atteint": tp2_atteint_plan,
      "tp3_franchi": tp3_franchi_plan,
      "recalibre_apres_stop": recalibre_apres_stop,
      "etat_niveaux_txt": etat_niveaux_txt,
      "note_paliers": note_paliers,
      "bougies_validees": bougies_validees,
      "trois_validees": trois_validees,
      "scenario_favori": scenario_favori,
      "scenarios": scenarios,
      "liq": liq,
      "visuel_info": visuel_info,
      "suivi_virtuel": suivi_virtuel,
      "repli_info": repli_info,
      "probas": probas,
      "timing_info": timing_info,
      "bt_info": bt_info,
      "autres_opp": autres_opp,
  }


def mettre_a_jour_tous_actifs_en_arriere_plan() -> dict[str, dict]:
  actifs_prioritaires = []
  for sym in [actif_cible, "GC=F", "BTC-USD"]:
    if sym not in actifs_prioritaires:
      actifs_prioritaires.append(sym)

  resultats = {}
  for sym in actifs_prioritaires:
    sp_sym = float(
        st.session_state.get(
            f"spread_{sym}",
            141.5 if categorie_actif(sym) == "crypto" else 0.5,
        )
    )
    calc_sym = calculer_actif_auto(
        sym, sp_sym, contexte_catalyseur, mode_lecture_journee
    )
    if calc_sym is None:
      calc_sym = st.session_state.dernier_calcul_actif.get(sym)
    if calc_sym is not None:
      st.session_state.dernier_calcul_actif[sym] = calc_sym
      resultats[sym] = calc_sym
  return resultats


def afficher_chiffres_live() -> dict:
  tous_calculs = mettre_a_jour_tous_actifs_en_arriere_plan()
  cible_courante = tous_calculs.get(actif_cible)
  if cible_courante is None:
    st.error(f"Impossible de charger les bougies pour {actif_cible}.")
    st.stop()

  dt_actuel = maintenant_paris()
  marche_info = statut_marche_actif(actif_cible, dt_actuel)
  est_ouvert = bool(marche_info["ouvert"])
  p_actif = profil_actif(actif_cible)
  j_info = cible_courante["journee_info"]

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
  sv = cible_courante["suivi_virtuel"]
  ri = cible_courante["repli_info"]
  probas = cible_courante["probas"]
  t_info = cible_courante["timing_info"]
  bt_info = cible_courante["bt_info"]
  rsi_valeur = (
      float(liq_info["rsi_act"]) if pd.notna(liq_info["rsi_act"]) else 50.0
  )
  heure_exacte = heure_paris_maintenant()
  dernier_chgt_brut = cible_courante["dernier_chgt_brut"]
  offset_act = cible_courante["offset_repere"]

  etat_flux_txt = (
      "GRAPHIQUE FIGÉ (ZOOM LIBRE)"
      if st.session_state.zoom_pause_active
      else (
          f"CHIFFRES {vitesse_sec:g}s / SENS ALIGNÉ {cfg['intervalle']}"
          if vitesse_sec > 0
          else "PAUSE MANUELLE"
      )
  )

  if rsi_valeur >= 70:
    zone_rsi_texte = f"Surachat ({rsi_valeur:.1f})"
  elif rsi_valeur <= 30:
    zone_rsi_texte = f"Survente ({rsi_valeur:.1f})"
  else:
    zone_rsi_texte = f"Neutre ({rsi_valeur:.1f})"

  repere_badge = (
      f" | 📍 XTB calé ({offset_act:+.4f})"
      if offset_act != 0.0
      else " | 🌐 Yahoo décalé auto"
  )
  spread_badge = (
      f" | Spread: {spread_points:.2f}" if spread_points > 0 else ""
  )
  mode_jour_badge = (
      "Week-end → BTC prioritaire"
      if est_weekend_paris(dt_actuel)
      else "Semaine → Or prioritaire"
  )

  st.markdown(
      f"### 📊 {p_actif['nom']} ({actif_cible}) — {formater_prix(prix_act)} "
      f"<span style='font-size:0.85rem;color:#94a3b8;'>"
      f"(Chiffres: {cible_courante['source_chiffres_txt']} @"
      f" {cible_courante['heure_bougie']}{repere_badge}{spread_badge})</span> "
      f"| 🕒 {heure_exacte} "
      f"<span style='font-size:0.85rem;color:#fbbf24;'>| Dernier chgt:"
      f" {dernier_chgt_brut}</span> "
      f"<span style='font-size:0.8rem;color:#34d399;'>[{etat_flux_txt} •"
      f" {mode_jour_badge}]</span>",
      unsafe_allow_html=True,
  )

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

  classe_timing = "box-timing-go" if t_info["bon_moment"] else "box-timing-wait"
  st.markdown(
      f"""
      <div class="{classe_timing}">
        ⏱️ <b>Moment d'entrée & TP1 :</b> {t_info['verdict_timing']}<br/>
        ⚡ <b>Radar mouvement :</b> {t_info['etat_mvt']} | <b>Allure vers TP1 :</b> {t_info['allure_tp1']} | 🧪 <b>Essais passés ({bt_info['essais']}, hors spread) :</b> TP1 réussi {bt_info['tp1_pct']}% / Stop {bt_info['stop_pct']}% (mémoire disque active)
      </div>
      """,
      unsafe_allow_html=True,
  )

  figs = cible_courante.get("figures_info", {})
  reg = cible_courante.get("regles_info", {})
  if figs and reg:
    lignes_fig = []
    for f in figs.get("figures", []):
      sens_fig = "haussier ▲" if int(f.get("biais", 0)) > 0 else "baissier ▼"
      if float(f.get("poids", 1.0)) <= 0:
        statut_fig = f"{f['statut']} — écartée (historique défavorable)"
      else:
        statut_fig = str(f["statut"])
      lignes_fig.append(
          f"• <b>{f['nom']}</b> ({sens_fig}, {statut_fig}) — neckline"
          f" {formater_prix(f['niveau'])} | {f['fiabilite_txt']}"
      )
    figures_html = (
        "<br/>".join(lignes_fig)
        if lignes_fig
        else "• Aucune figure de retournement nette sur les dernières bougies."
    )
    lignes_regles = []
    for r in reg.get("regles", []):
      icone = "✅" if r.get("ok") else "❌"
      lignes_regles.append(
          f"{icone} <b>{r['n']}. {r['titre']} :</b> {r['texte']}"
          f" <span style='color:#94a3b8;font-size:0.82rem;'>({r['phrase']})</span>"
      )
    regles_html = "<br/>".join(lignes_regles)
    st.markdown(
        f"""
        <div class="box-dual">
          📐 <b>Figures de retournement (Top 10) & Stop placé sur la figure :</b><br/>
          {figures_html}<br/><br/>
          🧭 <b>Avant le trade suivant (règles Hyvirtus) :</b><br/>
          {regles_html}<br/>
          <span style="font-size:0.84rem;color:#93c5fd;">Risque effectif :
          <b>{cible_courante.get('risque_effectif_eur', 0.0):.2f} €</b> (perte
          prévue max {reg.get('perte_prevue_eur', 0.0):.2f} €) | Taille
          conseillée : <b>{cible_courante['qte']:.4f}</b></span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not reg.get("trade_autorise", True):
      st.markdown(
          f"""
          <div class="box-inv-hit">
            🚫 <b>PAS DE TRADE MAINTENANT</b> — {reg.get('raison_blocage', '')}
          </div>
          """,
          unsafe_allow_html=True,
      )

  resume_double = []
  for sym_double, lib_double in [
      ("GC=F", "Or (GC=F)"),
      ("BTC-USD", "BTC (BTC-USD)"),
  ]:
    calc_d = tous_calculs.get(sym_double)
    if calc_d is not None:
      sv_d = calc_d["suivi_virtuel"]
      pr_d = calc_d["probas"]
      bt_d = calc_d["bt_info"]
      ri_d = calc_d["repli_info"]
      mode_d = (
          f"XTB {calc_d['offset_repere']:+.2f}"
          if calc_d["offset_repere"] != 0.0
          else "Yahoo décalé"
      )
      stop_b = float(sv_d.get("mult_stop_bonus", 0.0))
      tp1_b = float(sv_d.get("mult_tp1_bonus", 0.0))
      ent_b = float(sv_d.get("marge_entree_bonus", 0.0))
      conf_b = int(sv_d.get("seuil_confirmation_bonus", 0))
      resume_double.append(
          f"<b>{lib_double}</b> [{mode_d}] : {sv_d['statut']} (Bilan"
          f" {sv_d['wins']}W/{sv_d['losses']}L | Repli"
          f" {ri_d['repli_ok']}✓/{ri_d['repli_ko']}✕ | Essais"
          f" {bt_d['tp1_pct']}% TP1 | Fréq. histo. Entrée"
          f" {formater_frequence(pr_d, 'p_entree')} • TP1"
          f" {formater_frequence(pr_d, 'p_tp1')} • TP2"
          f" {formater_frequence(pr_d, 'p_tp2')} • TP3"
          f" {formater_frequence(pr_d, 'p_tp3')} • Stop"
          f" {formater_frequence(pr_d, 'p_stop')})"
          f"<br/><span style='font-size:0.84rem;color:#93c5fd;'>"
          f"Réglages auto {lib_double} → "
          f"<code>mult_stop_bonus</code>: <b>{stop_b:+.2f}</b> | "
          f"<code>mult_tp1_bonus</code>: <b>{tp1_b:+.2f}</b> | "
          f"<code>marge_entree_bonus</code>: <b>{ent_b:+.2f}</b> | "
          f"<code>seuil_confirmation_bonus</code>: <b>{conf_b:+d}</b>"
          f"</span>"
      )
  resume_double_html = "<br/>".join(resume_double)

  st.markdown(
      f"""
      <div class="box-dual">
        🗓️ <b>Ce que voit la Journée (1d) :</b> {j_info['sens_txt']} — Structure : <b>{j_info['structure']}</b> | Cycle : <b>{j_info['phase']}</b> | Repère : <b>{j_info['evenement']}</b><br/>
        ⏱️ <b>Ce que tu vois à l'heure ({horizon_choix} / {cible_courante['source_chiffres_txt']}) :</b> <b>{cible_courante['alignement_txt']}</b> — Zone : <b>{liq_info['fib_info']['position_txt']}</b> (0.5 : {formater_prix(liq_info['fib_info']['eq_50'])} | 0.618 : {formater_prix(liq_info['fib_info']['fib_618'])} | 0.786 : {formater_prix(liq_info['fib_info']['fib_786'])})<br/>
        📉 <b>Suivi du repli / descente ({ri['priorite_repli']}) :</b> Cible <b>{formater_prix(ri['cible_repli'])}</b> | Stop <b>{formater_prix(ri['stop_repli'])}</b> | TP1 <b>{formater_prix(ri['tp1_repli'])}</b> → <b>{ri['statut_repli']}</b> (Bilan repli : {ri['repli_ok']}✓ / {ri['repli_ko']}✕)<br/>
        🤖 <b>Apprentissage & essais Or & BTC :</b><br/>{resume_double_html}<br/>
        🔧 <b>Dernier ajustement ({actif_cible}) :</b> <i>{sv['dernier_ajustement']}</i>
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
  elif (
      cible_courante["recalibre_apres_stop"]
      or cible_courante["invalidation_proche"]
  ):
    st.markdown(
        f"""
        <div class="box-inv-warn">
          🔄 {cible_courante['invalidation']}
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

  if cible_courante["tp3_franchi"]:
    st.markdown(
        f"""
        <div class="box-tp3-done">
          🏆 TP3 ({formater_prix(tp3_auto)}) FRANCHI — Cycle complet atteint, tu peux préparer un nouveau plan.
        </div>
        """,
        unsafe_allow_html=True,
    )
  elif cible_courante["tp1_atteint"] or cible_courante["recalibre_apres_stop"]:
    st.markdown(
        f"""
        <div class="box-tp3-done">
          🎯 <b>{cible_courante['note_paliers']}</b> ({cible_courante['etat_niveaux_txt']}) — TP2 : {formater_prix(tp2_auto)} ({formater_frequence(probas, 'p_tp2')}) | TP3 : {formater_prix(tp3_auto)} ({formater_frequence(probas, 'p_tp3')})
        </div>
        """,
        unsafe_allow_html=True,
    )

  st.markdown(
      f"""
      <div class="box-favori">
        ⭐ <b>Scénario favorisé (le plus probable) :</b> {cible_courante['scenario_favori']}<br/>
        <span style="font-size:0.85rem;color:#93c5fd;">Suivi niveaux : <b>{cible_courante['etat_niveaux_txt']}</b> | {p_actif['focus']}</span><br/>
        <span style="font-size:0.8rem;color:#94a3b8;">Fréquences = rejeu historique sur {probas['intervalle']} ({probas['n_cas']} cas, horizon {probas['horizon']} bougies ; « peu de cas » si moins de {probas['seuil_min']} cas ; hors spread et frais).</span>
      </div>
      """,
      unsafe_allow_html=True,
  )

  opp_html = "<br/>".join(f"• {o}" for o in cible_courante["autres_opp"])
  st.markdown(
      f"""
      <div class="box-opp">
        💡 <b>Autres opportunités détectées (dont repli/descente vérifiée & petits gains) :</b><br/>
        {opp_html}
      </div>
      """,
      unsafe_allow_html=True,
  )

  tag_html = (
      f'<span class="tag-up">▲ {direction_aff}</span>'
      if est_hausse
      else f'<span class="tag-down">▼ {direction_aff}</span>'
  )
  conf_badge = (
      '<span class="tag-ok">✓ SIGNAL CONFIRMÉ</span>'
      if cible_courante["signal_confirme"]
      else '<span class="tag-wait">⏳ À SURVEILLER</span>'
  )
  etat_3b_txt = (
      '<span class="badge-vert">3/3 bougies validées ✓ (actif)</span>'
      if cible_courante["trois_validees"]
      else (
          f"<span style='color:#94a3b8;'>Bougies validées :"
          f" {cible_courante['bougies_validees']}/3</span>"
      )
  )

  st.markdown(
      f"""
      <div class="box-signal">
        {tag_html} {conf_badge}
        <b>{liq_info['structure_txt']}</b> — {etat_3b_txt}
        <div class="chips">
          <div class="chip">🎯 <b>Entrée idéale (fréq. histo. {formater_frequence(probas, 'p_entree')}) :</b> {formater_prix(entree_auto)} <span style="color:#93c5fd;">({cible_courante['etat_entree_txt']})</span></div>
          <div class="chip">🛑 <b>Stop (fréq. histo. {formater_frequence(probas, 'p_stop')}) :</b> {formater_prix(stop_auto)}</div>
          <div class="chip">🎯 <b>TP1 ancré 1h {'✓' if cible_courante['tp1_atteint'] else ''} (fréq. histo. {formater_frequence(probas, 'p_tp1')}) :</b> {formater_prix(tp1_auto)}</div>
          <div class="chip">🔁 <b>TP2 {'✓' if cible_courante['tp2_atteint'] else ''} (fréq. histo. {formater_frequence(probas, 'p_tp2')}) :</b> {formater_prix(tp2_auto)}</div>
          <div class="chip">⚡ <b>TP3 {'✓' if cible_courante['tp3_franchi'] else ''} (fréq. histo. {formater_frequence(probas, 'p_tp3')}) :</b> {formater_prix(tp3_auto)}</div>
          <div class="chip">📉 <b>Repli / Descente :</b> {formater_prix(ri['cible_repli'])} <span style="color:#fbbf24;">({ri['statut_repli']})</span></div>
          <div class="chip">✅ <b>Limite auto (= TP1) :</b> {formater_prix(lim_auto)}</div>
          <div class="chip">🕯️ <b>Bougie :</b> {liq_info['lecture_bougie']}</div>
          <div class="chip">⚖️ <b>VWAP :</b> {formater_prix(liq_info['vwap'])} ({liq_info['vwap_info']['note_vwap']})</div>
          <div class="chip">📈 <b>RSI (14) :</b> {zone_rsi_texte}</div>
        </div>
      </div>
      """,
      unsafe_allow_html=True,
  )

  v_info = cible_courante.get("visuel_info", {})
  biais_auto = int(v_info.get("biais", 0))
  resume_auto = v_info.get("resume", "Neutre")
  cible_v = v_info.get("cible_proj")
  cible_txt = (
      f" | Aimant visuel : <b>{formater_prix(cible_v)}</b>" if cible_v else ""
  )

  if info_capture is not None:
    biais_total = biais_auto + int(info_capture["biais"])
    capture_txt = f" | 📸 {info_capture['resume']}"
  else:
    biais_total = biais_auto
    capture_txt = ""

  if biais_total > 0:
    couleur_vis = "#10b981"
    verdict_vis = "Penche vers le HAUT ▲"
  elif biais_total < 0:
    couleur_vis = "#ef4444"
    verdict_vis = "Penche vers le BAS ▼"
  else:
    couleur_vis = "#f59e0b"
    verdict_vis = "Zone neutre / équilibrée ↔"

  st.markdown(
      f"""
      <div style="background:#10192b;border:1px solid {couleur_vis};border-radius:10px;padding:8px 12px;margin:-4px 0 12px 0;font-size:0.88rem;color:#e2e8f0;">
        👁️ <b>Lecture visuelle (3e voix) :</b> <span style="color:{couleur_vis};font-weight:700;">{verdict_vis}</span> — {resume_auto}{cible_txt}{capture_txt}
      </div>
      """,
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

  ob_parts = []
  if liq_info["obs"]["demand"]:
    d_z = liq_info["obs"]["demand"]
    ob_parts.append(
        f"<span style='color:#34d399;'>{d_z['label']} :"
        f" {formater_prix(d_z['bas'])} - {formater_prix(d_z['haut'])}</span>"
    )
  if liq_info["obs"]["supply"]:
    s_z = liq_info["obs"]["supply"]
    ob_parts.append(
        f"<span style='color:#f87171;'>{s_z['label']} :"
        f" {formater_prix(s_z['bas'])} - {formater_prix(s_z['haut'])}</span>"
    )
  ob_html = " | ".join(ob_parts) if ob_parts else "Aucun Orderblock marqué"

  if liq_info["fvg_zones"]:
    fvg_html = " | ".join(
        f"<span style='color:#fbbf24;'>{g['type']} :"
        f" {formater_prix(g['bas'])} - {formater_prix(g['haut'])}</span>"
        for g in liq_info["fvg_zones"]
    )
  else:
    fvg_html = (
        "<span style='color:#94a3b8;'>Aucun FVG / Imbalance ouvert"
        " notable</span>"
    )

  scenarios_html = "<br/>".join(f"• {s}" for s in cible_courante["scenarios"])

  st.markdown(
      f"""
      <div class="box-liq">
        💧 <b>Liquidité $$$ / CRT-D-H / CRT-D-L, Orderblocks & FVG</b><br/>
        🔴 <b>BSL / $$$ (au-dessus) :</b> {bsl_html} | <b>CRT-D-H :</b> {formater_prix(liq_info['fib_info']['crt_d_h'])}<br/>
        🟢 <b>SSL / EQL (en dessous) :</b> {ssl_html} | <b>CRT-D-L :</b> {formater_prix(liq_info['fib_info']['crt_d_l'])}<br/>
        🧱 <b>Supply / Demand (OB) :</b> {ob_html}<br/>
        🕳️ <b>FVG / Imbalance :</b> {fvg_html}<br/><br/>
        🧭 <b>Scénarios & Conditions de confirmation</b><br/>
        {scenarios_html}
      </div>
      """,
      unsafe_allow_html=True,
  )

  m1, m2, m3, m4 = st.columns(4)
  m1.metric(
      "Prix direct",
      formater_prix(prix_act),
      delta=(
          f"Entrée : {formater_prix(entree_auto)} (fréq. histo."
          f" {formater_frequence(probas, 'p_entree')})"
      ),
      delta_color="off",
  )
  m2.metric(
      f"TP1 (fréq. histo. {formater_frequence(probas, 'p_tp1')})",
      formater_prix(lim_auto),
      delta=f"+{cible_courante['gain_eur']:.2f} € net visés",
  )
  m3.metric(
      f"Stop (fréq. histo. {formater_frequence(probas, 'p_stop')})",
      formater_prix(stop_auto),
      delta=(
          f"-{cible_courante.get('risque_effectif_eur', cible_courante['risque_eur']):.2f} € max"
          f" (perte prévue {cible_courante.get('perte_prevue_eur', 0.0):.2f} €)"
      ),
      delta_color="inverse",
  )
  m4.metric(
      "Taille auto",
      f"{cible_courante['qte']:.4f}",
      delta=f"Fonds : {reservoir:.2f} €",
      delta_color="off",
  )

  st.caption(
      "⚠️ Les pourcentages sont des fréquences mesurées sur l'historique"
      " récent (le nombre de cas est affiché à côté). Le passé ne garantit"
      " pas l'avenir. Ce n'est pas un conseil en investissement. Le rejeu"
      " ne tient pas compte du spread ni des frais : les fréquences réelles"
      " sont un peu plus basses."
  )

  return cible_courante


def afficher_graphique_seul(cible_courante: dict) -> None:
  df_cible = cible_courante["df"]
  liq_info = cible_courante["liq"]
  est_hausse = bool(cible_courante["est_hausse"])
  prix_act = cible_courante["prix"]
  entree_auto = cible_courante["entree"]
  tp1_auto = cible_courante["tp1"]
  tp2_auto = cible_courante["tp2"]
  tp3_auto = cible_courante["tp3"]
  lim_auto = cible_courante["limite"]
  stop_auto = cible_courante["stop"]
  ri = cible_courante.get("repli_info", {})
  bt_info = cible_courante.get("bt_info", {})

  fig = make_subplots(
      rows=2,
      cols=1,
      shared_xaxes=True,
      vertical_spacing=0.08,
      row_heights=[0.74, 0.26],
      subplot_titles=(
          f"Bougies {actif_cible} ({cfg['intervalle']}) — Style SMC /"
          " TradingView",
          f"RSI (14 — {cfg['intervalle']})",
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

  if afficher_essais_graph and bt_info.get("marqueurs"):
    mx_ok = [m["x"] for m in bt_info["marqueurs"] if "✓" in m["issue"]]
    my_ok = [m["y"] for m in bt_info["marqueurs"] if "✓" in m["issue"]]
    mt_ok = [
        f"{m['sens']} → {m['issue']}"
        for m in bt_info["marqueurs"]
        if "✓" in m["issue"]
    ]
    mx_ko = [m["x"] for m in bt_info["marqueurs"] if "✓" not in m["issue"]]
    my_ko = [m["y"] for m in bt_info["marqueurs"] if "✓" not in m["issue"]]
    mt_ko = [
        f"{m['sens']} → {m['issue']}"
        for m in bt_info["marqueurs"]
        if "✓" not in m["issue"]
    ]

    if mx_ok:
      fig.add_trace(
          go.Scatter(
              x=mx_ok,
              y=my_ok,
              mode="markers",
              name="Essais backtest TP1 ✓",
              text=mt_ok,
              hovertemplate="%{text}<br>Prix: %{y}<extra></extra>",
              marker=dict(symbol="triangle-up", size=9, color="#10b981"),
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
              name="Essais backtest Stop 🛑",
              text=mt_ko,
              hovertemplate="%{text}<br>Prix: %{y}<extra></extra>",
              marker=dict(symbol="x", size=8, color="#ef4444"),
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
          y=df_cible["EMA_50"],
          name="EMA 50",
          line=dict(width=1.4, color="#f59e0b"),
      ),
      row=1,
      col=1,
  )
  fig.add_trace(
      go.Scatter(
          x=df_cible.index,
          y=df_cible["VWAP"],
          name="VWAP",
          line=dict(width=1.6, color="#22d3ee", dash="longdash"),
      ),
      row=1,
      col=1,
  )

  pas_temps = (
      df_cible.index[-1] - df_cible.index[-2]
      if len(df_cible) >= 2
      else pd.Timedelta(hours=1)
  )
  x_debut_zone = df_cible.index[max(0, len(df_cible) - 35)]
  x_fin_proj = df_cible.index[-1] + pas_temps * 12
  x_box_start = df_cible.index[-1]
  x_box_end = df_cible.index[-1] + pas_temps * 7

  fib_info = liq_info["fib_info"]

  if afficher_zones_smc:
    if liq_info["obs"]["demand"]:
      d_z = liq_info["obs"]["demand"]
      fig.add_shape(
          type="rect",
          x0=x_debut_zone,
          x1=x_fin_proj,
          y0=d_z["bas"],
          y1=d_z["haut"],
          fillcolor="rgba(56, 189, 248, 0.16)",
          line=dict(color="rgba(56, 189, 248, 0.55)", width=1),
          row=1,
          col=1,
      )
      fig.add_annotation(
          x=df_cible.index[-1],
          y=0.5 * (d_z["bas"] + d_z["haut"]),
          text="OB H4 / Demand",
          showarrow=False,
          font=dict(color="#7dd3fc", size=11),
          row=1,
          col=1,
      )
    if liq_info["obs"]["supply"]:
      s_z = liq_info["obs"]["supply"]
      fig.add_shape(
          type="rect",
          x0=x_debut_zone,
          x1=x_fin_proj,
          y0=s_z["bas"],
          y1=s_z["haut"],
          fillcolor="rgba(244, 63, 94, 0.16)",
          line=dict(color="rgba(244, 63, 94, 0.55)", width=1),
          row=1,
          col=1,
      )
      fig.add_annotation(
          x=df_cible.index[-1],
          y=0.5 * (s_z["bas"] + s_z["haut"]),
          text="OB H1 / Supply",
          showarrow=False,
          font=dict(color="#fda4af", size=11),
          row=1,
          col=1,
      )

    for g in liq_info["fvg_zones"]:
      fig.add_hrect(
          y0=g["bas"],
          y1=g["haut"],
          fillcolor="rgba(251, 191, 36, 0.12)",
          line=dict(color="rgba(251, 191, 36, 0.45)", width=1, dash="dot"),
          row=1,
          col=1,
      )

    for niv_fib, nom_fib in [
        (fib_info["eq_50"], f"0.5 ({formater_prix(fib_info['eq_50'])})"),
        (
            fib_info["fib_618"],
            f"0.618 ({formater_prix(fib_info['fib_618'])})",
        ),
        (
            fib_info["fib_786"],
            f"0.786 ({formater_prix(fib_info['fib_786'])})",
        ),
    ]:
      fig.add_hline(
          y=niv_fib,
          line_dash="dot",
          line_width=1.0,
          line_color="rgba(148, 163, 184, 0.55)",
          annotation_text=nom_fib,
          annotation_position="right",
          annotation_font=dict(size=10, color="#cbd5e1"),
          row=1,
          col=1,
      )

    fig.add_hline(
        y=fib_info["crt_d_h"],
        line_dash="solid",
        line_width=1.2,
        line_color="rgba(248, 113, 113, 0.7)",
        annotation_text=f"CRT-D-H ({formater_prix(fib_info['crt_d_h'])})",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#fca5a5"),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=fib_info["crt_d_l"],
        line_dash="solid",
        line_width=1.2,
        line_color="rgba(52, 211, 153, 0.7)",
        annotation_text=f"CRT-D-L ({formater_prix(fib_info['crt_d_l'])})",
        annotation_position="bottom left",
        annotation_font=dict(size=10, color="#6ee7b7"),
        row=1,
        col=1,
    )

    fig.add_shape(
        type="rect",
        x0=x_box_start,
        x1=x_box_end,
        y0=min(entree_auto, stop_auto),
        y1=max(entree_auto, stop_auto),
        fillcolor="rgba(239, 68, 68, 0.25)",
        line=dict(color="rgba(239, 68, 68, 0.7)", width=1),
        row=1,
        col=1,
    )
    fig.add_shape(
        type="rect",
        x0=x_box_start,
        x1=x_box_end,
        y0=min(entree_auto, tp2_auto),
        y1=max(entree_auto, tp2_auto),
        fillcolor="rgba(59, 130, 246, 0.24)",
        line=dict(color="rgba(59, 130, 246, 0.7)", width=1),
        row=1,
        col=1,
    )

  point_retest = float(ri.get("point_retest_graph", prix_act))
  x_proj = [
      df_cible.index[-1],
      df_cible.index[-1] + pas_temps * 2,
      df_cible.index[-1] + pas_temps * 5,
      df_cible.index[-1] + pas_temps * 8,
      df_cible.index[-1] + pas_temps * 11,
  ]
  y_proj = [
      prix_act,
      point_retest,
      float(tp1_auto),
      float(tp2_auto),
      float(tp3_auto),
  ]
  couleur_sens = "#38bdf8" if est_hausse else "#f87171"

  fig.add_trace(
      go.Scatter(
          x=x_proj,
          y=y_proj,
          mode="lines+markers",
          name="Scénario repli vérifié → impulsion (TP1→TP3)",
          line=dict(color=couleur_sens, width=2.5),
          marker=dict(size=7, color=couleur_sens),
      ),
      row=1,
      col=1,
  )

  fig.add_hline(
      y=entree_auto,
      line_dash="solid",
      line_width=1.4,
      line_color="#60a5fa",
      annotation_text=f"Entrée idéale ({formater_prix(entree_auto)})",
      annotation_position="left",
      annotation_font=dict(size=10, color="#60a5fa"),
      row=1,
      col=1,
  )
  fig.add_hline(
      y=lim_auto,
      line_dash="dash",
      line_width=1.6,
      line_color="#34d399",
      annotation_text=f"TP1 ancré ({formater_prix(lim_auto)})",
      annotation_position="top right",
      annotation_font=dict(size=10, color="#34d399"),
      row=1,
      col=1,
  )
  fig.add_hline(
      y=stop_auto,
      line_dash="dash",
      line_width=1.6,
      line_color="#f87171",
      annotation_text=f"Stop ({formater_prix(stop_auto)})",
      annotation_position="bottom right",
      annotation_font=dict(size=10, color="#f87171"),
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
  fig.add_hline(y=70, line_dash="dot", line_color="#f87171", row=2, col=1)
  fig.add_hline(y=50, line_dash="dash", line_color="#94a3b8", row=2, col=1)
  fig.add_hline(y=30, line_dash="dot", line_color="#34d399", row=2, col=1)

  cle_vue = f"{actif_cible}_{horizon_choix}"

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
      height=620,
      xaxis_rangeslider_visible=False,
      hovermode="x unified",
      uirevision=f"lock_{cle_vue}",
      legend=dict(
          orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0
      ),
  )

  st.plotly_chart(
      fig,
      use_container_width=True,
      key=f"chart_{cle_vue}",
      config={"scrollZoom": True, "displayModeBar": True},
  )


def afficher_journal_virtuel() -> None:
  with st.expander(
      "🤖 Journal virtuel, essais backtest & mémoire disque (hors graphique)",
      expanded=False,
  ):
    if st.session_state.journal_virtuel:
      st.dataframe(
          pd.DataFrame(st.session_state.journal_virtuel),
          use_container_width=True,
          hide_index=True,
      )
    else:
      st.caption(
          f"Mémoire locale : {FICHIER_MEMOIRE.name} — enregistre les réussites,"
          " échecs, replis vérifiés, essais historiques et ajustements entre"
          " les sessions."
      )


def afficher_lexique_sigles() -> None:
  with st.expander(
      "📖 Lexique / Charte des sigles (BSL, SSL, FVG, OB, BOS, CHoCH, etc.)",
      expanded=False,
  ):
    st.markdown(
        """
        <table class="table-lexique">
          <thead>
            <tr>
              <th>Sigle / Mot</th>
              <th>Nom complet</th>
              <th>Ce que ça veut dire en simple</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><b>BUY / SELL</b></td><td>Achat / Vente</td><td><b>BUY</b> = hausse visée. <b>SELL</b> = baisse visée.</td></tr>
            <tr><td><b>TP1 / TP2 / TP3</b></td><td>Take Profit 1, 2, 3</td><td>Paliers d'objectifs (TP1 ancré sur l'heure + garde-fou spread).</td></tr>
            <tr><td><b>Stop / Invalidation</b></td><td>Stop-Loss</td><td>Niveau de sécurité qui annule le scénario.</td></tr>
            <tr><td><b>BSL / SSL</b></td><td>Buy / Sell-Side Liquidity</td><td>Zones de liquidité au-dessus (BSL) et en dessous (SSL).</td></tr>
            <tr><td><b>OB / FVG</b></td><td>Orderblock / Fair Value Gap</td><td>Zones institutionnelles de réaction ou déséquilibre de prix.</td></tr>
            <tr><td><b>VWAP / RSI</b></td><td>Moyenne pondérée / Force</td><td>Repère de pivot et de zone de surachat/survente.</td></tr>
            <tr><td><b>Figures (Top 10)</b></td><td>Double sommet / creux, Épaule-tête-épaule, Coins, Triple, Arrondi, Élargi</td><td>Figures de retournement : le Stop se place derrière la figure (sous son bas ou au-dessus de son haut) et le neckline sert d'invalidation.</td></tr>
            <tr><td><b>FOMO / Perte prévue</b></td><td>Peur de rater le mouvement / risque planifié</td><td>Ne pas courir après une grosse bougie déjà partie. Ne jamais risquer plus que la perte prévue (1 % du capital).</td></tr>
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
    afficher_chiffres_live()

  _fragment_chiffres()
else:
  afficher_chiffres_live()

donnees_graph = st.session_state.dernier_calcul_actif.get(actif_cible)
if donnees_graph is None:
  donnees_graph = calculer_actif_auto(
      actif_cible,
      float(spread_points),
      contexte_catalyseur,
      mode_lecture_journee,
  )
if donnees_graph is not None:
  afficher_graphique_seul(donnees_graph)

afficher_journal_virtuel()
afficher_lexique_sigles()
