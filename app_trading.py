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

# Mise à jour : repli automatique si `ta` n'est pas installé / incompatible sur Streamlit Cloud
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
      .badge-vert { color: #34d399; font-weight: 700; }
      .badge-rouge { color: #f87171; font-weight: 700; }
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
    ("ecarts_reperes", {}),
    ("dernier_calcul_actif", {}),
    ("trades_virtuels", {}),
    ("journal_virtuel", memoire_init.get("journal_virtuel", [])),
    ("ajustements_auto", memoire_init.get("ajustements_auto", {})),
    ("backtest_cache", {}),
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


@st.cache_data(ttl=15)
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


def detecter_figure_chartiste(df: pd.DataFrame) -> str:
  if df is None or len(df) < 25:
    return "Structure libre"
  fen = df.tail(36)
  h = fen["High"].to_numpy(dtype=float)
  l = fen["Low"].to_numpy(dtype=float)
  h1, h2 = float(np.max(h[:18])), float(np.max(h[18:]))
  l1, l2 = float(np.min(l[:18])), float(np.min(l[18:]))
  amp = max(float(np.max(h) - np.min(l)), 1e-9)

  if abs(h1 - h2) / amp < 0.08 and l2 > l1 + amp * 0.12:
    return "Double Top / Rejet haut (SELL)"
  if abs(l1 - l2) / amp < 0.08 and h2 < h1 - amp * 0.12:
    return "Double Bottom / Rebond bas (BUY)"
  if (h2 < h1 - amp * 0.05) and (l2 > l1 + amp * 0.05):
    return "Biseau / Compression (Cassure)"
  if abs(h1 - h2) / amp < 0.12 and abs(l1 - l2) / amp < 0.12:
    return "Range / Consolidation"
  return "Impulsion / Tendance"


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
    sortie_x = idx_arr[min(len(df_graph) - 1, i + 1)]
    sortie_y = entree_i
    pnl_pct = 0.0

    for j in range(i + 1, min(len(df_graph), i + 7)):
      sortie_x = idx_arr[j]
      if hausse_i:
        if highs[j] >= tp1_i:
          tp1_ok_cnt += 1
          issue = "GAGNÉ"
          sortie_y = tp1_i
          pnl_pct = (tp1_i - entree_i) / max(entree_i, 1e-9) * 100.0
          break
        if lows[j] <= stop_i:
          stop_ok_cnt += 1
          issue = "PERDU"
          sortie_y = stop_i
          pnl_pct = (stop_i - entree_i) / max(entree_i, 1e-9) * 100.0
          break
      else:
        if lows[j] <= tp1_i:
          tp1_ok_cnt += 1
          issue = "GAGNÉ"
          sortie_y = tp1_i
          pnl_pct = (entree_i - tp1_i) / max(entree_i, 1e-9) * 100.0
          break
        if highs[j] >= stop_i:
          stop_ok_cnt += 1
          issue = "PERDU"
          sortie_y = stop_i
          pnl_pct = (entree_i - stop_i) / max(entree_i, 1e-9) * 100.0
          break

    if issue != "EN COURS":
      marqueurs.append({
          "x": idx_arr[i],
          "y": entree_i,
          "sortie_x": sortie_x,
          "sortie_y": sortie_y,
          "issue": issue,
          "sens": "BUY" if hausse_i else "SELL",
          "pnl_pct": pnl_pct,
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
      "marqueurs": marqueurs[-14:],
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
  for i in range(max(1, len(df) - 70), len(df) - 1):
    if lows[i + 1] > highs[i - 1] + seuil:
      bas_z, haut_z = float(highs[i - 1]), float(lows[i + 1])
      if float(np.min(lows[i + 1 :])) > bas_z + (haut_z - bas_z) * 0.20:
        zones.append({
            "type": "FVG / Imbalance haussier (Demand)",
            "bas": bas_z,
            "haut": haut_z,
            "dist": abs(prix_act - 0.5 * (bas_z + haut_z)),
        })
    elif highs[i + 1] < lows[i - 1] - seuil:
      bas_z, haut_z = float(highs[i + 1]), float(lows[i - 1])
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
  demand = supply = None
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
  swing_low, swing_high = float(fen["Low"].min()), float(fen["High"].max())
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
          "Zone DISCOUNT (< 0.5 — favorable retest & rebond)"
          if prix_act <= eq_50
          else "Zone PREMIUM (> 0.5 — favorable prises de profit)"
      ),
  }


def analyser_structure_smc(
    df: pd.DataFrame, atr_v: float, prix_act: float
) -> dict:
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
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
  if amp_recente < max(amp_fond * 0.55, atr_v * 1.1):
    phase_cycle = "Consolidation / Range"
  elif abs(float(closes[-1] - closes[-6])) > atr_v * 2.2 if n >= 6 else False:
    phase_cycle = "Expansion / Impulsion"
  else:
    phase_cycle = "Retracement / Correction"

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
  pics_idx, creux_idx = smc["pics_idx"], smc["creux_idx"]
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

  fvg_zones = detecter_fvg_imbalance(df, prix_act, atr_v, max_fvg=3)
  obs = detecter_orderblocks(df, prix_act, atr_v)
  fib_info = calculer_zone_fib_equilibre(df, prix_act)
  vwap_serie = calculer_vwap_serie(df, fenetre=24)
  vwap_act = float(vwap_serie.iloc[-1])
  vwap_info = detecter_rejets_vwap(df, vwap_serie, atr_v)
  anat_info = analyser_anatomie_bougies(df)
  figure_txt = detecter_figure_chartiste(df)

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
  rsi_act = float(RSIIndicator(close=df["Close"], window=14).rsi().iloc[-1])

  score_hausse = (
      (2 if (pente_3 > seuil_bascule or pente_5 > seuil_bascule * 1.5) else 0)
      + (2 if bougies_vertes_4 >= 3 else 0)
      + (1 if cassure_hausse or float(closes[-1]) > float(opens[-1]) else 0)
      + (1 if cassure_hausse else 0)
      + (1 if ema_court >= ema_21 else 0)
      + (1 if rsi_act >= 50 else 0)
      + (1 if vwap_info["rejets_bas"] >= 2 and prix_act >= vwap_act else 0)
      + (1 if anat_info["biais_bougie"] > 0 else 0)
      + (2 if smc["biais_structure"] is True else 0)
  )
  score_baisse = (
      (2 if (pente_3 < -seuil_bascule or pente_5 < -seuil_bascule * 1.5) else 0)
      + (2 if bougies_vertes_4 <= 1 else 0)
      + (1 if cassure_baisse or float(closes[-1]) < float(opens[-1]) else 0)
      + (1 if cassure_baisse else 0)
      + (1 if ema_court <= ema_21 else 0)
      + (1 if rsi_act <= 50 else 0)
      + (1 if vwap_info["rejets_haut"] >= 2 and prix_act <= vwap_act else 0)
      + (1 if anat_info["biais_bougie"] < 0 else 0)
      + (2 if smc["biais_structure"] is False else 0)
  )

  retournement_rapide = bool(
      smc["cassure_structure_validee"]
      or cassure_hausse
      or cassure_baisse
      or abs(score_hausse - score_baisse) >= 2
  )
  ralentissement = bool(
      (
          float(np.mean(np.abs(closes[-4:-1] - opens[-4:-1]))) < atr_v * 0.35
          if n >= 4
          else False
      )
      or abs(pente_2) < atr_v * 0.18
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
      "figure_txt": figure_txt,
      "lecture_bougie": anat_info["lecture_bougie"],
      "sens_brut": sens_cible,
      "retournement_rapide": retournement_rapide,
      "compression_active": compression_active,
      "score_hausse": score_hausse,
      "score_baisse": score_baisse,
      "ema_21": ema_court,
      "ema_50": ema_21,
      "rsi_act": rsi_act,
      "structure_txt": f"{smc['structure_label']} | {figure_txt}",
      "ralentissement": ralentissement,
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


def est_bsl_franchi(niveau, prix_act, haut_recent):
  return bool(prix_act >= niveau or haut_recent >= niveau)


def est_ssl_franchi(niveau, prix_act, bas_recent):
  return bool(prix_act <= niveau or bas_recent <= niveau)


def formater_statut_bsl(niveau, prix_act, haut_recent):
  if est_bsl_franchi(niveau, prix_act, haut_recent):
    return f'<span class="badge-vert">{formater_prix(niveau)} (FRANCHI ✓)</span>'
  return f'<span class="badge-rouge">{formater_prix(niveau)}</span>'


def formater_statut_ssl(niveau, prix_act, bas_recent):
  if est_ssl_franchi(niveau, prix_act, bas_recent):
    return f'<span class="badge-rouge">{formater_prix(niveau)} (CASSÉ)</span>'
  return f'<span class="badge-vert">{formater_prix(niveau)}</span>'


def calculer_entree_et_tp1_bougie(
    hausse_b,
    prix_v,
    atr_g,
    spread_val,
    liq,
    dist_s,
    df_ref,
    marge_bonus=0.0,
    mode_scalp_5m=False,
):
  fib_info = liq["fib_info"]
  obs = liq["obs"]
  marge_stop = max(
      atr_g * ((0.35 if mode_scalp_5m else 0.45) + marge_bonus),
      dist_s * 0.35,
      prix_v * 0.0012,
  )
  facteur_repli = float(np.clip(0.35 + marge_bonus, 0.15, 0.85))
  highs_arr = df_ref["High"].to_numpy(dtype=float)
  lows_arr = df_ref["Low"].to_numpy(dtype=float)
  opens_arr = df_ref["Open"].to_numpy(dtype=float)

  haut_act = max(float(highs_arr[-1]), float(opens_arr[-1]), prix_v)
  bas_act = min(float(lows_arr[-1]), float(opens_arr[-1]), prix_v)
  ouv_act = float(opens_arr[-1])
  amp_b = max(haut_act - bas_act, atr_g * 0.25)
  haut_3 = float(np.max(highs_arr[-3:])) if len(highs_arr) >= 3 else haut_act
  bas_3 = float(np.min(lows_arr[-3:])) if len(lows_arr) >= 3 else bas_act

  if hausse_b:
    repli_b = min(ouv_act, haut_act - amp_b * facteur_repli)
    candidats = [repli_b, bas_act]
    if fib_info["fib_618"] < prix_v:
      candidats.append(float(fib_info["fib_618"]))
    if obs.get("demand") and float(obs["demand"]["haut"]) < prix_v:
      candidats.append(float(obs["demand"]["haut"]))
    cible_basse = min(candidats)
    stop_est = max(0.0001, cible_basse - dist_s)
    if cible_basse <= stop_est + marge_stop:
      cible_basse = min(prix_v, stop_est + marge_stop)
    entree = max(0.0001, cible_basse + spread_val)
    cibles_h = [
        x
        for x in [haut_act, haut_3] + list(liq["bsl"])
        if float(x) > entree + max(atr_g * 0.22, prix_v * 0.0010)
    ]
    tp1 = (
        min(cibles_h)
        if cibles_h
        else entree + max(atr_g * 0.65, prix_v * 0.0022)
    )
    etat = (
        "Bas de bougie atteint (entrée BUY)"
        if prix_v <= entree + max(atr_g * 0.15, prix_v * 0.0008)
        else f"Attendre repli ({formater_prix(entree)})"
    )
    return entree, etat, tp1

  rebond_b = max(ouv_act, bas_act + amp_b * facteur_repli)
  candidats_h = [rebond_b, haut_act]
  if fib_info["eq_50"] > prix_v:
    candidats_h.append(float(fib_info["eq_50"]))
  if obs.get("supply") and float(obs["supply"]["bas"]) > prix_v:
    candidats_h.append(float(obs["supply"]["bas"]))
  cible_haute = max(candidats_h)
  stop_est = cible_haute + dist_s
  if cible_haute >= stop_est - marge_stop:
    cible_haute = max(prix_v, stop_est - marge_stop)
  entree = max(0.0001, cible_haute)
  cibles_b = [
      x
      for x in [bas_act, bas_3] + list(liq["ssl"])
      if float(x) < entree - max(atr_g * 0.22, prix_v * 0.0010)
  ]
  tp1 = (
      max(0.0001, max(cibles_b))
      if cibles_b
      else max(0.0001, entree - max(atr_g * 0.65, prix_v * 0.0022))
  )
  etat = (
      "Haut de bougie atteint (entrée SELL)"
      if prix_v >= entree - max(atr_g * 0.15, prix_v * 0.0008)
      else f"Attendre rebond ({formater_prix(entree)})"
  )
  return entree, etat, tp1


def evaluer_et_suivre_repli(
    cle_plan,
    cle_mem,
    symbole,
    est_hausse,
    prix_v,
    haut_rapide,
    bas_rapide,
    stop_v,
    tp1_v,
    atr_g,
    liq,
    df_calc,
    aj,
):
  fib_info = liq["fib_info"]
  obs = liq["obs"]
  vwap_v = float(liq["vwap"])
  lows = df_calc["Low"].to_numpy(dtype=float)
  highs = df_calc["High"].to_numpy(dtype=float)
  bas_3 = float(np.min(lows[-3:])) if len(lows) >= 3 else float(lows[-1])
  haut_3 = float(np.max(highs[-3:])) if len(highs) >= 3 else float(highs[-1])
  descente_max = max(atr_g * 0.75, prix_v * 0.0022)

  if est_hausse:
    cible_brute = min(
        prix_v - max(atr_g * 0.25, prix_v * 0.0008),
        float(fib_info["fib_618"])
        if float(fib_info["fib_618"]) < prix_v
        else prix_v - max(atr_g * 0.35, prix_v * 0.0012),
    )
    if obs.get("demand") and float(obs["demand"]["haut"]) < prix_v:
      cible_brute = min(cible_brute, float(obs["demand"]["haut"]))
    cible_repli = max(
        prix_v - descente_max,
        min(bas_3, vwap_v) if min(bas_3, vwap_v) < prix_v else cible_brute,
    )
    point_retest = max(stop_v + abs(cible_repli - stop_v) * 0.20, cible_repli)
  else:
    cible_brute = max(
        prix_v + max(atr_g * 0.25, prix_v * 0.0008),
        float(fib_info["eq_50"])
        if float(fib_info["eq_50"]) > prix_v
        else prix_v + max(atr_g * 0.35, prix_v * 0.0012),
    )
    if obs.get("supply") and float(obs["supply"]["bas"]) > prix_v:
      cible_brute = max(cible_brute, float(obs["supply"]["bas"]))
    cible_repli = min(
        prix_v + descente_max,
        max(haut_3, vwap_v) if max(haut_3, vwap_v) > prix_v else cible_brute,
    )
    point_retest = min(stop_v - abs(stop_v - cible_repli) * 0.20, cible_repli)

  return {
      "cible_repli": cible_repli,
      "stop_repli": stop_v,
      "tp1_repli": tp1_v,
      "statut_repli": "SURVEILLÉ",
      "repli_ajuste": False,
      "priorite_repli": "NORMALE",
      "point_retest_graph": float(point_retest),
      "repli_ok": int(aj.get("repli_ok", 0)),
      "repli_ko": int(aj.get("repli_ko", 0)),
  }


def evaluer_mouvement_et_timing(
    df_calc,
    prix_v,
    entree_v,
    stop_v,
    tp1_v,
    atr_g,
    est_hausse,
    compression_active,
    signal_confirme,
    invalidation_touchee,
    invalidation_proche,
    tp1_atteint,
):
  highs = df_calc["High"].to_numpy(dtype=float)
  lows = df_calc["Low"].to_numpy(dtype=float)
  amp_moy = max(float(np.mean(highs[-6:] - lows[-6:])), prix_v * 0.0005, 1e-6)
  amp_last = float(highs[-1] - lows[-1])
  ratio_exp = amp_last / amp_moy
  score_mvt = int(
      np.clip(
          35
          + (22 if compression_active else 0)
          + (22 if ratio_exp >= 1.25 else (-12 if ratio_exp < 0.65 else 0)),
          10,
          95,
      )
  )
  dist_tp1 = max(abs(tp1_v - prix_v), 1e-9)
  dist_stop = max(abs(prix_v - stop_v), 1e-9)
  ecart_pct = abs(prix_v - entree_v) / max(prix_v, 1e-9) * 100.0
  zone_ok = ecart_pct <= max(0.22, (atr_g / max(prix_v, 1e-9)) * 75.0)
  bon = bool(
      not invalidation_touchee
      and not invalidation_proche
      and not tp1_atteint
      and signal_confirme
      and zone_ok
      and (dist_tp1 / dist_stop) >= 0.85
  )
  return {
      "score_mvt": score_mvt,
      "etat_mvt": f"RYTHME {score_mvt}/100 ({ratio_exp:.1f}x)",
      "allure_tp1": f"~{np.clip(dist_tp1 / amp_moy, 0.5, 25.0):.1f} bougies",
      "verdict_timing": (
          "BON MOMENT POUR ENTRER"
          if bon
          else "ATTENDRE REPLI / CONFIRMATION"
      ),
      "bon_moment": bon,
  }


def calculer_probabilites_paliers(
    prix_v,
    entree_v,
    stop_v,
    tp1_v,
    tp2_v,
    tp3_v,
    atr_g,
    score_sens,
    trois_validees,
    aligne_journee,
    aj_auto,
):
  atr_ref = max(atr_g, prix_v * 0.001, 1e-9)
  wins = int(aj_auto.get("wins", 0))
  losses = int(aj_auto.get("losses", 0))
  bonus = (
      (score_sens - 4) * 2.5
      + (6.0 if trois_validees else 0.0)
      + (5.0 if aligne_journee else -4.0)
      + (((wins / (wins + losses)) - 0.55) * 28.0 if (wins + losses) > 0 else 0.0)
  )
  p_entree = int(
      round(
          np.clip(
              84.0 * np.exp(-0.55 * (abs(prix_v - entree_v) / atr_ref)) + 12.0,
              22,
              95,
          )
      )
  )
  p_tp1 = int(
      round(
          np.clip(
              74.0
              * np.exp(-0.28 * max(0.0, abs(tp1_v - entree_v) / atr_ref - 0.35))
              + bonus,
              22,
              92,
          )
      )
  )
  p_tp2 = int(round(np.clip(p_tp1 - 16, 12, 82)))
  p_tp3 = int(round(np.clip(p_tp2 - 15, 6, 72)))
  p_stop = int(round(np.clip(55.0 - bonus * 0.5, 8, 78)))
  return {
      "p_entree": p_entree,
      "p_tp1": p_tp1,
      "p_tp2": p_tp2,
      "p_tp3": p_tp3,
      "p_stop": p_stop,
  }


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
    offset_repere,
):
  aj = obtenir_ajustement_auto(cle_mem)
  tv = st.session_state.trades_virtuels.get(cle_plan)
  source_flux = (
      f"Repère XTB ({offset_repere:+.4f})"
      if offset_repere != 0.0
      else "Yahoo Finance"
  )
  modifie = False

  if tv is None or tv["statut"] in ("GAGNÉ (TP3)", "PERDU (STOP)"):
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
        "source_flux": source_flux,
        "statut": "EN ATTENTE D'ENTRÉE",
        "entree_touchee": False,
        "tp1_ok": False,
        "tp2_ok": False,
        "tp3_ok": False,
        "maj": heure_paris_maintenant(),
    }
    st.session_state.trades_virtuels[cle_plan] = tv

  if tv["est_hausse"]:
    if not tv["entree_touchee"] and (
        prix_v <= tv["entree"] or bas_rapide <= tv["entree"]
    ):
      tv["entree_touchee"] = True
      aj["entries_hits"] += 1
      tv["statut"] = "EN COURS (ENTRÉE TOUCHÉE)"
      modifie = True
    if tv["entree_touchee"]:
      if prix_v >= tv["tp3"] or haut_rapide >= tv["tp3"]:
        tv["statut"] = "GAGNÉ (TP3)"
        aj["wins"] += 1
        aj["dernier_ajustement"] = "TP3 atteint ✓"
        ajouter_entree_journal({
            "Heure": heure_paris_maintenant(),
            "Actif": symbole,
            "Sens": "BUY",
            "Résultat": "GAGNÉ TP3 ✓",
        })
        modifie = True
      elif prix_v <= tv["stop"] or bas_rapide <= tv["stop"]:
        tv["statut"] = "PERDU (STOP)"
        aj["losses"] += 1
        aj["mult_stop_bonus"] = round(
            min(0.60, float(aj["mult_stop_bonus"]) + 0.12), 3
        )
        aj["dernier_ajustement"] = "Stop touché 🛑 → Stop élargi (+0.12)"
        ajouter_entree_journal({
            "Heure": heure_paris_maintenant(),
            "Actif": symbole,
            "Sens": "BUY",
            "Résultat": "PERDU STOP 🛑",
        })
        modifie = True
  else:
    if not tv["entree_touchee"] and (
        prix_v >= tv["entree"] or haut_rapide >= tv["entree"]
    ):
      tv["entree_touchee"] = True
      aj["entries_hits"] += 1
      tv["statut"] = "EN COURS (ENTRÉE TOUCHÉE)"
      modifie = True
    if tv["entree_touchee"]:
      if prix_v <= tv["tp3"] or bas_rapide <= tv["tp3"]:
        tv["statut"] = "GAGNÉ (TP3)"
        aj["wins"] += 1
        aj["dernier_ajustement"] = "TP3 atteint ✓"
        ajouter_entree_journal({
            "Heure": heure_paris_maintenant(),
            "Actif": symbole,
            "Sens": "SELL",
            "Résultat": "GAGNÉ TP3 ✓",
        })
        modifie = True
      elif prix_v >= tv["stop"] or haut_rapide >= tv["stop"]:
        tv["statut"] = "PERDU (STOP)"
        aj["losses"] += 1
        aj["mult_stop_bonus"] = round(
            min(0.60, float(aj["mult_stop_bonus"]) + 0.12), 3
        )
        aj["dernier_ajustement"] = "Stop touché 🛑 → Stop élargi (+0.12)"
        ajouter_entree_journal({
            "Heure": heure_paris_maintenant(),
            "Actif": symbole,
            "Sens": "SELL",
            "Résultat": "PERDU STOP 🛑",
        })
        modifie = True

  if modifie:
    sauvegarder_memoire_disque()
  return {**tv, **aj}


def construire_autres_opportunites(
    prix_v, atr_g, spread_val, liq, est_hausse_principal, repli_info
):
  return [
      f"Repli cible {formater_prix(repli_info['cible_repli'])} | Stop"
      f" {formater_prix(repli_info['stop_repli'])}",
      f"Pivot VWAP ({formater_prix(liq['vwap'])}) :"
      f" {liq['vwap_info']['note_vwap']}",
  ]


config_horizon = {
    "1h (moyen)": {"periode": "2mo", "intervalle": "1h", "mult_stop": 1.15},
    "5m (scalp XTB)": {"periode": "5d", "intervalle": "5m", "mult_stop": 1.00},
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
    "Lecture Journée (1d) vs À l'heure",
    [
        "Option B : Côte à côte (Journée 1d + À l'heure)",
        "Option A : Journée (1d) filtre le sens à l'heure",
    ],
    index=0,
)
horizon_choix = st.sidebar.selectbox(
    "Bougies graphique",
    ["1h (moyen)", "5m (scalp XTB)", "15m (rapide)", "1d (journalier)"],
    index=0,
)
cfg = config_horizon[horizon_choix]
mode_scalp_5m = cfg["intervalle"] == "5m"
chiffres_choix = st.sidebar.selectbox(
    "Bougies chiffres (1m / 5m)", ["1m (vérifié)", "5m (vérifié)"], index=0
)
cfg_rapide = config_chiffres_rapides[chiffres_choix]
contexte_catalyseur = st.sidebar.selectbox(
    "Contexte marché",
    [
        "Neutre (lecture graphique pure)",
        "Impulsion / catalyseur favorable",
        "Pression / catalyseur défavorable",
        "Compression / figure fragile (prudence)",
    ],
    index=0,
)

capture_graph = st.sidebar.file_uploader(
    "Capture graphique",
    type=["png", "jpg", "jpeg", "webp"],
    key="capture_graph_xtb",
)
info_capture = analyser_capture_locale(capture_graph)

df_rapide_apercu = charger_donnees(
    actif_cible, cfg_rapide["periode"], cfg_rapide["intervalle"], min_lignes=20
)
prix_brut_repere = (
    float(df_rapide_apercu["Close"].iloc[-1])
    if df_rapide_apercu is not None and not df_rapide_apercu.empty
    else 0.0
)
ecart_actuel = float(st.session_state.ecarts_reperes.get(actif_cible, 0.0))
cle_input_repere = f"repere_val_{actif_cible}"
if (
    st.session_state.get("repere_actif_courant") != actif_cible
    or cle_input_repere not in st.session_state
):
  st.session_state["repere_actif_courant"] = actif_cible
  st.session_state[cle_input_repere] = float(
      round(prix_brut_repere + ecart_actuel, 4) if prix_brut_repere > 0 else 0.0
  )
prix_repere_saisi = st.sidebar.number_input(
    "Prix repère manuel (XTB — 0 = auto)",
    min_value=0.0,
    step=0.1,
    format="%.4f",
    key=cle_input_repere,
)
col_r1, col_r2 = st.sidebar.columns(2)
if col_r1.button("Caler repère") and prix_repere_saisi > 0 and prix_brut_repere > 0:
  st.session_state.ecarts_reperes[actif_cible] = float(
      prix_repere_saisi - prix_brut_repere
  )
  st.rerun()
if col_r2.button("Reset repère"):
  st.session_state.ecarts_reperes.pop(actif_cible, None)
  st.rerun()

spread_points = st.sidebar.number_input(
    "Spread estimé",
    min_value=0.0,
    value=141.5 if categorie_actif(actif_cible) == "crypto" else 0.5,
    key=f"spread_{actif_cible}",
)
afficher_zones_smc = st.sidebar.checkbox(
    "Afficher zones SMC / Fib", value=True
)
afficher_essais_graph = st.sidebar.checkbox(
    "Afficher entrées / sorties backtest", value=True
)
bloquer_si_ferme = st.sidebar.checkbox(
    "Alerter si marché fermé", value=True
)
filtre_rsi_tendance = st.sidebar.checkbox("Exiger RSI + Tendance", value=False)
verrou_3_bougies = st.sidebar.checkbox("Suivi réactif", value=True)
simuler_3_3 = st.sidebar.checkbox("Test 3/3 bougies", value=False)

reservoir = st.sidebar.number_input(
    "Fonds disponibles (€)", min_value=1.0, value=48.36, step=1.0
)
risque_pct = st.sidebar.slider("Risque / trade (%)", 0.5, 10.0, 1.5, 0.5)
vitesse_sec = st.sidebar.selectbox(
    "Vitesse des chiffres (direct)",
    [2.0, 5.0, 10.0, 0.0],
    format_func=lambda x: "Pause" if x == 0.0 else f"{x:g}s",
    index=0,
)
if st.sidebar.button("🔍 Figer graphique"):
  st.session_state.zoom_pause_active = not st.session_state.zoom_pause_active
  st.rerun()


def analyser_journee_1d(symbole: str, offset_repere: float) -> dict:
  df_1d = charger_donnees(symbole, "1y", "1d", min_lignes=25)
  if df_1d is None or df_1d.empty:
    return {
        "dispo": False,
        "biais_jour": None,
        "sens_txt": "N/A",
        "structure": "—",
        "phase": "—",
        "evenement": "—",
    }
  df_j = df_1d.copy()
  if offset_repere != 0.0:
    for c in ("Open", "High", "Low", "Close"):
      df_j[c] = df_j[c] + offset_repere
  atr_j = float(
      AverageTrueRange(
          high=df_j["High"],
          low=df_j["Low"],
          close=df_j["Close"],
          window=min(14, len(df_j)),
      )
      .average_true_range()
      .iloc[-1]
  )
  smc_j = analyser_structure_smc(df_j, atr_j, float(df_j["Close"].iloc[-1]))
  b = smc_j["biais_structure"]
  return {
      "dispo": True,
      "biais_jour": b,
      "sens_txt": (
          "HAUSSIER"
          if b is True
          else ("BAISSIER" if b is False else "RANGE")
      ),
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
  if df_calc is None or df_calc.empty:
    df_calc = df_graph
  offset = float(st.session_state.ecarts_reperes.get(symbole, 0.0))
  journee_info = analyser_journee_1d(symbole, offset)

  df_g = df_graph.copy()
  df_c = df_calc.copy()
  if offset != 0.0:
    for c in ("Open", "High", "Low", "Close"):
      df_g[c] = df_g[c] + offset
      df_c[c] = df_c[c] + offset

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
  cle_mem = f"{symbole}|{cfg['intervalle']}"
  cle_plan = f"{symbole}|{cfg['intervalle']}|xtb:{round(offset, 2)}"
  aj = obtenir_ajustement_auto(cle_mem)
  bt_info = executer_essais_historiques(cle_mem, df_g, cfg["mult_stop"])

  plan_ex = st.session_state.plans_actifs.get(cle_plan)
  liq = calculer_liquidite_et_structure(
      df_g,
      prix_g,
      atr_g,
      sens_precedent=bool(plan_ex["est_hausse"]) if plan_ex else None,
  )

  hausse_b, bougies_val, trois_val = evaluer_3_bougies_persistant(
      df_g,
      liq["sens_brut"],
      liq["retournement_rapide"],
      liq["ema_21"],
      liq["ema_50"],
      liq["rsi_act"],
      filtre_rsi_tendance,
      verrou_3_bougies,
      simuler_3_3,
  )

  biais_j = journee_info["biais_jour"]
  aligne_journee = True if biais_j is None else (bool(biais_j) == bool(hausse_b))
  if mode_journee.startswith("Option A") and biais_j is not None:
    if not aligne_journee and not liq["retournement_rapide"] and not trois_val:
      hausse_b = bool(biais_j)
      aligne_journee = True

  dist_s = max(
      atr_g * max(0.5, cfg["mult_stop"] + float(aj["mult_stop_bonus"])),
      prix_v * 0.0025,
  )
  entree_v, etat_entree, tp1_v = calculer_entree_et_tp1_bougie(
      hausse_b,
      prix_v,
      atr_g,
      spread_val,
      liq,
      dist_s,
      df_c,
      marge_bonus=float(aj["marge_entree_bonus"]),
      mode_scalp_5m=mode_scalp_5m,
  )

  pas = max(atr_g * (0.65 if mode_scalp_5m else 0.85), prix_v * 0.003)
  tp2_v = tp1_v + pas if hausse_b else max(0.0001, tp1_v - pas)
  tp3_v = tp2_v + pas if hausse_b else max(0.0001, tp2_v - pas)
  stop_v = max(0.0001, entree_v - dist_s) if hausse_b else entree_v + dist_s
  direction_txt = (
      "SCÉNARIO BUY (HAUSSE) → ACHETER"
      if hausse_b
      else "SCÉNARIO SELL (BAISSE) → VENDRE"
  )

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
      "limite": tp1_v,
      "stop": stop_v,
      "direction": direction_txt,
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
      offset,
  )
  repli_info = evaluer_et_suivre_repli(
      cle_plan,
      cle_mem,
      symbole,
      hausse_b,
      prix_v,
      float(df_c["High"].iloc[-3:].max()),
      float(df_c["Low"].iloc[-3:].min()),
      stop_v,
      tp1_v,
      atr_g,
      liq,
      df_c,
      aj,
  )
  signal_confirme = bool(trois_val or liq["retournement_rapide"])
  timing_info = evaluer_mouvement_et_timing(
      df_c,
      prix_v,
      entree_v,
      stop_v,
      tp1_v,
      atr_g,
      hausse_b,
      liq["compression_active"],
      signal_confirme,
      inv_touchee,
      False,
      tp1_atteint,
  )
  risque_v = reservoir * (risque_pct / 100.0)
  risque_u = max(abs(entree_v - stop_v), 1e-9)

  return {
      "df": df_g,
      "df_calc": df_c,
      "source_chiffres_txt": cfg_rapide["intervalle"],
      "journee_info": journee_info,
      "alignement_txt": (
          "ALIGNÉ AVEC LA JOURNÉE (1d)"
          if aligne_journee
          else "À CONTRE-SENS (1d)"
      ),
      "prix": prix_v,
      "dernier_chgt_brut": heure_paris_maintenant(),
      "offset_repere": offset,
      "spread_val": spread_val,
      "contexte_txt": contexte_txt,
      "heure_bougie": pd.Timestamp(df_c.index[-1]).strftime("%d/%m %H:%M"),
      "entree": entree_v,
      "etat_entree_txt": etat_entree,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "limite": tp1_v,
      "stop": stop_v,
      "qte": risque_v / risque_u,
      "risque_eur": risque_v,
      "gain_eur": risque_v
      * (max(0.0, abs(tp1_v - entree_v) - spread_val) / risque_u),
      "est_hausse": hausse_b,
      "direction": direction_txt,
      "signal_confirme": signal_confirme,
      "statut_confirmation": (
          "SIGNAL CONFIRMÉ" if signal_confirme else "À SURVEILLER"
      ),
      "invalidation": f"Stop à {formater_prix(stop_v)}",
      "invalidation_touchee": inv_touchee,
      "invalidation_proche": False,
      "tp1_atteint": tp1_atteint,
      "tp2_atteint": False,
      "tp3_franchi": tp3_franchi,
      "recalibre_apres_stop": False,
      "etat_niveaux_txt": (
          f"TP1: {'✓' if tp1_atteint else '⏳'} | TP3:"
          f" {'✓' if tp3_franchi else '⏳'}"
      ),
      "note_paliers": "Ancré 1h + garde-fou spread",
      "bougies_validees": bougies_val,
      "trois_validees": trois_validees,
      "scenario_favori": (
          f"{direction_txt} — E {formater_prix(entree_v)} → TP1"
          f" {formater_prix(tp1_v)} → TP3 {formater_prix(tp3_v)} | SL"
          f" {formater_prix(stop_v)}"
      ),
      "scenarios": [
          f"Entrée {formater_prix(entree_v)} → TP1 {formater_prix(tp1_v)} →"
          f" TP3 {formater_prix(tp3_v)}",
          f"Invalidation : {formater_prix(stop_v)}",
      ],
      "liq": liq,
      "visuel_info": estimer_biais_visuel_graphique(df_g, atr_g),
      "suivi_virtuel": suivi_virtuel,
      "repli_info": repli_info,
      "probas": calculer_probabilites_paliers(
          prix_v,
          entree_v,
          stop_v,
          tp1_v,
          tp2_v,
          tp3_v,
          atr_g,
          liq["score_hausse"] if hausse_b else liq["score_baisse"],
          trois_val,
          aligne_journee,
          suivi_virtuel,
      ),
      "timing_info": timing_info,
      "bt_info": bt_info,
      "autres_opp": construire_autres_opportunites(
          prix_v, atr_g, spread_val, liq, hausse_b, repli_info
      ),
  }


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
    calc_sym = calculer_actif_auto(
        sym, sp_sym, contexte_catalyseur, mode_lecture_journee
    )
    if calc_sym is None:
      calc_sym = st.session_state.dernier_calcul_actif.get(sym)
    if calc_sym is not None:
      st.session_state.dernier_calcul_actif[sym] = calc_sym
      resultats[sym] = calc_sym
  return resultats


def evaluer_action_graphique(cible_courante: dict) -> dict:
  est_hausse = bool(cible_courante["est_hausse"])
  sens_txt = "ACHETER (BUY)" if est_hausse else "VENDRE (SELL)"
  t_info = cible_courante.get("timing_info", {})
  sv = cible_courante.get("suivi_virtuel", {})
  statut_sv = str(sv.get("statut", ""))

  if cible_courante.get("invalidation_touchee") or "PERDU" in statut_sv:
    return {
        "action": "PERDU / STOP",
        "couleur": "#ef4444",
        "short": "PERDU",
        "symbole_pt": "x",
    }
  if cible_courante.get("tp3_franchi") or "GAGNÉ" in statut_sv:
    return {
        "action": "GAGNÉ (TP3 ✓)",
        "couleur": "#10b981",
        "short": "GAGNÉ",
        "symbole_pt": "star",
    }
  if t_info.get("bon_moment") and cible_courante.get("signal_confirme"):
    return {
        "action": f"FAIRE : {sens_txt}",
        "couleur": "#10b981",
        "short": "BUY" if est_hausse else "SELL",
        "symbole_pt": "triangle-up" if est_hausse else "triangle-down",
    }
  return {
      "action": f"ATTENDRE ({sens_txt})",
      "couleur": "#f59e0b",
      "short": "ATTENDRE",
      "symbole_pt": "diamond",
  }


def afficher_chiffres_live() -> dict:
  tous_calculs = mettre_a_jour_tous_actifs_en_arriere_plan()
  cible_courante = tous_calculs.get(actif_cible)
  if cible_courante is None:
    st.error(f"Impossible de charger les bougies pour {actif_cible}.")
    st.stop()

  dt_actuel = maintenant_paris()
  marche_info = statut_marche_actif(actif_cible, dt_actuel)
  p_actif = profil_actif(actif_cible)
  j_info = cible_courante["journee_info"]
  liq_info = cible_courante["liq"]
  est_hausse = bool(cible_courante["est_hausse"])
  prix_act = cible_courante["prix"]
  entree_auto = cible_courante["entree"]
  tp1_auto = cible_courante["tp1"]
  tp2_auto = cible_courante["tp2"]
  tp3_auto = cible_courante["tp3"]
  stop_auto = cible_courante["stop"]
  sv = cible_courante["suivi_virtuel"]
  ri = cible_courante["repli_info"]
  probas = cible_courante["probas"]
  t_info = cible_courante["timing_info"]
  bt_info = cible_courante["bt_info"]

  st.markdown(
      f"### 📊 {p_actif['nom']} ({actif_cible}) — {formater_prix(prix_act)} "
      f"| 🕒 {heure_paris_maintenant()}",
      unsafe_allow_html=True,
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
      f"""
      <div class="{classe_timing}">
        ⏱️ <b>Timing :</b> {t_info['verdict_timing']} | 🧪 <b>Backtest ({bt_info['essais']}) :</b> TP1 {bt_info['tp1_pct']}% / Stop {bt_info['stop_pct']}%
      </div>
      """,
      unsafe_allow_html=True,
  )

  st.markdown(
      f"""
      <div class="box-dual">
        🗓️ <b>Journée (1d) :</b> {j_info['sens_txt']} ({j_info['structure']}) |
        ⏱️ <b>{horizon_choix} :</b> {cible_courante['alignement_txt']} |
        🤖 <b>Bilan :</b> {sv['wins']}W / {sv['losses']}L ({sv['statut']})
      </div>
      """,
      unsafe_allow_html=True,
  )

  tag_html = (
      f'<span class="tag-up">▲ {cible_courante["direction"]}</span>'
      if est_hausse
      else f'<span class="tag-down">▼ {cible_courante["direction"]}</span>'
  )
  st.markdown(
      f"""
      <div class="box-signal">
        {tag_html} <b>{liq_info['structure_txt']}</b>
        <div class="chips">
          <div class="chip">🎯 <b>Entrée ({probas['p_entree']}%) :</b> {formater_prix(entree_auto)}</div>
          <div class="chip">🛑 <b>Stop ({probas['p_stop']}%) :</b> {formater_prix(stop_auto)}</div>
          <div class="chip">🎯 <b>TP1 ({probas['p_tp1']}%) :</b> {formater_prix(tp1_auto)}</div>
          <div class="chip">🔁 <b>TP2 ({probas['p_tp2']}%) :</b> {formater_prix(tp2_auto)}</div>
          <div class="chip">⚡ <b>TP3 ({probas['p_tp3']}%) :</b> {formater_prix(tp3_auto)}</div>
          <div class="chip">⚖️ <b>VWAP :</b> {formater_prix(liq_info['vwap'])}</div>
        </div>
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
  st.markdown(
      f"""
      <div class="box-liq">
        🔴 <b>BSL :</b> {bsl_html} | 🟢 <b>SSL :</b> {ssl_html}<br/>
        💡 {" • ".join(cible_courante["autres_opp"])}
      </div>
      """,
      unsafe_allow_html=True,
  )

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Prix direct", formater_prix(prix_act))
  m2.metric("TP1", formater_prix(tp1_auto), f"+{cible_courante['gain_eur']:.2f} €")
  m3.metric(
      "Stop",
      formater_prix(stop_auto),
      f"-{cible_courante['risque_eur']:.2f} €",
      delta_color="inverse",
  )
  m4.metric("Taille auto", f"{cible_courante['qte']:.4f}")
  return cible_courante


def afficher_graphique_seul(cible_courante: dict) -> None:
  df_cible = cible_courante["df"]
  liq_info = cible_courante["liq"]
  est_hausse = bool(cible_courante["est_hausse"])
  prix_act = cible_courante["prix"]
  entree_auto = cible_courante["entree"]
  tp1_auto = cible_courante["tp1"]
  tp3_auto = cible_courante["tp3"]
  stop_auto = cible_courante["stop"]
  bt_info = cible_courante.get("bt_info", {})
  act = evaluer_action_graphique(cible_courante)

  titre_propre = (
      f"{actif_cible} ({cfg['intervalle']}) • <b>{act['action']}</b> •"
      f" {liq_info['figure_txt']}<br>"
      f"<span style='font-size:12px;color:#cbd5e1;'>"
      f"Entrée: {formater_prix(entree_auto)} | TP1: {formater_prix(tp1_auto)}"
      f" | TP3: {formater_prix(tp3_auto)} | SL: {formater_prix(stop_auto)}"
      f" | Gain visé: +{cible_courante['gain_eur']:.2f}€</span>"
  )

  fig = make_subplots(
      rows=2,
      cols=1,
      shared_xaxes=True,
      vertical_spacing=0.09,
      row_heights=[0.76, 0.24],
      subplot_titles=(titre_propre, "RSI (14)"),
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

  if afficher_essais_graph and bt_info.get("marqueurs"):
    mx_ok = [m["x"] for m in bt_info["marqueurs"] if m["issue"] == "GAGNÉ"]
    my_ok = [m["y"] for m in bt_info["marqueurs"] if m["issue"] == "GAGNÉ"]
    sx_ok = [
        m["sortie_x"] for m in bt_info["marqueurs"] if m["issue"] == "GAGNÉ"
    ]
    sy_ok = [
        m["sortie_y"] for m in bt_info["marqueurs"] if m["issue"] == "GAGNÉ"
    ]
    mx_ko = [m["x"] for m in bt_info["marqueurs"] if m["issue"] == "PERDU"]
    my_ko = [m["y"] for m in bt_info["marqueurs"] if m["issue"] == "PERDU"]
    sx_ko = [
        m["sortie_x"] for m in bt_info["marqueurs"] if m["issue"] == "PERDU"
    ]
    sy_ko = [
        m["sortie_y"] for m in bt_info["marqueurs"] if m["issue"] == "PERDU"
    ]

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
          name="EMA 9",
          line=dict(width=1.3, color="#38bdf8"),
      ),
      row=1,
      col=1,
  )
  fig.add_trace(
      go.Scatter(
          x=df_cible.index,
          y=df_cible["VWAP"],
          name="VWAP",
          line=dict(width=1.4, color="#22d3ee", dash="dot"),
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
        line_width=1.4,
        line_color="#60a5fa",
        annotation_text="ENTRÉE",
        annotation_position="left",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=tp1_auto,
        line_dash="dash",
        line_width=1.5,
        line_color="#34d399",
        annotation_text="TP1",
        annotation_position="right",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=stop_auto,
        line_dash="dash",
        line_width=1.5,
        line_color="#f87171",
        annotation_text="SL",
        annotation_position="right",
        row=1,
        col=1,
    )

  x_proj = [
      df_cible.index[-1],
      df_cible.index[-1] + pas_temps * 3,
      df_cible.index[-1] + pas_temps * 6,
      df_cible.index[-1] + pas_temps * 9,
  ]
  y_proj = [
      prix_act,
      float(cible_courante["repli_info"]["point_retest_graph"]),
      float(tp1_auto),
      float(tp3_auto),
  ]
  fig.add_trace(
      go.Scatter(
          x=x_proj,
          y=y_proj,
          mode="lines",
          name="Projection",
          line=dict(color="#38bdf8" if est_hausse else "#f87171", width=2.4),
      ),
      row=1,
      col=1,
  )

  fig.add_trace(
      go.Scatter(
          x=[df_cible.index[-1]],
          y=[prix_act],
          mode="markers",
          name=f"Verdict: {act['short']}",
          marker=dict(
              symbol=act["symbole_pt"], size=13, color=act["couleur"]
          ),
      ),
      row=1,
      col=1,
  )

  fig.add_trace(
      go.Scatter(
          x=df_cible.index,
          y=df_cible["RSI_14"],
          name="RSI",
          line=dict(color="#c084fc", width=1.6),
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
  fig.update_layout(
      template="plotly_dark",
      paper_bgcolor="#0b0f17",
      plot_bgcolor="#111827",
      height=620,
      xaxis_rangeslider_visible=False,
      hovermode="x unified",
      uirevision=f"lock_{actif_cible}_{horizon_choix}",
      legend=dict(
          orientation="h",
          yanchor="bottom",
          y=1.08,
          xanchor="left",
          x=0,
          font=dict(size=10),
      ),
      margin=dict(t=110, r=60, l=20, b=40),
  )
  st.plotly_chart(
      fig,
      use_container_width=True,
      key=f"chart_{actif_cible}_{horizon_choix}",
      config={"scrollZoom": True, "displayModeBar": False},
  )


def afficher_journal_virtuel() -> None:
  with st.expander(
      "🤖 Journal virtuel, essais backtest & mémoire disque", expanded=False
  ):
    if st.session_state.journal_virtuel:
      st.dataframe(
          pd.DataFrame(st.session_state.journal_virtuel),
          use_container_width=True,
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
            <tr><td><b>BUY / SELL</b></td><td>Achat / Vente</td></tr>
            <tr><td><b>TP1 / TP3</b></td><td>Objectifs de prise de profit</td></tr>
            <tr><td><b>SL</b></td><td>Stop-Loss (invalidation)</td></tr>
            <tr><td><b>BSL / SSL</b></td><td>Liquidité haute / basse</td></tr>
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
if donnees_graph is not None:
  afficher_graphique_seul(donnees_graph)

afficher_journal_virtuel()
afficher_lexique_sigles()
