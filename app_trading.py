from datetime import datetime, time
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf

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
      .tag-up { display: inline-block; background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid #10b981; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
      .tag-down { display: inline-block; background: rgba(239, 68, 68, 0.2); color: #f87171; border: 1px solid #ef4444; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; }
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
        "focus": "BTC : sens aligné sur la structure, l'ancrage 1h et le mouvement récent.",
    }
  if cat == "or":
    return {
        "nom": "Or (GC=F)",
        "focus": "Or : sens aligné sur le graphique + ancrage 1h, CRT-D-H/L, OB H1/H4, $$$ et Fib 0.5–0.786.",
    }
  return {
      "nom": "Pétrole Brent (BZ=F)",
      "focus": "Pétrole : sens aligné sur le graphique + ancrage 1h, avec suivi des paliers TP1→TP3.",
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
          "detail": "Pré-ouverture 00:00 - 04:00 puis négociation standard 04:00 - 00:00.",
      }
    return {
        "ouvert": True,
        "label": "NÉGOCIATION STANDARD BTC / CRYPTO (04:00 - 00:00)",
        "detail": "Séance standard 04:00 - 00:00.",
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
        "detail": "Coupure journalière du marché.",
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


def _dessiner_fleche(
    draw, x0: int, y0: int, x1: int, y1: int, color: tuple, width: int = 5
) -> None:
  draw.line([(x0, y0), (x1, y1)], fill=color, width=width)
  angle = math.atan2(y1 - y0, x1 - x0)
  head_len = max(18, width * 4)
  for side in (-1, 1):
    hx = int(x1 - head_len * math.cos(angle + side * 0.48))
    hy = int(y1 - head_len * math.sin(angle + side * 0.48))
    draw.line([(x1, y1), (hx, hy)], fill=color, width=width)


def annoter_capture_xtb(
    img: Image.Image,
    biais: int,
    pct_vert: float,
    plan_visuel: dict | None = None,
) -> Image.Image:
  canvas = img.copy().convert("RGBA")
  w, h = canvas.size
  overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
  draw = ImageDraw.Draw(overlay)

  if biais == 1:
    col_main = (16, 185, 129, 240)
    col_zone = (16, 185, 129, 45)
    sens_txt = "SUITE PROBABLE : BUY (HAUSSE)"
  elif biais == -1:
    col_main = (239, 68, 68, 240)
    col_zone = (239, 68, 68, 45)
    sens_txt = "SUITE PROBABLE : SELL (BAISSE)"
  else:
    col_main = (245, 158, 11, 240)
    col_zone = (245, 158, 11, 40)
    sens_txt = "SUITE PROBABLE : RANGE / ATTENTE"

  x_start = int(w * 0.50)
  x_end = int(w * 0.86)
  x_right = int(w * 0.94)

  draw.rectangle(
      [x_start, int(h * 0.14), x_right, int(h * 0.86)],
      fill=col_zone,
      outline=col_main,
      width=2,
  )

  # Positions verticales relatives des 5 niveaux (ENTRÉE, SL, TP1, TP2, TP3)
  if biais == -1:
    y_tp3 = int(h * 0.82)
    y_tp2 = int(h * 0.73)
    y_tp1 = int(h * 0.64)
    y_entry = int(h * 0.48)
    y_sl = int(h * 0.24)
    y_target = y_tp3
  else:
    y_tp3 = int(h * 0.20)
    y_tp2 = int(h * 0.31)
    y_tp1 = int(h * 0.42)
    y_entry = int(h * 0.58)
    y_sl = int(h * 0.80)
    y_target = y_tp3

  niveaux_dessin = [
      ("TP3", y_tp3, (16, 185, 129, 240), "tp3"),
      ("TP2", y_tp2, (52, 211, 153, 230), "tp2"),
      ("TP1", y_tp1, (110, 231, 183, 230), "tp1"),
      ("ENTRÉE", y_entry, (96, 165, 250, 245), "entree"),
      ("SL", y_sl, (248, 113, 113, 245), "stop"),
  ]

  font = ImageFont.load_default()
  for label, y_pos, col_lvl, cle_val in niveaux_dessin:
    style_dash = label in ("TP2", "TP3")
    if style_dash:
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
    draw.rectangle(
        [x_start + 4, max(14, y_pos - 16), x_start + 132, max(30, y_pos - 2)],
        fill=(11, 15, 23, 215),
        outline=col_lvl,
        width=1,
    )
    draw.text(
        (x_start + 8, max(15, y_pos - 15)),
        txt_lvl,
        fill=col_lvl,
        font=font,
    )

  # Flèche de projection de l'ENTRÉE vers TP3 (la suite probable)
  x_mid = int((x_start + x_end) * 0.5)
  y_mid = int((y_entry + y_target) * 0.5)
  arrow_w = max(4, int(min(w, h) * 0.006))
  draw.line([(x_start, y_entry), (x_mid, y_mid)], fill=col_main, width=arrow_w)
  _dessiner_fleche(
      draw, x_mid, y_mid, x_end, y_target, col_main, width=arrow_w
  )

  # Bandeau d'explication en haut de la photo
  box_h = max(50, int(h * 0.10))
  draw.rectangle(
      [12, 12, w - 12, 12 + box_h],
      fill=(11, 15, 23, 228),
      outline=col_main,
      width=2,
  )

  if plan_visuel:
    ligne1 = (
        f"{sens_txt} | Prix {formater_prix(plan_visuel['prix'])} | Entrée"
        f" {formater_prix(plan_visuel['entree'])} | SL"
        f" {formater_prix(plan_visuel['stop'])}"
    )
    ligne2 = (
        f"TP1 {formater_prix(plan_visuel['tp1'])} -> TP2"
        f" {formater_prix(plan_visuel['tp2'])} -> TP3"
        f" {formater_prix(plan_visuel['tp3'])} | {plan_visuel['explication']}"
    )
  else:
    ligne1 = f"{sens_txt} ({pct_vert:.0f}% bougies vertes)"
    ligne2 = "Niveaux synchronisés : ENTRÉE, SL, TP1, TP2, TP3"

  draw.text((24, 20), ligne1, fill=(241, 245, 249, 255), font=font)
  draw.text((24, 38), ligne2, fill=(148, 163, 184, 255), font=font)

  return Image.alpha_composite(canvas, overlay).convert("RGB")


def analyser_capture_locale(
    fichier_img, plan_visuel: dict | None = None
) -> dict | None:
  if fichier_img is None:
    return None
  try:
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
      biais, pct_vert, resume = 0, 50.0, "Capture neutre"
    else:
      pct_vert = (px_verts / total) * 100.0
      if pct_vert >= 56.0:
        biais, resume = 1, f"Haussière ({pct_vert:.0f}%)"
      elif pct_vert <= 44.0:
        biais, resume = -1, f"Baissière ({100 - pct_vert:.0f}%)"
      else:
        biais, resume = 0, f"Équilibrée ({pct_vert:.0f}%)"

    img_annotee = annoter_capture_xtb(img, biais, pct_vert, plan_visuel)
    return {
        "biais": biais,
        "pct_vert": pct_vert,
        "resume": resume,
        "image_annotee": img_annotee,
    }
  except Exception:
    return {
        "biais": 0,
        "pct_vert": 50.0,
        "resume": "Capture neutre",
        "image_annotee": None,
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
        "dernier_ajustement": "Apprentissage continu actif",
    }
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


def analyser_anatomie_bougies(df: pd.DataFrame) -> dict:
  if df is None or len(df) < 3:
    return {"lecture_bougie": "Neutre", "biais_bougie": 0}
  idx_ref = -2 if len(df) >= 4 else -1
  o_v, h_v, l_v, c_v = (
      float(df["Open"].iloc[idx_ref]),
      float(df["High"].iloc[idx_ref]),
      float(df["Low"].iloc[idx_ref]),
      float(df["Close"].iloc[idx_ref]),
  )
  ratio = min(100.0, (abs(c_v - o_v) / max(h_v - l_v, 1e-9)) * 100.0)
  if c_v >= o_v and ratio >= 60.0:
    return {"lecture_bougie": f"Haussière ({ratio:.0f}%)", "biais_bougie": 2}
  if c_v < o_v and ratio >= 60.0:
    return {"lecture_bougie": f"Baissière ({ratio:.0f}%)", "biais_bougie": -2}
  return {"lecture_bougie": f"Indécision ({ratio:.0f}%)", "biais_bougie": 0}


def calculer_vwap_serie(df: pd.DataFrame, fenetre: int = 24) -> pd.Series:
  tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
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
  rh = sum(
      1
      for i in range(1, len(closes))
      if highs[i] >= vwaps[i] - tol and closes[i] < vwaps[i] - tol * 0.15
  )
  rb = sum(
      1
      for i in range(1, len(closes))
      if lows[i] <= vwaps[i] + tol and closes[i] > vwaps[i] + tol * 0.15
  )
  return {
      "rejets_haut": rh,
      "rejets_bas": rb,
      "note_vwap": (
          f"{rh} rejets VWAP"
          if rh >= 2
          else (f"{rb} rebonds VWAP" if rb >= 2 else "Surveillance VWAP")
      ),
  }


def detecter_orderblocks(
    df: pd.DataFrame, prix_act: float, atr_v: float
) -> dict:
  if df is None or len(df) < 6:
    return {"demand": None, "supply": None}
  opens, highs, lows, closes = (
      df["Open"].to_numpy(dtype=float),
      df["High"].to_numpy(dtype=float),
      df["Low"].to_numpy(dtype=float),
      df["Close"].to_numpy(dtype=float),
  )
  demand = supply = None
  seuil = max(atr_v * 0.85, prix_act * 0.0025)
  for i in range(len(df) - 3, max(1, len(df) - 55), -1):
    if (
        demand is None
        and closes[i] < opens[i]
        and float(np.max(highs[i + 1 : min(len(df), i + 4)])) - lows[i] >= seuil
    ):
      demand = {"bas": float(lows[i]), "haut": float(max(opens[i], highs[i]))}
    if (
        supply is None
        and closes[i] > opens[i]
        and highs[i] - float(np.min(lows[i + 1 : min(len(df), i + 4)])) >= seuil
    ):
      supply = {"bas": float(min(opens[i], lows[i])), "haut": float(highs[i])}
    if demand and supply:
      break
  return {"demand": demand, "supply": supply}


def calculer_zone_fib_equilibre(df: pd.DataFrame, prix_act: float) -> dict:
  if df is None or len(df) < 10:
    return {"eq_50": prix_act, "fib_618": prix_act * 0.995}
  fen = df.tail(min(len(df), 60))
  swing_low, swing_high = float(fen["Low"].min()), float(fen["High"].max())
  amp = max(swing_high - swing_low, 1e-9)
  return {
      "eq_50": swing_low + 0.50 * amp,
      "fib_618": swing_high - 0.618 * amp,
  }


def analyser_structure_smc(
    df: pd.DataFrame, atr_v: float, prix_act: float
) -> dict:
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
  structure_label = "Range (EQH / EQL)"
  biais_structure = None
  evenement_smc = "Surveillance BOS / CHoCH"
  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    h_prev, h_last = float(highs[pics_idx[-2]]), float(highs[pics_idx[-1]])
    l_prev, l_last = float(lows[creux_idx[-2]]), float(lows[creux_idx[-1]])
    if h_last > h_prev and l_last > l_prev:
      structure_label = "Haussière (HH / HL)"
      biais_structure = True
      evenement_smc = f"BOS / HH {formater_prix(h_last)}"
    elif h_last < h_prev and l_last < l_prev:
      structure_label = "Baissière (LH / LL)"
      biais_structure = False
      evenement_smc = f"BOS / LL {formater_prix(l_last)}"
  return {
      "pics_idx": pics_idx,
      "creux_idx": creux_idx,
      "structure_label": structure_label,
      "biais_structure": biais_structure,
      "evenement_smc": evenement_smc,
      "cassure_structure_validee": False,
      "phase_cycle": "Expansion" if n >= 6 else "Range",
  }


def calculer_liquidite_et_structure(
    df: pd.DataFrame, prix_act: float, atr_v: float
) -> dict:
  highs, lows, closes, opens = (
      df["High"].to_numpy(dtype=float),
      df["Low"].to_numpy(dtype=float),
      df["Close"].to_numpy(dtype=float),
      df["Open"].to_numpy(dtype=float),
  )
  n = len(df)
  smc = analyser_structure_smc(df, atr_v, prix_act)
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
  vwap_info = detecter_rejets_vwap(df, vwap_serie, atr_v)
  anat = analyser_anatomie_bougies(df)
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
  sens_brut = (
      bool(smc["biais_structure"])
      if smc["biais_structure"] is not None
      else (score_h >= score_b)
  )
  comp = bool(
      (float(np.max(highs[-7:-1]) - np.min(lows[-7:-1])) < atr_v * 1.45)
      if n >= 7
      else False
  )
  figure_txt = detecter_figure_chartiste(df)
  return {
      "bsl": bsl,
      "ssl": ssl,
      "obs": detecter_orderblocks(df, prix_act, atr_v),
      "fib_info": calculer_zone_fib_equilibre(df, prix_act),
      "vwap": float(vwap_serie.iloc[-1]),
      "vwap_info": vwap_info,
      "structure_label": smc["structure_label"],
      "biais_structure": smc["biais_structure"],
      "figure_txt": figure_txt,
      "lecture_bougie": anat["lecture_bougie"],
      "sens_brut": sens_brut,
      "retournement_rapide": abs(score_h - score_b) >= 2,
      "compression_active": comp,
      "score_hausse": score_h,
      "score_baisse": score_b,
      "ema_21": ema_21,
      "ema_50": ema_50,
      "rsi_act": rsi_act,
      "structure_txt": f"{smc['structure_label']} | {figure_txt}",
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
    hausse_b, prix_v, atr_g, spread_val, liq, dist_s, df_ref
):
  highs = df_ref["High"].to_numpy(dtype=float)
  lows = df_ref["Low"].to_numpy(dtype=float)
  opens = df_ref["Open"].to_numpy(dtype=float)
  h_act = max(float(highs[-1]), float(opens[-1]), prix_v)
  l_act = min(float(lows[-1]), float(opens[-1]), prix_v)
  amp = max(h_act - l_act, atr_g * 0.25)
  if hausse_b:
    entree = max(
        0.0001, min(float(opens[-1]), h_act - amp * 0.35, l_act) + spread_val
    )
    cibles = [x for x in liq["bsl"] if x > entree + atr_g * 0.25]
    tp1 = min(cibles) if cibles else entree + max(atr_g * 0.65, prix_v * 0.0022)
    return entree, tp1
  entree = max(0.0001, max(float(opens[-1]), l_act + amp * 0.35, h_act))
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
        "sens": "BUY" if est_hausse else "SELL",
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
          "Sens": "BUY",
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
          "Sens": "BUY",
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
          "Sens": "SELL",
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
          "Sens": "SELL",
          "Résultat": "PERDU STOP 🛑",
      })
      sauvegarder_memoire_disque()
  return {**tv, **aj}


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
horizon_choix = st.sidebar.selectbox(
    "Bougies graphique",
    ["1h (moyen)", "5m (scalp XTB)", "15m (rapide)", "1d (journalier)"],
    0,
)
cfg = config_horizon[horizon_choix]
chiffres_choix = st.sidebar.selectbox(
    "Bougies chiffres", ["1m (vérifié)", "5m (vérifié)"], 0
)
cfg_rapide = config_chiffres_rapides[chiffres_choix]
contexte_catalyseur = st.sidebar.selectbox(
    "Contexte marché",
    [
        "Neutre",
        "Impulsion favorable",
        "Pression défavorable",
        "Compression fragile",
    ],
    0,
)

capture_graph = st.sidebar.file_uploader(
    "Capture graphique XTB",
    type=["png", "jpg", "jpeg", "webp"],
    key="capture_graph_xtb",
)
aligner_photo = st.sidebar.checkbox(
    "Aligner le sens sur la photo XTB", value=True
)
apercu_photo = analyser_capture_locale(capture_graph)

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
    "Prix repère manuel (XTB)",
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
afficher_zones_smc = st.sidebar.checkbox("Afficher zones SMC / Fib", value=True)
afficher_essais_graph = st.sidebar.checkbox(
    "Afficher entrées / sorties backtest", value=True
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


def analyser_journee_1d(symbole: str, offset_repere: float) -> dict:
  df_1d = charger_donnees(symbole, "1y", "1d", min_lignes=25)
  if df_1d is None or df_1d.empty:
    return {"biais_jour": None, "sens_txt": "N/A", "structure": "—"}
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
      "biais_jour": b,
      "sens_txt": (
          "HAUSSIER"
          if b is True
          else ("BAISSIER" if b is False else "RANGE")
      ),
      "structure": smc_j["structure_label"],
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
  liq = calculer_liquidite_et_structure(df_g, prix_g, atr_g)

  hausse_b, bougies_val, trois_val = evaluer_3_bougies_persistant(
      df_g, liq["sens_brut"], simuler_3_3
  )
  photo_appliquee = False
  if (
      symbole == actif_cible
      and aligner_photo
      and apercu_photo is not None
      and apercu_photo["biais"] != 0
  ):
    hausse_b = apercu_photo["biais"] == 1
    photo_appliquee = True

  trois_validees = bool(trois_val)

  biais_j = journee_info["biais_jour"]
  aligne_journee = True if biais_j is None else (bool(biais_j) == bool(hausse_b))
  if mode_journee.startswith("Option A") and biais_j is not None:
    if not aligne_journee and not liq["retournement_rapide"] and not trois_validees:
      hausse_b = bool(biais_j)
      aligne_journee = True

  dist_s = max(
      atr_g * max(0.5, cfg["mult_stop"] + float(aj["mult_stop_bonus"])),
      prix_v * 0.0025,
  )
  entree_v, tp1_v = calculer_entree_et_tp1_bougie(
      hausse_b, prix_v, atr_g, spread_val, liq, dist_s, df_c
  )
  pas = max(atr_g * 0.75, prix_v * 0.003)
  tp2_v = tp1_v + pas if hausse_b else max(0.0001, tp1_v - pas)
  tp3_v = tp2_v + pas if hausse_b else max(0.0001, tp2_v - pas)
  stop_v = max(0.0001, entree_v - dist_s) if hausse_b else entree_v + dist_s
  direction_txt = (
      "SCÉNARIO BUY → ACHETER" if hausse_b else "SCÉNARIO SELL → VENDRE"
  )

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
  signal_confirme = bool(trois_validees or liq["retournement_rapide"])
  risque_v = reservoir * (risque_pct / 100.0)
  risque_u = max(abs(entree_v - stop_v), 1e-9)
  return {
      "df": df_g,
      "journee_info": journee_info,
      "alignement_txt": "ALIGNÉ (1d)" if aligne_journee else "CONTRE-SENS (1d)",
      "photo_appliquee": photo_appliquee,
      "prix": prix_v,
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
      "invalidation_touchee": inv_touchee,
      "tp1_atteint": tp1_atteint,
      "tp3_franchi": tp3_franchi,
      "bougies_validees": bougies_val,
      "trois_validees": trois_validees,
      "liq": liq,
      "suivi_virtuel": suivi_virtuel,
      "timing_info": {
          "bon_moment": bool(
              signal_confirme and not inv_touchee and not tp1_atteint
          ),
          "verdict_timing": (
              "BON MOMENT D'ENTRÉE"
              if (signal_confirme and not inv_touchee and not tp1_atteint)
              else "ATTENDRE CONFIRMATION / REPLI"
          ),
      },
      "bt_info": bt_info,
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


def afficher_capture_annotee(cible_courante: dict) -> None:
  if capture_graph is None:
    return
  est_hausse = bool(cible_courante["est_hausse"])
  plan_vis = {
      "prix": cible_courante["prix"],
      "entree": cible_courante["entree"],
      "stop": cible_courante["stop"],
      "tp1": cible_courante["tp1"],
      "tp2": cible_courante["tp2"],
      "tp3": cible_courante["tp3"],
      "explication": (
          f"{'Flèche vers TP3' if est_hausse else 'Flèche vers TP3'} •"
          f" {cible_courante['timing_info']['verdict_timing']}"
      ),
  }
  info_photo = analyser_capture_locale(capture_graph, plan_vis)
  if info_photo and info_photo.get("image_annotee") is not None:
    st.markdown("### 🖼️ Ta capture XTB annotée (ENTRÉE, SL, TP1, TP2, TP3)")
    st.image(
        info_photo["image_annotee"],
        use_container_width=True,
        caption=(
            f"Lecture : {info_photo['resume']} | Entrée"
            f" {formater_prix(cible_courante['entree'])} | SL"
            f" {formater_prix(cible_courante['stop'])} | TP1"
            f" {formater_prix(cible_courante['tp1'])} | TP2"
            f" {formater_prix(cible_courante['tp2'])} | TP3"
            f" {formater_prix(cible_courante['tp3'])}"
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
  est_hausse = bool(cible_courante["est_hausse"])
  prix_act = cible_courante["prix"]
  sv = cible_courante["suivi_virtuel"]
  bt_info = cible_courante["bt_info"]
  t_info = cible_courante["timing_info"]

  st.markdown(
      f"### 📊 {p_actif['nom']} ({actif_cible}) — {formater_prix(prix_act)} |"
      f" 🕒 {heure_paris_maintenant()}"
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

  photo_tag = (
      " | 🖼️ <b>Sens calé sur ta photo XTB</b>"
      if cible_courante.get("photo_appliquee")
      else ""
  )
  classe_timing = "box-timing-go" if t_info["bon_moment"] else "box-timing-wait"
  st.markdown(
      f'<div class="{classe_timing}">⏱️ <b>Timing :</b>'
      f" {t_info['verdict_timing']} | 🧪 <b>Backtest ({bt_info['essais']}) :</b>"
      f" TP1 {bt_info['tp1_pct']}% / Stop {bt_info['stop_pct']}%{photo_tag}</div>",
      unsafe_allow_html=True,
  )
  st.markdown(
      f'<div class="box-dual">🗓️ <b>Journée (1d) :</b> {j_info["sens_txt"]} |'
      f" ⏱️ <b>{horizon_choix} :</b> {cible_courante['alignement_txt']} | 🤖"
      f" <b>Bilan :</b> {sv['wins']}W / {sv['losses']}L ({sv['statut']})</div>",
      unsafe_allow_html=True,
  )

  tag_html = (
      f'<span class="tag-up">▲ {cible_courante["direction"]}</span>'
      if est_hausse
      else f'<span class="tag-down">▼ {cible_courante["direction"]}</span>'
  )
  st.markdown(
      f'<div class="box-signal">{tag_html} <b>{liq_info["structure_txt"]}</b>'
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
      f'<div class="box-liq">🔴 <b>BSL :</b> {bsl_html} | 🟢 <b>SSL :</b>'
      f" {ssl_html}</div>",
      unsafe_allow_html=True,
  )

  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Prix direct", formater_prix(prix_act))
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
  if bz1.button("➖ Dézoomer", use_container_width=True):
    st.session_state.nb_bougies_visibles = min(
        len(df_full), int(st.session_state.nb_bougies_visibles * 1.5)
    )
    st.session_state.zoom_reset_seq += 1
    st.rerun()
  if bz2.button("➕ Zoomer", use_container_width=True):
    st.session_state.nb_bougies_visibles = max(
        40, int(st.session_state.nb_bougies_visibles * 0.7)
    )
    st.session_state.zoom_reset_seq += 1
    st.rerun()
  if bz3.button("🔄 Tout voir", use_container_width=True):
    st.session_state.nb_bougies_visibles = len(df_full)
    st.session_state.zoom_reset_seq += 1
    st.rerun()
  if bz4.button(
      "🔒 Figé" if st.session_state.zoom_pause_active else "🔓 Libre",
      use_container_width=True,
  ):
    st.session_state.zoom_pause_active = not st.session_state.zoom_pause_active
    st.session_state.zoom_reset_seq += 1
    st.rerun()

  liq_info = cible_courante["liq"]
  est_hausse = bool(cible_courante["est_hausse"])
  prix_act = cible_courante["prix"]
  entree_auto = cible_courante["entree"]
  tp1_auto = cible_courante["tp1"]
  tp2_auto = cible_courante["tp2"]
  tp3_auto = cible_courante["tp3"]
  stop_auto = cible_courante["stop"]
  bt_info = cible_courante.get("bt_info", {})
  act = evaluer_action_graphique(cible_courante)

  titre_propre = (
      f"{actif_cible} ({cfg['intervalle']}) • <b>{act['action']}</b> •"
      f" {liq_info['figure_txt']}<br>"
      f"<span style='font-size:12px;color:#cbd5e1;'>"
      f"Entrée: {formater_prix(entree_auto)} | SL: {formater_prix(stop_auto)}"
      f" | TP1: {formater_prix(tp1_auto)} | TP2: {formater_prix(tp2_auto)}"
      f" | TP3: {formater_prix(tp3_auto)}</span>"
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
  fig.add_trace(
      go.Scatter(
          x=x_proj,
          y=y_proj,
          mode="lines+markers",
          name="Projection suite",
          line=dict(color="#38bdf8" if est_hausse else "#f87171", width=2.6),
          marker=dict(size=7),
      ),
      row=1,
      col=1,
  )
  fig.add_annotation(
      x=x_proj[-1],
      y=y_proj[-1],
      text="BUY → TP3" if est_hausse else "SELL → TP3",
      showarrow=True,
      arrowhead=2,
      ax=0,
      ay=-28 if est_hausse else 28,
      bgcolor="#0b1220",
      bordercolor="#34d399" if est_hausse else "#f87171",
      font=dict(color="#f1f5f9", size=11),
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
      height=620,
      dragmode="pan",
      xaxis_rangeslider_visible=False,
      hovermode="x unified",
      uirevision=uirev,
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
      config={
          "scrollZoom": True,
          "displayModeBar": True,
          "modeBarButtonsToRemove": ["lasso2d", "select2d"],
      },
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
            <tr><td><b>TP1 / TP2 / TP3</b></td><td>Paliers de prise de profit</td></tr>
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
    courant = afficher_chiffres_live()
    afficher_capture_annotee(courant)

  _fragment_chiffres()
else:
  courant = afficher_chiffres_live()
  afficher_capture_annotee(courant)

donnees_graph = st.session_state.dernier_calcul_actif.get(actif_cible)
if donnees_graph is not None:
  afficher_graphique_seul(donnees_graph)

afficher_journal_virtuel()
afficher_lexique_sigles()
