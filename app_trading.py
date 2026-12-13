from datetime import datetime, time
import time as pytime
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
      .box-favori {
        background: rgba(59, 130, 246, 0.14);
        border: 1px solid #3b82f6;
        border-radius: 12px;
        padding: 10px 14px;
        margin: 8px 0 12px 0;
        color: #dbeafe;
        font-size: 0.92rem;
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
    </style>
    """,
    unsafe_allow_html=True,
)

if "plans_actifs" not in st.session_state:
  st.session_state.plans_actifs = {}
if "dernier_df_valide" not in st.session_state:
  st.session_state.dernier_df_valide = {}
if "zoom_pause_active" not in st.session_state:
  st.session_state.zoom_pause_active = False
if "ecarts_reperes" not in st.session_state:
  st.session_state.ecarts_reperes = {}


def maintenant_paris() -> datetime:
  return datetime.now(PARIS_TZ)


def heure_paris_maintenant() -> str:
  return maintenant_paris().strftime("%H:%M:%S")


def categorie_actif(symbole: str) -> str:
  sym = symbole.upper().strip()
  if sym.endswith("-USD") or sym.endswith("-EUR") or sym in {"BTC", "ETH", "SOL"}:
    return "crypto"
  if sym in {"GC=F", "SI=F", "GOLD", "XAUUSD"}:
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
            "BTC : filtrer les faux départs en compression/triangle, exiger"
            " cassure nette + confirmation momentum/VWAP."
        ),
    }
  if cat == "or":
    return {
        "nom": "Or (GC=F)",
        "focus": (
            "Or : surveiller rejets/rebonds VWAP, liquidité BSL/SSL, gaps et"
            " réactions macro/taux."
        ),
    }
  return {
      "nom": "Pétrole Brent (BZ=F)",
      "focus": (
          "Pétrole : gérer les impulsions, rejets VWAP et gaps avec prudence"
          " tant que la cassure n'est pas validée."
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
              " 00:00 (attention aux coupures/transitions vers 00:00)."
          ),
      }
    return {
        "ouvert": True,
        "label": "NÉGOCIATION STANDARD BTC / CRYPTO (04:00 - 00:00)",
        "detail": (
            "Séance standard 04:00 - 00:00 (pré-ouverture 00:00 - 04:00 ;"
            " vérification/coupure possible autour de 00:00)."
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
      "label": "OUVERT (Flux actif en semaine)",
      "detail": "Séance ouverte (coupure quotidienne 23:00 - 00:00, fermé week-end).",
  }


def formater_prix(val: float) -> str:
  if abs(val) >= 100:
    return f"{val:,.2f}"
  if abs(val) >= 1:
    return f"{val:,.4f}"
  return f"{val:.6f}"


def verifier_df_valide(df: pd.DataFrame, min_lignes: int = 30) -> bool:
  if df is None or df.empty or len(df) < min_lignes:
    return False
  requis = {"Open", "High", "Low", "Close"}
  if not requis.issubset(set(df.columns)):
    return False
  closes = pd.to_numeric(df["Close"], errors="coerce")
  if closes.isna().all() or float(closes.iloc[-1]) <= 0:
    return False
  return True


@st.cache_data(ttl=1.5)
def charger_donnees_brutes(
    symbole: str, periode: str, intervalle: str
) -> pd.DataFrame:
  try:
    df_tmp = yf.download(
        symbole, period=periode, interval=intervalle, progress=False, threads=False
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
    symbole: str, periode: str, intervalle: str, min_lignes: int = 30
) -> pd.DataFrame:
  cle_cache = f"{symbole}|{periode}|{intervalle}"
  df_fresh = charger_donnees_brutes(symbole, periode, intervalle)
  if verifier_df_valide(df_fresh, min_lignes=min_lignes):
    st.session_state.dernier_df_valide[cle_cache] = df_fresh
    return df_fresh
  return st.session_state.dernier_df_valide.get(cle_cache, pd.DataFrame())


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

  if corps < amplitude * 0.20 and max(ratio_meche_bas, ratio_meche_haut) > 0.40:
    if ratio_meche_bas > ratio_meche_haut:
      return {
          "lecture_bougie": (
              f"Rejet bas marqué ({ratio_corps_pct:.0f}% corps / longue mèche"
              " basse → acheteurs actifs)"
          ),
          "biais_bougie": 1,
          "ratio_corps_pct": ratio_corps_pct,
      }
    return {
        "lecture_bougie": (
            f"Rejet haut marqué ({ratio_corps_pct:.0f}% corps / longue mèche"
            " haute → vendeurs actifs)"
        ),
        "biais_bougie": -1,
        "ratio_corps_pct": ratio_corps_pct,
    }

  if c_v >= o_v and ratio_corps_pct >= 60.0:
    return {
        "lecture_bougie": (
            f"Bougie haussière franche ({ratio_corps_pct:.0f}% corps →"
            " domination acheteurs)"
        ),
        "biais_bougie": 2,
        "ratio_corps_pct": ratio_corps_pct,
    }
  if c_v < o_v and ratio_corps_pct >= 60.0:
    return {
        "lecture_bougie": (
            f"Bougie baissière franche ({ratio_corps_pct:.0f}% corps →"
            " domination vendeurs)"
        ),
        "biais_bougie": -2,
        "ratio_corps_pct": ratio_corps_pct,
    }

  return {
      "lecture_bougie": (
          f"Bougie mixte / indécision ({ratio_corps_pct:.0f}% corps, mèches"
          " équilibrées)"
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


def detecter_figure_structurelle(
    df: pd.DataFrame, pics_idx: list[int], creux_idx: list[int], atr_v: float
) -> dict:
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  prix_act = float(closes[-1])

  figure_txt = "Aucune figure géométrique marquée"
  biais_figure = None

  if len(pics_idx) >= 3 and len(creux_idx) >= 2:
    p1, p2, p3 = [float(highs[i]) for i in pics_idx[-3:]]
    c1, c2 = [float(lows[i]) for i in creux_idx[-2:]]
    neckline = min(c1, c2)
    if p2 > p1 * 1.0015 and p2 > p3 * 1.0015:
      if prix_act < neckline:
        figure_txt = (
            f"Tête-épaules cassée sous ligne de cou ({formater_prix(neckline)})"
            " → retest / baisse surveillée"
        )
        biais_figure = False
      else:
        figure_txt = (
            "Structure tête-épaules en formation (ligne de cou"
            f" {formater_prix(neckline)})"
        )

  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    recent_h = [float(highs[i]) for i in pics_idx[-2:]]
    recent_l = [float(lows[i]) for i in creux_idx[-2:]]
    amplitude_act = float(np.max(highs[-5:]) - np.min(lows[-5:]))
    amplitude_prec = float(np.max(highs[-15:-5]) - np.min(lows[-15:-5]))
    proche_sommet = amplitude_act < max(amplitude_prec * 0.55, atr_v * 0.9)

    if recent_h[1] < recent_h[0] and recent_l[1] > recent_l[0]:
      if proche_sommet:
        figure_txt = (
            "Triangle symétrique proche du sommet (apex) → risque de cassure"
            " franche (attendre sortie)"
        )
      else:
        figure_txt = (
            "Compression en triangle symétrique → attendre cassure nette"
            " avant d'anticiper"
        )

  return {"figure_txt": figure_txt, "biais_figure": biais_figure}


def detecter_gaps_bougies(
    df: pd.DataFrame, prix_act: float, atr_v: float, max_gaps: int = 3
) -> list[dict]:
  if df is None or len(df) < 4:
    return []

  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  seuil_gap = max(atr_v * 0.45, prix_act * 0.0018)
  gaps = []

  debut_scan = max(1, len(df) - 80)
  for i in range(debut_scan, len(df)):
    if lows[i] > highs[i - 1] + seuil_gap:
      bas_g = float(highs[i - 1])
      haut_g = float(lows[i])
      non_comble = (
          float(np.min(lows[i:])) > bas_g + (haut_g - bas_g) * 0.25
      )
      if non_comble:
        gaps.append({
            "type": "GAP HAUSSIER",
            "bas": bas_g,
            "haut": haut_g,
            "milieu": 0.5 * (bas_g + haut_g),
            "distance": abs(prix_act - 0.5 * (bas_g + haut_g)),
        })
    elif highs[i] < lows[i - 1] - seuil_gap:
      bas_g = float(highs[i])
      haut_g = float(lows[i - 1])
      non_comble = (
          float(np.max(highs[i:])) < haut_g - (haut_g - bas_g) * 0.25
      )
      if non_comble:
        gaps.append({
            "type": "GAP BAISSIER",
            "bas": bas_g,
            "haut": haut_g,
            "milieu": 0.5 * (bas_g + haut_g),
            "distance": abs(prix_act - 0.5 * (bas_g + haut_g)),
        })

  gaps_tries = sorted(gaps, key=lambda g: g["distance"])
  return gaps_tries[:max_gaps]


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

  if sens_brut:
    validees = int(np.sum(closes_3 >= opens_3))
  else:
    validees = int(np.sum(closes_3 <= opens_3))

  trois_validees = validees >= 3

  if retournement_rapide:
    return sens_brut, validees, trois_validees

  if filtre_rsi_tendance and not trois_validees:
    if sens_brut and not (ema_rapide >= ema_lente and rsi_val >= 35.0):
      return False, validees, False
    if not sens_brut and not (ema_rapide <= ema_lente and rsi_val <= 65.0):
      return True, validees, False

  if verrou_3_bougies and not trois_validees and len(df) >= 7:
    closes_prev = df["Close"].iloc[-7:-4].to_numpy(dtype=float)
    opens_prev = df["Open"].iloc[-7:-4].to_numpy(dtype=float)
    hausse_prev = int(np.sum(closes_prev >= opens_prev)) >= 2
    return hausse_prev, validees, False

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

  fenetre = min(n, 140)
  start_i = n - fenetre
  pics_idx = []
  creux_idx = []

  for i in range(max(start_i + 1, 1), n - 1):
    if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]:
      pics_idx.append(i)
    if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]:
      creux_idx.append(i)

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

  gaps = detecter_gaps_bougies(df, prix_act, atr_v, max_gaps=3)
  vwap_serie = calculer_vwap_serie(df, fenetre=24)
  vwap_act = float(vwap_serie.iloc[-1])
  vwap_info = detecter_rejets_vwap(df, vwap_serie, atr_v)
  fig_info = detecter_figure_structurelle(df, pics_idx, creux_idx, atr_v)
  anat_info = analyser_anatomie_bougies(df)

  derniers_closes = closes[-4:] if n >= 4 else closes
  derniers_opens = opens[-4:] if n >= 4 else opens
  bougies_vertes_4 = int(np.sum(derniers_closes >= derniers_opens))
  pente_2 = float(closes[-1] - closes[-2]) if n >= 2 else 0.0
  pente_3 = float(closes[-1] - closes[-3]) if n >= 3 else 0.0
  dernier_haut_3 = float(np.max(highs[-4:-1])) if n >= 4 else float(highs[-1])
  dernier_bas_3 = float(np.min(lows[-4:-1])) if n >= 4 else float(lows[-1])

  haut_zone_6 = float(np.max(highs[-7:-1])) if n >= 7 else dernier_haut_3
  bas_zone_6 = float(np.min(lows[-7:-1])) if n >= 7 else dernier_bas_3
  compression_active = bool((haut_zone_6 - bas_zone_6) < atr_v * 1.45)

  seuil_bascule = max(atr_v * 0.22, prix_act * 0.0008)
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
  rsi_prev = float(rsi_series.iloc[-2]) if len(rsi_series) >= 2 else rsi_act
  delta_rsi = rsi_act - rsi_prev

  retournement_rapide = bool(
      cassure_hausse
      or cassure_baisse
      or (
          bougies_vertes_4 >= 3
          and delta_rsi > 2.5
          and pente_3 > seuil_bascule
      )
      or (
          bougies_vertes_4 <= 1
          and delta_rsi < -2.5
          and pente_3 < -seuil_bascule
      )
  )

  score_hausse = 0
  if pente_3 > seuil_bascule:
    score_hausse += 2
  if bougies_vertes_4 >= 3:
    score_hausse += 2
  if cassure_hausse:
    score_hausse += 2
  if ema_court >= ema_21:
    score_hausse += 1
  if rsi_act >= 50:
    score_hausse += 1
  if vwap_info["rejets_bas"] >= 2 and prix_act >= vwap_act:
    score_hausse += 1
  if anat_info["biais_bougie"] > 0:
    score_hausse += 1

  score_baisse = 0
  if pente_3 < -seuil_bascule:
    score_baisse += 2
  if bougies_vertes_4 <= 1:
    score_baisse += 2
  if cassure_baisse:
    score_baisse += 2
  if ema_court <= ema_21:
    score_baisse += 1
  if rsi_act <= 50:
    score_baisse += 1
  if vwap_info["rejets_haut"] >= 2 and prix_act <= vwap_act:
    score_baisse += 1
  if anat_info["biais_bougie"] < 0:
    score_baisse += 1

  corps_moyen_3 = (
      float(np.mean(np.abs(closes[-4:-1] - opens[-4:-1])))
      if n >= 4
      else abs(pente_2)
  )
  ralentissement = bool(corps_moyen_3 < atr_v * 0.35 or abs(pente_2) < atr_v * 0.18)

  if cassure_baisse or (pente_3 < -seuil_bascule and bougies_vertes_4 <= 1):
    sens_brut = False
    structure_txt = "Cassure / poussée baissière confirmée → vers SSL / TP"
  elif cassure_hausse or (pente_3 > seuil_bascule and bougies_vertes_4 >= 3):
    sens_brut = True
    structure_txt = "Cassure / poussée haussière confirmée → vers BSL / TP"
  elif compression_active and not cassure_hausse and not cassure_baisse:
    sens_brut = (
        sens_precedent
        if sens_precedent is not None
        else bool(score_hausse >= score_baisse)
    )
    structure_txt = (
        "Zone resserrée (triangle/biseau) : attendre sortie nette + retest"
        " avant d'anticiper"
    )
  elif (
      sens_precedent is not None
      and not retournement_rapide
      and abs(score_hausse - score_baisse) <= 1
  ):
    sens_brut = sens_precedent
    structure_txt = (
        "Hausse maintenue (zone tampon active, sans bascule brusque)"
        if sens_brut
        else "Baisse maintenue (zone tampon active, sans bascule brusque)"
    )
  elif pente_3 < -seuil_bascule and ema_court <= ema_21 * 1.001:
    sens_brut = False
    structure_txt = "Baisse prioritaire sur les bougies (malgré RSI bas)"
  elif pente_3 > seuil_bascule and ema_court >= ema_21 * 0.999:
    sens_brut = True
    structure_txt = "Hausse prioritaire sur les bougies (malgré RSI haut)"
  else:
    sens_brut = bool(score_hausse >= score_baisse)
    structure_txt = (
        "Reprise courte en cours (surveillance résistance BSL)"
        if sens_brut
        else "Repli court en cours (surveillance support SSL)"
    )

  return {
      "bsl": bsl_3,
      "ssl": ssl_3,
      "gaps": gaps,
      "vwap": vwap_act,
      "vwap_serie": vwap_serie,
      "vwap_info": vwap_info,
      "figure_txt": fig_info["figure_txt"],
      "biais_figure": fig_info["biais_figure"],
      "lecture_bougie": anat_info["lecture_bougie"],
      "sens_brut": sens_brut,
      "retournement_rapide": retournement_rapide,
      "compression_active": compression_active,
      "score_hausse": score_hausse,
      "score_baisse": score_baisse,
      "ema_21": ema_court,
      "ema_50": ema_21,
      "rsi_act": rsi_act,
      "structure_txt": structure_txt,
      "ralentissement": ralentissement,
      "haut_recent": float(np.max(highs[-3:])),
      "bas_recent": float(np.min(lows[-3:])),
  }


config_horizon = {
    "1h (moyen)": {"periode": "2mo", "intervalle": "1h", "mult_stop": 0.95},
    "15m (rapide)": {"periode": "10d", "intervalle": "15m", "mult_stop": 0.85},
    "1d (swing)": {"periode": "1y", "intervalle": "1d", "mult_stop": 1.10},
}

config_chiffres_rapides = {
    "1m (vérifié)": {"periode": "1d", "intervalle": "1m"},
    "5m (vérifié)": {"periode": "5d", "intervalle": "5m"},
}

st.sidebar.header("1. BTC, Or & Pétrole")
liste_brute = st.sidebar.text_area(
    "Actifs suivis (BTC, Or, Pétrole)",
    value="BTC-USD, GC=F, BZ=F",
    height=68,
)
tickers = [t.strip().upper() for t in liste_brute.split(",") if t.strip()]
if not tickers:
  tickers = ["BTC-USD", "GC=F", "BZ=F"]

actif_cible = st.sidebar.selectbox("Actif affiché", options=tickers, index=0)

horizon_choix = st.sidebar.selectbox(
    "Bougies graphique",
    options=["1h (moyen)", "15m (rapide)", "1d (swing)"],
    index=0,
)
cfg = config_horizon[horizon_choix]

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
valeur_repere_init = (
    round(prix_brut_repere + ecart_actuel, 4) if prix_brut_repere > 0 else 0.0
)

prix_repere_saisi = st.sidebar.number_input(
    "Prix repère manuel (XTB — 0 = auto)",
    min_value=0.0,
    value=float(valeur_repere_init),
    step=0.1 if prix_brut_repere >= 100 else 0.01,
    format="%.4f",
    key=f"repere_{actif_cible}",
)

col_r1, col_r2 = st.sidebar.columns(2)
if col_r1.button("Caler repère"):
  if prix_repere_saisi > 0 and prix_brut_repere > 0:
    st.session_state.ecarts_reperes[actif_cible] = float(
        prix_repere_saisi - prix_brut_repere
    )
    st.session_state.plans_actifs.pop(
        f"{actif_cible}|{cfg_rapide['intervalle']}", None
    )
    st.rerun()
if col_r2.button("Reset repère"):
  st.session_state.ecarts_reperes.pop(actif_cible, None)
  st.session_state.plans_actifs.pop(
      f"{actif_cible}|{cfg_rapide['intervalle']}", None
  )
  st.rerun()

spread_points = st.sidebar.number_input(
    "Spread estimé (unités / points)",
    min_value=0.0,
    value=141.5 if categorie_actif(actif_cible) == "crypto" else 0.5,
    step=1.0 if categorie_actif(actif_cible) == "crypto" else 0.1,
    format="%.2f",
    key=f"spread_{actif_cible}",
)

bloquer_si_ferme = st.sidebar.checkbox(
    "Alerter automatiquement quand le marché est fermé", value=True
)
filtre_rsi_tendance = st.sidebar.checkbox(
    "Exiger RSI (14) + Tendance alignés", value=True
)
verrou_3_bougies = st.sidebar.checkbox(
    "Maintenir le sens sur 3 bougies clôturées", value=True
)
simuler_3_3 = st.sidebar.checkbox(
    "Test rapide : afficher 3/3 bougies validées", value=False
)

st.sidebar.header("2. Capital & Risque")
reservoir = st.sidebar.number_input(
    "Fonds disponibles (€)", min_value=1.0, value=48.36, step=1.0
)
risque_pct = st.sidebar.slider(
    "Risque / trade (%)", min_value=0.5, max_value=10.0, value=1.5, step=0.5
)

st.sidebar.header("3. Flux direct & Zoom")
vitesse_sec = st.sidebar.selectbox(
    "Mise à jour automatique",
    options=[2.0, 5.0, 10.0, 0.0],
    format_func=lambda x: (
        "Pause manuelle (zoom libre)"
        if x == 0.0
        else f"Direct auto : toutes les {x:g} sec"
    ),
    index=0,
)

col_z1, col_z2 = st.sidebar.columns(2)
if col_z1.button("🔍 Zoom / Pause"):
  st.session_state.zoom_pause_active = not st.session_state.zoom_pause_active
  st.rerun()
if col_z2.button("Actualiser"):
  st.cache_data.clear()
  st.rerun()


def calculer_actif_auto(
    symbole: str, spread_val: float, contexte_txt: str
) -> dict | None:
  df_graph = charger_donnees(
      symbole, cfg["periode"], cfg["intervalle"], min_lignes=30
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

  df_graph_out = df_graph.copy()
  df_calc_out = df_calc.copy()
  if offset_repere != 0.0:
    for col in ("Open", "High", "Low", "Close"):
      if col in df_graph_out.columns:
        df_graph_out[col] = df_graph_out[col] + offset_repere
      if col in df_calc_out.columns:
        df_calc_out[col] = df_calc_out[col] + offset_repere

  close_g = df_graph_out["Close"]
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

  close_s = df_calc_out["Close"]
  high_s = df_calc_out["High"]
  low_s = df_calc_out["Low"]

  df_calc_out["EMA_21"] = EMAIndicator(
      close=close_s, window=min(21, len(df_calc_out))
  ).ema_indicator()
  df_calc_out["EMA_50"] = EMAIndicator(
      close=close_s, window=min(50, len(df_calc_out))
  ).ema_indicator()
  df_calc_out["RSI_14"] = RSIIndicator(
      close=close_s, window=min(14, len(df_calc_out))
  ).rsi()
  atr_s = AverageTrueRange(
      high=high_s,
      low=low_s,
      close=close_s,
      window=min(14, len(df_calc_out)),
  ).average_true_range()

  prix_v = float(close_s.iloc[-1])
  atr_v = (
      float(atr_s.iloc[-1])
      if pd.notna(atr_s.iloc[-1]) and atr_s.iloc[-1] > 0
      else prix_v * 0.008
  )

  cle_plan = f"{symbole}|{source_chiffres_txt}"
  plan_existant = st.session_state.plans_actifs.get(cle_plan)
  sens_prec = (
      bool(plan_existant["est_hausse"]) if plan_existant is not None else None
  )

  liq = calculer_liquidite_et_structure(
      df_calc_out, prix_v, atr_v, sens_precedent=sens_prec
  )
  hausse_b, bougies_validees, trois_validees = evaluer_3_bougies_persistant(
      df_calc_out,
      liq["sens_brut"],
      liq["retournement_rapide"],
      liq["ema_21"],
      liq["ema_50"],
      liq["rsi_act"],
      filtre_rsi_tendance,
      verrou_3_bougies,
      simuler_3_3,
  )

  bsl = sorted(liq["bsl"])
  ssl = sorted(liq["ssl"], reverse=True)
  dist_s = max(atr_v * cfg["mult_stop"], prix_v * 0.0018)
  pas_secours = max(atr_v * 0.65, prix_v * 0.002)

  tp3_franchi_plan = False
  tp1_atteint_plan = False
  note_paliers = "Paliers initiaux actifs"

  if plan_existant is not None:
    if plan_existant["est_hausse"]:
      tp1_atteint_plan = (
          prix_v >= plan_existant["tp1"]
          or liq["haut_recent"] >= plan_existant["tp1"]
      )
      tp3_franchi_plan = (
          prix_v >= plan_existant["tp3"]
          or liq["haut_recent"] >= plan_existant["tp3"]
      )
    else:
      tp1_atteint_plan = (
          prix_v <= plan_existant["tp1"]
          or liq["bas_recent"] <= plan_existant["tp1"]
      )
      tp3_franchi_plan = (
          prix_v <= plan_existant["tp3"]
          or liq["bas_recent"] <= plan_existant["tp3"]
      )

  if (
      plan_existant is not None
      and not tp3_franchi_plan
      and plan_existant["est_hausse"] == hausse_b
  ):
    entree_v = plan_existant["entree"]
    tp1_v = plan_existant["tp1"]
    lim_v = plan_existant["limite"]
    stop_v = plan_existant["stop"]
    direction_txt = plan_existant["direction"]

    if tp1_atteint_plan:
      facteur_allure = 0.55 if liq["ralentissement"] else 1.15
      if hausse_b:
        tp2_v = max(
            tp1_v + pas_secours * 0.45 * facteur_allure,
            bsl[1]
            if len(bsl) > 1
            else tp1_v + pas_secours * facteur_allure,
        )
        tp3_v = max(
            tp2_v + pas_secours * 0.45 * facteur_allure,
            bsl[2]
            if len(bsl) > 2
            else tp2_v + pas_secours * facteur_allure,
        )
      else:
        tp2_v = max(
            0.0001,
            min(
                tp1_v - pas_secours * 0.45 * facteur_allure,
                ssl[1]
                if len(ssl) > 1
                else tp1_v - pas_secours * facteur_allure,
            ),
        )
        tp3_v = max(
            0.0001,
            min(
                tp2_v - pas_secours * 0.45 * facteur_allure,
                ssl[2]
                if len(ssl) > 2
                else tp2_v - pas_secours * facteur_allure,
            ),
        )
      note_paliers = (
          "TP1 atteint → mouvement ralenti : TP2/TP3 rapprochés"
          if liq["ralentissement"]
          else "TP1 atteint → poussée active : TP2/TP3 étendus"
      )
    else:
      tp2_v = plan_existant["tp2"]
      tp3_v = plan_existant["tp3"]
      note_paliers = "Plan maintenu jusqu'à TP1"
  else:
    entree_v = prix_v + spread_val if hausse_b else prix_v
    if hausse_b:
      tp1_v = max(entree_v + pas_secours + spread_val * 0.5, bsl[0])
      tp2_v = max(tp1_v + pas_secours * 0.7, bsl[1])
      tp3_v = max(tp2_v + pas_secours * 0.7, bsl[2])
      lim_v = tp1_v
      stop_v = max(0.0001, entree_v - dist_s)
      direction_txt = "SCÉNARIO BUY (HAUSSE) → ACHETER"
    else:
      tp1_v = max(
          0.0001, min(entree_v - pas_secours - spread_val * 0.5, ssl[0])
      )
      tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.7, ssl[1]))
      tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.7, ssl[2]))
      lim_v = tp1_v
      stop_v = entree_v + dist_s
      direction_txt = "SCÉNARIO SELL (BAISSE) → VENDRE"
    tp3_franchi_plan = False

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

  deux_facteurs_ok = (
      (hausse_b and liq["score_hausse"] >= 4)
      or ((not hausse_b) and liq["score_baisse"] >= 4)
  ) and (not liq["compression_active"])
  signal_confirme = bool(
      trois_validees or liq["retournement_rapide"] or deux_facteurs_ok
  )
  statut_confirmation = (
      "SIGNAL CONFIRMÉ (2+ FACTEURS)"
      if signal_confirme
      else "À SURVEILLER (CONFIRMATION)"
  )

  gap_info_txt = ""
  if liq["gaps"]:
    g0 = liq["gaps"][0]
    gap_info_txt = (
        f" | Gap surveillé : {formater_prix(g0['bas'])} -"
        f" {formater_prix(g0['haut'])}"
    )

  marge_alerte = max(atr_v * 0.30, prix_v * 0.0015)
  base_score = liq["score_hausse"] if hausse_b else liq["score_baisse"]
  ajuste_ctx = 0
  if "favorable" in contexte_txt.lower():
    ajuste_ctx = 8
  elif "défavorable" in contexte_txt.lower() or "fragile" in contexte_txt.lower():
    ajuste_ctx = -10

  if hausse_b:
    invalidation_touchee = prix_v <= stop_v
    invalidation_proche = (not invalidation_touchee) and (
        prix_v <= stop_v + marge_alerte
        or "fragile" in contexte_txt.lower()
        or "défavorable" in contexte_txt.lower()
    )
    proba_fav = min(
        92,
        max(
            45,
            52
            + base_score * 4
            + (8 if trois_validees else 0)
            + ajuste_ctx,
        ),
    )
    scenario_favori = (
        f"[{statut_confirmation}] HAUSSE (BUY) vers TP1 {formater_prix(tp1_v)}"
        f" → TP2 {formater_prix(tp2_v)} → TP3 {formater_prix(tp3_v)} (indice"
        f" favorable : {proba_fav}%){gap_info_txt}"
    )
    scenarios = [
        (
            "Scénario 1 (BUY & VWAP) : vérifier le soutien au-dessus du VWAP"
            f" ({formater_prix(liq['vwap'])}) et la confirmation d'au moins 2"
            f" facteurs vers TP1 ({formater_prix(tp1_v)}), puis"
            f" {note_paliers.lower()} vers TP2 ({formater_prix(tp2_v)}) et TP3"
            f" ({formater_prix(tp3_v)})."
        ),
        (
            "Scénario 2 (Cassure, Retest & Figure) : ne pas anticiper la sortie"
            " d'un triangle/compression avant cassure nette + retest"
            f" au-dessus de BSL1 ({formater_prix(bsl[0])})."
        ),
        (
            "Scénario 3 (Invalidation BUY) : passage sous"
            f" {formater_prix(stop_v)} → scénario BUY annulé, passer en"
            " SELL / observation."
        ),
    ]
  else:
    invalidation_touchee = prix_v >= stop_v
    invalidation_proche = (not invalidation_touchee) and (
        prix_v >= stop_v - marge_alerte
        or "fragile" in contexte_txt.lower()
        or "défavorable" in contexte_txt.lower()
    )
    proba_fav = min(
        92,
        max(
            45,
            52
            + base_score * 4
            + (8 if trois_validees else 0)
            + ajuste_ctx,
        ),
    )
    scenario_favori = (
        f"[{statut_confirmation}] BAISSE (SELL) vers TP1 {formater_prix(tp1_v)}"
        f" → TP2 {formater_prix(tp2_v)} → TP3 {formater_prix(tp3_v)} (indice"
        f" favorable : {proba_fav}%){gap_info_txt}"
    )
    scenarios = [
        (
            "Scénario 1 (SELL & VWAP) : rejeter la zone VWAP"
            f" ({formater_prix(liq['vwap'])}) avec au moins 2 facteurs alignés"
            f" vers TP1 ({formater_prix(tp1_v)}), puis {note_paliers.lower()}"
            f" vers TP2 ({formater_prix(tp2_v)}) et TP3"
            f" ({formater_prix(tp3_v)})."
        ),
        (
            "Scénario 2 (Cassure, Retest & Figure) : surveiller la cassure + le"
            " retest de ligne de cou / triangle avant d'accélérer sous SSL1"
            f" ({formater_prix(ssl[0])})."
        ),
        (
            "Scénario 3 (Invalidation SELL) : reprise au-dessus de"
            f" {formater_prix(stop_v)} → scénario SELL annulé, passer en"
            " BUY / observation."
        ),
    ]

  if invalidation_touchee:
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
        f"SCÉNARIO VALIDE — Stop / Invalidation à {formater_prix(stop_v)} pas"
        " encore touché(e) (plan maintenu jusqu'à TP3)."
    )

  risque_v = reservoir * (risque_pct / 100.0)
  risque_u = max(abs(entree_v - stop_v), 1e-9)
  qte_v = risque_v / risque_u
  gain_net_u = max(0.0, abs(lim_v - entree_v) - spread_val)
  gain_v = risque_v * (gain_net_u / risque_u)

  return {
      "df": df_graph_out,
      "df_calc": df_calc_out,
      "source_chiffres_txt": source_chiffres_txt,
      "prix": prix_v,
      "offset_repere": offset_repere,
      "spread_val": spread_val,
      "contexte_txt": contexte_txt,
      "heure_bougie": pd.Timestamp(df_calc_out.index[-1]).strftime("%d/%m %H:%M"),
      "entree": entree_v,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "limite": lim_v,
      "stop": stop_v,
      "qte": qte_v,
      "risque_eur": risque_v,
      "gain_eur": gain_v,
      "est_hausse": hausse_b,
      "direction": direction_txt,
      "signal_confirme": signal_confirme,
      "statut_confirmation": statut_confirmation,
      "invalidation": invalidation_txt,
      "invalidation_touchee": invalidation_touchee,
      "invalidation_proche": invalidation_proche,
      "tp1_atteint": tp1_atteint_plan,
      "tp3_franchi": tp3_franchi_plan,
      "note_paliers": note_paliers,
      "bougies_validees": bougies_validees,
      "trois_validees": trois_validees,
      "scenario_favori": scenario_favori,
      "scenarios": scenarios,
      "liq": liq,
  }


def afficher_tableau_de_bord() -> None:
  cible_courante = calculer_actif_auto(
      actif_cible, float(spread_points), contexte_catalyseur
  )
  if cible_courante is None:
    st.error(f"Impossible de charger les bougies pour {actif_cible}.")
    st.stop()

  dt_actuel = maintenant_paris()
  marche_info = statut_marche_actif(actif_cible, dt_actuel)
  est_ouvert = bool(marche_info["ouvert"])
  p_actif = profil_actif(actif_cible)

  df_cible = cible_courante["df"]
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
  rsi_valeur = (
      float(liq_info["rsi_act"]) if pd.notna(liq_info["rsi_act"]) else 50.0
  )
  heure_exacte = heure_paris_maintenant()
  offset_act = cible_courante["offset_repere"]

  etat_flux_txt = (
      "ZOOM / PAUSE ACTIF"
      if st.session_state.zoom_pause_active
      else (
          f"DIRECT {vitesse_sec:g}s"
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
      f" | 📍 Repère actif ({offset_act:+.4f})" if offset_act != 0.0 else ""
  )
  spread_badge = (
      f" | Spread: {spread_points:.2f}" if spread_points > 0 else ""
  )

  st.markdown(
      f"### 📊 {p_actif['nom']} ({actif_cible}) — {formater_prix(prix_act)} "
      f"<span style='font-size:0.85rem;color:#94a3b8;'>"
      f"(Chiffres: {cible_courante['source_chiffres_txt']} @"
      f" {cible_courante['heure_bougie']}{repere_badge}{spread_badge})</span> "
      f"| 🕒 {heure_exacte} "
      f"<span style='font-size:0.8rem;color:#34d399;'>[{etat_flux_txt}]</span>",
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

  if cible_courante["invalidation_touchee"]:
    st.markdown(
        f"""
        <div class="box-inv-hit">
          🛑 {cible_courante['invalidation']}
        </div>
        """,
        unsafe_allow_html=True,
    )
  elif cible_courante["invalidation_proche"]:
    st.markdown(
        f"""
        <div class="box-inv-warn">
          ⚠️ {cible_courante['invalidation']}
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
  elif cible_courante["tp1_atteint"]:
    st.markdown(
        f"""
        <div class="box-tp3-done">
          🎯 <b>{cible_courante['note_paliers']}</b> — TP2 : {formater_prix(tp2_auto)} | TP3 : {formater_prix(tp3_auto)}
        </div>
        """,
        unsafe_allow_html=True,
    )

  st.markdown(
      f"""
      <div class="box-favori">
        ⭐ <b>Scénario favorisé (le plus probable) :</b> {cible_courante['scenario_favori']}<br/>
        <span style="font-size:0.85rem;color:#93c5fd;">{p_actif['focus']} | Contexte : {cible_courante['contexte_txt']} | Figure : {liq_info['figure_txt']}</span>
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
          <div class="chip">🎯 <b>Entrée (avec spread) :</b> {formater_prix(entree_auto)}</div>
          <div class="chip">✅ <b>Limite auto (= TP1) :</b> {formater_prix(lim_auto)}</div>
          <div class="chip">🛑 <b>Invalidation / Stop :</b> {formater_prix(stop_auto)}</div>
          <div class="chip">🎯 <b>TP1 (1re clôture) :</b> {formater_prix(tp1_auto)}</div>
          <div class="chip">🔁 <b>TP2 (relance si TP1 ok) :</b> {formater_prix(tp2_auto)}</div>
          <div class="chip">⚡ <b>TP3 (fin de cycle) :</b> {formater_prix(tp3_auto)}</div>
          <div class="chip">🕯️ <b>Bougie :</b> {liq_info['lecture_bougie']}</div>
          <div class="chip">⚖️ <b>VWAP :</b> {formater_prix(liq_info['vwap'])} ({liq_info['vwap_info']['note_vwap']})</div>
          <div class="chip">📈 <b>RSI (14) :</b> {zone_rsi_texte}</div>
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
  if liq_info["gaps"]:
    gaps_html = " | ".join(
        f"<span style='color:#fbbf24;'>{g['type']} : {formater_prix(g['bas'])} - {formater_prix(g['haut'])}</span>"
        for g in liq_info["gaps"]
    )
  else:
    gaps_html = (
        "<span style='color:#94a3b8;'>Aucun trou (gap) ouvert notable</span>"
    )

  scenarios_html = "<br/>".join(f"• {s}" for s in cible_courante["scenarios"])

  st.markdown(
      f"""
      <div class="box-liq">
        💧 <b>Liquidity Map & Trous (Gaps)</b><br/>
        🔴 <b>BSL (au-dessus) :</b> {bsl_html}<br/>
        🟢 <b>SSL (en dessous) :</b> {ssl_html}<br/>
        🕳️ <b>Zones de trou (Gap) :</b> {gaps_html}<br/><br/>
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
      delta=f"Entrée : {formater_prix(entree_auto)}",
      delta_color="off",
  )
  m2.metric(
      "Limite auto (TP1)",
      formater_prix(lim_auto),
      delta=f"+{cible_courante['gain_eur']:.2f} € net visés",
  )
  m3.metric(
      "Stop / Invalidation",
      formater_prix(stop_auto),
      delta=f"-{cible_courante['risque_eur']:.2f} € max",
      delta_color="inverse",
  )
  m4.metric(
      "Taille auto",
      f"{cible_courante['qte']:.4f}",
      delta=f"Fonds : {reservoir:.2f} €",
      delta_color="off",
  )

  fig = make_subplots(
      rows=2,
      cols=1,
      shared_xaxes=True,
      vertical_spacing=0.08,
      row_heights=[0.74, 0.26],
      subplot_titles=(
          f"Bougies {actif_cible} ({cfg['intervalle']})",
          f"RSI (14 — {cible_courante['source_chiffres_txt']})",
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
      go.Scatter(
          x=df_cible.index,
          y=df_cible["EMA_21"],
          name="EMA 9",
          line=dict(width=1.5, color="#38bdf8"),
      ),
      row=1,
      col=1,
  )
  fig.add_trace(
      go.Scatter(
          x=df_cible.index,
          y=df_cible["EMA_50"],
          name="EMA 21",
          line=dict(width=1.5, color="#f59e0b"),
      ),
      row=1,
      col=1,
  )
  fig.add_trace(
      go.Scatter(
          x=df_cible.index,
          y=df_cible["VWAP"],
          name="VWAP",
          line=dict(width=1.8, color="#22d3ee", dash="longdash"),
      ),
      row=1,
      col=1,
  )

  for g in liq_info["gaps"]:
    fig.add_hrect(
        y0=g["bas"],
        y1=g["haut"],
        fillcolor="rgba(251, 191, 36, 0.14)",
        line=dict(color="rgba(251, 191, 36, 0.55)", width=1, dash="dot"),
        row=1,
        col=1,
    )

  for b_lv in liq_info["bsl"]:
    fr_b = est_bsl_franchi(b_lv, prix_act, liq_info["haut_recent"])
    col_b = (
        "rgba(52, 211, 153, 0.45)" if fr_b else "rgba(248, 113, 113, 0.45)"
    )
    fig.add_hline(
        y=b_lv,
        line_dash="dot",
        line_width=1.2,
        line_color=col_b,
        row=1,
        col=1,
    )

  for s_lv in liq_info["ssl"]:
    fr_s = est_ssl_franchi(s_lv, prix_act, liq_info["bas_recent"])
    col_s = (
        "rgba(248, 113, 113, 0.45)" if fr_s else "rgba(52, 211, 153, 0.45)"
    )
    fig.add_hline(
        y=s_lv,
        line_dash="dot",
        line_width=1.2,
        line_color=col_s,
        row=1,
        col=1,
    )

  pas_temps = (
      df_cible.index[-1] - df_cible.index[-2]
      if len(df_cible) >= 2
      else pd.Timedelta(hours=1)
  )
  x_proj = [
      df_cible.index[-1],
      df_cible.index[-1] + pas_temps * 3,
      df_cible.index[-1] + pas_temps * 6,
      df_cible.index[-1] + pas_temps * 9,
  ]
  y_proj = [prix_act, float(tp1_auto), float(tp2_auto), float(tp3_auto)]
  couleur_sens = "#34d399" if est_hausse else "#f87171"

  fig.add_trace(
      go.Scatter(
          x=x_proj,
          y=y_proj,
          mode="lines+markers",
          name="Trajectoire imaginée (TP1→TP3)",
          line=dict(color=couleur_sens, width=2.4, dash="dash"),
          marker=dict(size=7, color=couleur_sens),
      ),
      row=1,
      col=1,
  )

  fig.add_hline(
      y=entree_auto,
      line_dash="solid",
      line_width=1.5,
      line_color="#60a5fa",
      row=1,
      col=1,
  )
  fig.add_hline(
      y=lim_auto,
      line_dash="dash",
      line_width=1.8,
      line_color="#34d399",
      row=1,
      col=1,
  )
  fig.add_hline(
      y=stop_auto,
      line_dash="dash",
      line_width=1.8,
      line_color="#f87171",
      row=1,
      col=1,
  )
  fig.add_hline(
      y=tp2_auto,
      line_dash="dot",
      line_width=1.5,
      line_color="#facc15",
      row=1,
      col=1,
  )
  fig.add_hline(
      y=tp3_auto,
      line_dash="dot",
      line_width=1.5,
      line_color="#fb923c",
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
  fig.add_hline(
      y=70,
      line_dash="dot",
      line_color="#f87171",
      row=2,
      col=1,
  )
  fig.add_hline(
      y=50,
      line_dash="dash",
      line_color="#94a3b8",
      row=2,
      col=1,
  )
  fig.add_hline(
      y=30,
      line_dash="dot",
      line_color="#34d399",
      row=2,
      col=1,
  )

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
      height=600,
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


auto_actif_reel = (vitesse_sec > 0) and (not st.session_state.zoom_pause_active)

if hasattr(st, "fragment") and auto_actif_reel:
  @st.fragment(run_every=float(vitesse_sec))
  def _fragment_live() -> None:
    afficher_tableau_de_bord()

  _fragment_live()
else:
  afficher_tableau_de_bord()
  if auto_actif_reel:
    pytime.sleep(float(vitesse_sec))
    st.rerun()
