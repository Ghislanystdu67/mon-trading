from datetime import datetime, time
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
  st.session_state.journal_virtuel = []
if "ajustements_auto" not in st.session_state:
  st.session_state.ajustements_auto = {}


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
            "BTC : sens aligné sur la structure et le mouvement récent du"
            " graphique."
        ),
    }
  if cat == "or":
    return {
        "nom": "Or (GC=F)",
        "focus": (
            "Or : sens aligné sur le graphique actuel + CRT-D-H/L, OB H1/H4,"
            " $$$ et Fibonacci 0.5–0.786."
        ),
    }
  return {
      "nom": "Pétrole Brent (BZ=F)",
      "focus": (
          "Pétrole : sens aligné sur le graphique actuel, avec suivi des"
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
              " 00:00 (attention aux transitions vers 00:00)."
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


def obtenir_ajustement_auto(cle_plan: str) -> dict:
  if cle_plan not in st.session_state.ajustements_auto:
    st.session_state.ajustements_auto[cle_plan] = {
        "mult_stop_bonus": 0.0,
        "marge_entree_bonus": 0.0,
        "wins": 0,
        "losses": 0,
        "tp1_hits": 0,
        "tp2_hits": 0,
        "tp3_hits": 0,
        "entries_hits": 0,
        "dernier_ajustement": "Apprentissage continu actif (Yahoo + repère XTB)",
    }
  return st.session_state.ajustements_auto[cle_plan]


def calculer_probabilites_paliers(
    prix_v: float,
    entree_v: float,
    stop_v: float,
    tp1_v: float,
    tp2_v: float,
    tp3_v: float,
    atr_g: float,
    score_sens: int,
    trois_validees: bool,
    aligne_journee: bool,
    aj_auto: dict,
) -> dict:
  atr_ref = max(atr_g, prix_v * 0.001, 1e-9)
  wins = int(aj_auto.get("wins", 0))
  losses = int(aj_auto.get("losses", 0))
  total_clotures = wins + losses
  taux_histo = (wins / total_clotures) if total_clotures > 0 else 0.58
  bonus_histo = (taux_histo - 0.55) * 28.0

  bonus_structure = (
      (score_sens - 4) * 2.5
      + (6.0 if trois_validees else 0.0)
      + (5.0 if aligne_journee else -4.0)
      + bonus_histo
  )

  # Probabilité de toucher l'entrée idéale (plus proche = plus probable)
  dist_entree_atr = abs(prix_v - entree_v) / atr_ref
  if dist_entree_atr <= 0.12:
    p_entree = 92
  else:
    p_entree = int(
        round(np.clip(84.0 * np.exp(-0.55 * dist_entree_atr) + 12.0, 22, 95))
    )

  # Probabilités décroissantes du TP1 -> TP2 -> TP3 à partir de l'entrée
  d_tp1 = abs(tp1_v - entree_v) / atr_ref
  d_tp2 = abs(tp2_v - entree_v) / atr_ref
  d_tp3 = abs(tp3_v - entree_v) / atr_ref
  d_stop = max(0.15, abs(entree_v - stop_v) / atr_ref)

  p_tp1 = int(
      round(
          np.clip(
              72.0 * np.exp(-0.32 * max(0.0, d_tp1 - 0.4)) + bonus_structure,
              20,
              91,
          )
      )
  )
  p_tp2 = int(
      round(
          np.clip(
              min(
                  p_tp1 - 8,
                  56.0 * np.exp(-0.30 * max(0.0, d_tp2 - 0.8))
                  + bonus_structure * 0.85,
              ),
              12,
              82,
          )
      )
  )
  p_tp3 = int(
      round(
          np.clip(
              min(
                  p_tp2 - 8,
                  40.0 * np.exp(-0.28 * max(0.0, d_tp3 - 1.2))
                  + bonus_structure * 0.70,
              ),
              6,
              72,
          )
      )
  )
  p_stop = int(
      round(
          np.clip(
              62.0 * np.exp(-0.58 * d_stop) - bonus_structure * 0.65 + 14.0,
              8,
              78,
          )
      )
  )

  return {
      "p_entree": p_entree,
      "p_tp1": p_tp1,
      "p_tp2": p_tp2,
      "p_tp3": p_tp3,
      "p_stop": p_stop,
  }


def mettre_a_jour_trade_virtuel(
    cle_plan: str,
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
) -> dict:
  aj = obtenir_ajustement_auto(cle_plan)
  tv = st.session_state.trades_virtuels.get(cle_plan)
  source_flux = (
      f"Repère XTB ({offset_repere:+.4f})"
      if offset_repere != 0.0
      else "Yahoo Finance (décalé auto)"
  )

  # Créer un trade virtuel si inexistant ou si l'ancien est déjà clôturé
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
        "offset_suivi": offset_repere,
        "source_flux": source_flux,
        "statut": "EN ATTENTE D'ENTRÉE",
        "entree_touchee": False,
        "tp1_ok": False,
        "tp2_ok": False,
        "tp3_ok": False,
        "maj": heure_paris_maintenant(),
    }
    st.session_state.trades_virtuels[cle_plan] = tv

  # Si l'utilisateur vient d'entrer ou modifier un repère XTB, recaler le trade virtuel en cours
  if abs(float(tv.get("offset_suivi", 0.0)) - offset_repere) > 1e-9:
    delta_off = offset_repere - float(tv.get("offset_suivi", 0.0))
    tv["entree"] += delta_off
    tv["stop"] += delta_off
    tv["tp1"] += delta_off
    tv["tp2"] += delta_off
    tv["tp3"] += delta_off
    tv["offset_suivi"] = offset_repere
    tv["source_flux"] = source_flux

  # Mettre à jour les cibles si encore en attente d'entrée et même sens
  if not tv["entree_touchee"] and tv["est_hausse"] == est_hausse:
    tv["entree"] = entree_v
    tv["stop"] = stop_v
    tv["tp1"] = tp1_v
    tv["tp2"] = tp2_v
    tv["tp3"] = tp3_v

  if tv["est_hausse"]:
    if not tv["entree_touchee"] and (
        prix_v <= tv["entree"] or bas_rapide <= tv["entree"]
    ):
      tv["entree_touchee"] = True
      aj["entries_hits"] += 1
      tv["statut"] = "EN COURS (ENTRÉE TOUCHÉE)"

    if tv["entree_touchee"]:
      if not tv["tp1_ok"] and (
          prix_v >= tv["tp1"] or haut_rapide >= tv["tp1"]
      ):
        tv["tp1_ok"] = True
        aj["tp1_hits"] += 1
      if not tv["tp2_ok"] and (
          prix_v >= tv["tp2"] or haut_rapide >= tv["tp2"]
      ):
        tv["tp2_ok"] = True
        aj["tp2_hits"] += 1
      if prix_v >= tv["tp3"] or haut_rapide >= tv["tp3"]:
        tv["tp3_ok"] = True
        aj["tp3_hits"] += 1
        tv["statut"] = "GAGNÉ (TP3)"
        aj["wins"] += 1
        aj["mult_stop_bonus"] = max(-0.15, aj["mult_stop_bonus"] - 0.03)
        aj["dernier_ajustement"] = (
            f"TP3 atteint ✓ → Stop légèrement resserré"
            f" ({aj['mult_stop_bonus']:+.2f})"
        )
        st.session_state.journal_virtuel.insert(
            0,
            {
                "Heure": heure_paris_maintenant(),
                "Actif": symbole,
                "Flux": tv["source_flux"],
                "Sens": "BUY",
                "Entrée": formater_prix(tv["entree"]),
                "Stop": formater_prix(tv["stop"]),
                "TP1/2/3": (
                    f"{formater_prix(tv['tp1'])} / {formater_prix(tv['tp2'])} /"
                    f" {formater_prix(tv['tp3'])}"
                ),
                "Résultat": "GAGNÉ TP3 ✓",
                "Ajustement": aj["dernier_ajustement"],
            },
        )
      elif prix_v <= tv["stop"] or bas_rapide <= tv["stop"]:
        tv["statut"] = "PERDU (STOP)"
        aj["losses"] += 1
        aj["mult_stop_bonus"] = min(0.60, aj["mult_stop_bonus"] + 0.12)
        aj["marge_entree_bonus"] = min(0.40, aj["marge_entree_bonus"] + 0.08)
        aj["dernier_ajustement"] = (
            "Stop touché 🛑 → Stop élargi (+0.12) & repli plus prudent"
        )
        st.session_state.journal_virtuel.insert(
            0,
            {
                "Heure": heure_paris_maintenant(),
                "Actif": symbole,
                "Flux": tv["source_flux"],
                "Sens": "BUY",
                "Entrée": formater_prix(tv["entree"]),
                "Stop": formater_prix(tv["stop"]),
                "TP1/2/3": (
                    f"{formater_prix(tv['tp1'])} / {formater_prix(tv['tp2'])} /"
                    f" {formater_prix(tv['tp3'])}"
                ),
                "Résultat": "PERDU STOP 🛑",
                "Ajustement": aj["dernier_ajustement"],
            },
        )
      elif tv["tp2_ok"]:
        tv["statut"] = "EN COURS (TP2 ✓ → vise TP3)"
      elif tv["tp1_ok"]:
        tv["statut"] = "EN COURS (TP1 ✓ → vise TP2)"
  else:
    if not tv["entree_touchee"] and (
        prix_v >= tv["entree"] or haut_rapide >= tv["entree"]
    ):
      tv["entree_touchee"] = True
      aj["entries_hits"] += 1
      tv["statut"] = "EN COURS (ENTRÉE TOUCHÉE)"

    if tv["entree_touchee"]:
      if not tv["tp1_ok"] and (
          prix_v <= tv["tp1"] or bas_rapide <= tv["tp1"]
      ):
        tv["tp1_ok"] = True
        aj["tp1_hits"] += 1
      if not tv["tp2_ok"] and (
          prix_v <= tv["tp2"] or bas_rapide <= tv["tp2"]
      ):
        tv["tp2_ok"] = True
        aj["tp2_hits"] += 1
      if prix_v <= tv["tp3"] or bas_rapide <= tv["tp3"]:
        tv["tp3_ok"] = True
        aj["tp3_hits"] += 1
        tv["statut"] = "GAGNÉ (TP3)"
        aj["wins"] += 1
        aj["mult_stop_bonus"] = max(-0.15, aj["mult_stop_bonus"] - 0.03)
        aj["dernier_ajustement"] = (
            f"TP3 atteint ✓ → Stop légèrement resserré"
            f" ({aj['mult_stop_bonus']:+.2f})"
        )
        st.session_state.journal_virtuel.insert(
            0,
            {
                "Heure": heure_paris_maintenant(),
                "Actif": symbole,
                "Flux": tv["source_flux"],
                "Sens": "SELL",
                "Entrée": formater_prix(tv["entree"]),
                "Stop": formater_prix(tv["stop"]),
                "TP1/2/3": (
                    f"{formater_prix(tv['tp1'])} / {formater_prix(tv['tp2'])} /"
                    f" {formater_prix(tv['tp3'])}"
                ),
                "Résultat": "GAGNÉ TP3 ✓",
                "Ajustement": aj["dernier_ajustement"],
            },
        )
      elif prix_v >= tv["stop"] or haut_rapide >= tv["stop"]:
        tv["statut"] = "PERDU (STOP)"
        aj["losses"] += 1
        aj["mult_stop_bonus"] = min(0.60, aj["mult_stop_bonus"] + 0.12)
        aj["marge_entree_bonus"] = min(0.40, aj["marge_entree_bonus"] + 0.08)
        aj["dernier_ajustement"] = (
            "Stop touché 🛑 → Stop élargi (+0.12) & repli plus prudent"
        )
        st.session_state.journal_virtuel.insert(
            0,
            {
                "Heure": heure_paris_maintenant(),
                "Actif": symbole,
                "Flux": tv["source_flux"],
                "Sens": "SELL",
                "Entrée": formater_prix(tv["entree"]),
                "Stop": formater_prix(tv["stop"]),
                "TP1/2/3": (
                    f"{formater_prix(tv['tp1'])} / {formater_prix(tv['tp2'])} /"
                    f" {formater_prix(tv['tp3'])}"
                ),
                "Résultat": "PERDU STOP 🛑",
                "Ajustement": aj["dernier_ajustement"],
            },
        )
      elif tv["tp2_ok"]:
        tv["statut"] = "EN COURS (TP2 ✓ → vise TP3)"
      elif tv["tp1_ok"]:
        tv["statut"] = "EN COURS (TP1 ✓ → vise TP2)"

  tv["maj"] = heure_paris_maintenant()
  st.session_state.journal_virtuel = st.session_state.journal_virtuel[:40]
  return {**tv, **aj}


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
      "crt_d_h": crt_d_h,
      "crt_d_l": crt_d_l,
      "position_txt": position_txt,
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
        evenement_smc = f"Cassure au-dessus de {formater_prix(max(h_prev, h_last))}"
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
  elif biais_structure is True and float(closes[-1]) < float(
      EMAIndicator(close=df["Close"], window=min(21, n)).ema_indicator().iloc[-1]
  ):
    phase_cycle = "Retracement / Correction"
  elif biais_structure is False and float(closes[-1]) > float(
      EMAIndicator(close=df["Close"], window=min(21, n)).ema_indicator().iloc[-1]
  ):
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


def calculer_entree_optimale(
    hausse_b: bool,
    prix_v: float,
    atr_g: float,
    spread_val: float,
    liq: dict,
    dist_s: float,
    marge_bonus: float = 0.0,
) -> tuple[float, str]:
  fib_info = liq["fib_info"]
  obs = liq["obs"]
  marge_stop = max(
      atr_g * (0.45 + marge_bonus), dist_s * 0.35, prix_v * 0.0015
  )

  if hausse_b:
    candidats_bas = [prix_v]
    if fib_info["fib_618"] < prix_v:
      candidats_bas.append(float(fib_info["fib_618"]))
    if fib_info["fib_786"] < prix_v:
      candidats_bas.append(float(fib_info["fib_786"]))
    if obs.get("demand"):
      haut_dem = float(obs["demand"]["haut"])
      if haut_dem < prix_v:
        candidats_bas.append(haut_dem)

    cible_basse = min(candidats_bas)
    stop_estime = max(0.0001, cible_basse - dist_s)
    if cible_basse <= stop_estime + marge_stop:
      cible_basse = min(prix_v, stop_estime + marge_stop)
    entree_ideale = max(0.0001, cible_basse + spread_val)

    if prix_v <= cible_basse + max(atr_g * 0.25, prix_v * 0.001):
      etat_entree = "Zone basse atteinte (bon moment BUY)"
    else:
      etat_entree = f"Repli visé vers le bas ({formater_prix(entree_ideale)})"
    return entree_ideale, etat_entree

  candidats_hauts = [prix_v]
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

  if prix_v >= cible_haute - max(atr_g * 0.25, prix_v * 0.001):
    etat_entree = "Zone haute atteinte (bon moment SELL)"
  else:
    etat_entree = f"Rebond visé vers le haut ({formater_prix(entree_ideale)})"
  return entree_ideale, etat_entree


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
  ralentissement = bool(corps_moyen_3 < atr_v * 0.35 or abs(pente_2) < atr_v * 0.18)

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

  sens_brut = sens_cible
  structure_txt = f"{smc['structure_label']} | {smc['evenement_smc']}"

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
      "sens_brut": sens_brut,
      "retournement_rapide": retournement_structurel,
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
      "plus_bas_8": float(np.min(lows[-8:])) if n >= 8 else float(np.min(lows)),
      "plus_haut_8": (
          float(np.max(highs[-8:])) if n >= 8 else float(np.max(highs))
      ),
  }


config_horizon = {
    "1h (moyen)": {"periode": "2mo", "intervalle": "1h", "mult_stop": 1.15},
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

# En semaine : Or (GC=F) en premier ; le week-end : BTC (BTC-USD) en premier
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
    "Bougies graphique ('à l'heure')",
    options=["1h (moyen)", "15m (rapide)", "1d (journalier)"],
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
    st.session_state.plans_actifs.pop(f"{actif_cible}|{cfg['intervalle']}", None)
    st.session_state.dernier_calcul_actif.pop(actif_cible, None)
    st.rerun()
if col_r2.button("Reset repère"):
  st.session_state.ecarts_reperes.pop(actif_cible, None)
  st.session_state[cle_input_repere] = float(
      round(prix_brut_repere, 4) if prix_brut_repere > 0 else 0.0
  )
  st.session_state.plans_actifs.pop(f"{actif_cible}|{cfg['intervalle']}", None)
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
    "Risque / trade (%)", min_value=0.5, max_value=10.0, value=1.5, step=0.5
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
  st.session_state.dernier_calcul_actif.clear()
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

  cle_prix_brut = f"prix_brut_{symbole}"
  cle_maj_prix = f"maj_prix_{symbole}"
  prix_brut_prec = st.session_state.get(cle_prix_brut)
  if prix_brut_prec is None or abs(prix_brut_v - float(prix_brut_prec)) > 1e-9:
    st.session_state[cle_prix_brut] = prix_brut_v
    st.session_state[cle_maj_prix] = heure_paris_maintenant()
  dernier_chgt_brut = st.session_state.get(
      cle_maj_prix, heure_paris_maintenant()
  )

  cle_plan = f"{symbole}|{cfg['intervalle']}"
  aj_auto = obtenir_ajustement_auto(cle_plan)
  plan_existant = st.session_state.plans_actifs.get(cle_plan)
  sens_prec = (
      bool(plan_existant["est_hausse"]) if plan_existant is not None else None
  )

  liq = calculer_liquidite_et_structure(
      df_graph_out, prix_g, atr_g, sens_precedent=sens_prec
  )
  hausse_b, bougies_validees, trois_validees = evaluer_3_bougies_persistant(
      df_graph_out,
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
  dist_s = max(atr_g * mult_stop_effectif, prix_v * 0.003)
  pas_secours = max(atr_g * 0.85, prix_v * 0.004)

  tp1_atteint_plan = False
  tp2_atteint_plan = False
  tp3_franchi_plan = False
  stop_touche_plan = False
  recalibre_apres_stop = False
  note_paliers = f"Plan aligné {cfg['intervalle']}"

  haut_rapide = float(df_calc_out["High"].iloc[-3:].max())
  bas_rapide = float(df_calc_out["Low"].iloc[-3:].min())

  if plan_existant is not None:
    est_h_prev = bool(plan_existant["est_hausse"])
    if est_h_prev:
      tp1_atteint_plan = (
          prix_v >= plan_existant["tp1"]
          or haut_rapide >= plan_existant["tp1"]
      )
      tp2_atteint_plan = (
          prix_v >= plan_existant["tp2"]
          or haut_rapide >= plan_existant["tp2"]
      )
      tp3_franchi_plan = (
          prix_v >= plan_existant["tp3"]
          or haut_rapide >= plan_existant["tp3"]
      )
      stop_touche_plan = (
          prix_v <= plan_existant["stop"]
          or bas_rapide <= plan_existant["stop"]
      )
    else:
      tp1_atteint_plan = (
          prix_v <= plan_existant["tp1"]
          or bas_rapide <= plan_existant["tp1"]
      )
      tp2_atteint_plan = (
          prix_v <= plan_existant["tp2"]
          or bas_rapide <= plan_existant["tp2"]
      )
      tp3_franchi_plan = (
          prix_v <= plan_existant["tp3"]
          or bas_rapide <= plan_existant["tp3"]
      )
      stop_touche_plan = (
          prix_v >= plan_existant["stop"]
          or haut_rapide >= plan_existant["stop"]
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
      entree_v, etat_entree_txt = calculer_entree_optimale(
          hausse_b,
          prix_v,
          atr_g,
          spread_val,
          liq,
          dist_s,
          marge_bonus=float(aj_auto["marge_entree_bonus"]),
      )
      if hausse_b:
        base_bas = min(liq["plus_bas_8"], plan_existant["stop"])
        stop_v = max(
            0.0001, base_bas - max(atr_g * 0.55, pas_secours * 0.4)
        )
        tp1_v = max(entree_v + pas_secours, plan_existant["tp1"], bsl[0])
        tp2_v = max(tp1_v + pas_secours * 0.8, plan_existant["tp2"], bsl[1])
        tp3_v = max(tp2_v + pas_secours * 0.8, plan_existant["tp3"], bsl[2])
        lim_v = tp1_v
        direction_txt = "SCÉNARIO BUY RECALIBRÉ (APRÈS STOP) → ACHETER"
      else:
        base_haut = max(liq["plus_haut_8"], plan_existant["stop"])
        stop_v = base_haut + max(atr_g * 0.55, pas_secours * 0.4)
        tp1_v = max(
            0.0001, min(entree_v - pas_secours, plan_existant["tp1"], ssl[0])
        )
        tp2_v = max(
            0.0001,
            min(tp1_v - pas_secours * 0.8, plan_existant["tp2"], ssl[1]),
        )
        tp3_v = max(
            0.0001,
            min(tp2_v - pas_secours * 0.8, plan_existant["tp3"], ssl[2]),
        )
        lim_v = tp1_v
        direction_txt = "SCÉNARIO SELL RECALIBRÉ (APRÈS STOP) → VENDRE"
      note_paliers = (
          "Stop touché puis retour dans le sens prévu → Stop élargi & TP1-TP3"
          " recalibrés"
      )
    elif not tp3_franchi_plan and est_h_prev == hausse_b:
      entree_v, etat_entree_txt = calculer_entree_optimale(
          hausse_b,
          prix_v,
          atr_g,
          spread_val,
          liq,
          dist_s,
          marge_bonus=float(aj_auto["marge_entree_bonus"]),
      )
      tp1_v = plan_existant["tp1"]
      lim_v = plan_existant["limite"]
      stop_v = plan_existant["stop"]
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
        tp2_v = plan_existant["tp2"]
        tp3_v = plan_existant["tp3"]
        note_paliers = "Plan maintenu jusqu'à TP1"
    else:
      entree_v, etat_entree_txt = calculer_entree_optimale(
          hausse_b,
          prix_v,
          atr_g,
          spread_val,
          liq,
          dist_s,
          marge_bonus=float(aj_auto["marge_entree_bonus"]),
      )
      if hausse_b:
        tp1_v = max(entree_v + pas_secours + spread_val * 0.5, bsl[0])
        tp2_v = max(tp1_v + pas_secours * 0.8, bsl[1])
        tp3_v = max(tp2_v + pas_secours * 0.8, bsl[2])
        lim_v = tp1_v
        stop_v = max(0.0001, entree_v - dist_s)
        direction_txt = "SCÉNARIO BUY (HAUSSE) → ACHETER"
      else:
        tp1_v = max(
            0.0001, min(entree_v - pas_secours - spread_val * 0.5, ssl[0])
        )
        tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.8, ssl[1]))
        tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.8, ssl[2]))
        lim_v = tp1_v
        stop_v = entree_v + dist_s
        direction_txt = "SCÉNARIO SELL (BAISSE) → VENDRE"
  else:
    entree_v, etat_entree_txt = calculer_entree_optimale(
        hausse_b,
        prix_v,
        atr_g,
        spread_val,
        liq,
        dist_s,
        marge_bonus=float(aj_auto["marge_entree_bonus"]),
    )
    if hausse_b:
      tp1_v = max(entree_v + pas_secours + spread_val * 0.5, bsl[0])
      tp2_v = max(tp1_v + pas_secours * 0.8, bsl[1])
      tp3_v = max(tp2_v + pas_secours * 0.8, bsl[2])
      lim_v = tp1_v
      stop_v = max(0.0001, entree_v - dist_s)
      direction_txt = "SCÉNARIO BUY (HAUSSE) → ACHETER"
    else:
      tp1_v = max(
          0.0001, min(entree_v - pas_secours - spread_val * 0.5, ssl[0])
      )
      tp2_v = max(0.0001, min(tp1_v - pas_secours * 0.8, ssl[1]))
      tp3_v = max(0.0001, min(tp2_v - pas_secours * 0.8, ssl[2]))
      lim_v = tp1_v
      stop_v = entree_v + dist_s
      direction_txt = "SCÉNARIO SELL (BAISSE) → VENDRE"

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
  )

  base_score = liq["score_hausse"] if hausse_b else liq["score_baisse"]
  probas = calculer_probabilites_paliers(
      prix_v=prix_v,
      entree_v=entree_v,
      stop_v=stop_v,
      tp1_v=tp1_v,
      tp2_v=tp2_v,
      tp3_v=tp3_v,
      atr_g=atr_g,
      score_sens=base_score,
      trois_validees=trois_validees,
      aligne_journee=aligne_journee,
      aj_auto=aj_auto,
  )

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

  marge_alerte = max(atr_g * 0.25, prix_v * 0.0015)
  ajuste_ctx = 0
  if "favorable" in contexte_txt.lower():
    ajuste_ctx += 8
  elif "défavorable" in contexte_txt.lower() or "fragile" in contexte_txt.lower():
    ajuste_ctx -= 10
  if aligne_journee and biais_j is not None:
    ajuste_ctx += 6
  elif biais_j is not None and not aligne_journee:
    ajuste_ctx -= 8

  if hausse_b:
    invalidation_touchee = (prix_v <= stop_v) and not recalibre_apres_stop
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
        f"[{statut_confirmation} | {alignement_txt}] HAUSSE (BUY) — Entrée"
        f" idéale {formater_prix(entree_v)} ({probas['p_entree']}%) → TP1"
        f" {formater_prix(tp1_v)} ({probas['p_tp1']}%) → TP2"
        f" {formater_prix(tp2_v)} ({probas['p_tp2']}%) → TP3"
        f" {formater_prix(tp3_v)} ({probas['p_tp3']}%) | Risque Stop :"
        f" {probas['p_stop']}%"
    )
    scenarios = [
        (
            "Scénario 1 (Entrée basse & BUY) : viser l'entrée idéale autour"
            f" de {formater_prix(entree_v)} (chance {probas['p_entree']}%) puis"
            f" TP1 {formater_prix(tp1_v)} ({probas['p_tp1']}%) → TP2"
            f" {formater_prix(tp2_v)} ({probas['p_tp2']}%) → TP3"
            f" {formater_prix(tp3_v)} ({probas['p_tp3']}%)."
        ),
        (
            "Scénario 2 (BOS / CHoCH & OB) : surveiller"
            f" {liq['evenement_smc']}, la zone OB/FVG et le VWAP"
            f" ({formater_prix(liq['vwap'])})."
        ),
        (
            "Scénario 3 (Invalidation BUY) : passage sous"
            f" {formater_prix(stop_v)} (risque {probas['p_stop']}%) → scénario"
            " BUY annulé."
        ),
    ]
  else:
    invalidation_touchee = (prix_v >= stop_v) and not recalibre_apres_stop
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
        f"[{statut_confirmation} | {alignement_txt}] BAISSE (SELL) — Entrée"
        f" idéale {formater_prix(entree_v)} ({probas['p_entree']}%) → TP1"
        f" {formater_prix(tp1_v)} ({probas['p_tp1']}%) → TP2"
        f" {formater_prix(tp2_v)} ({probas['p_tp2']}%) → TP3"
        f" {formater_prix(tp3_v)} ({probas['p_tp3']}%) | Risque Stop :"
        f" {probas['p_stop']}%"
    )
    scenarios = [
        (
            "Scénario 1 (Entrée haute & SELL) : viser l'entrée idéale autour"
            f" de {formater_prix(entree_v)} (chance {probas['p_entree']}%) puis"
            f" TP1 {formater_prix(tp1_v)} ({probas['p_tp1']}%) → TP2"
            f" {formater_prix(tp2_v)} ({probas['p_tp2']}%) → TP3"
            f" {formater_prix(tp3_v)} ({probas['p_tp3']}%)."
        ),
        (
            "Scénario 2 (BOS / CHoCH & OB) : surveiller"
            f" {liq['evenement_smc']}, la zone Supply/FVG et le VWAP"
            f" ({formater_prix(liq['vwap'])})."
        ),
        (
            "Scénario 3 (Invalidation SELL) : reprise au-dessus de"
            f" {formater_prix(stop_v)} (risque {probas['p_stop']}%) → scénario"
            " SELL annulé."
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
        f" (risque {probas['p_stop']}%) pas encore touché(e)."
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
      "suivi_virtuel": suivi_virtuel,
      "probas": probas,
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
  probas = cible_courante["probas"]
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

  # Résumé permanent du suivi virtuel sur Or (GC=F) ET BTC (BTC-USD)
  resume_double = []
  for sym_double, lib_double in [("GC=F", "Or (GC=F)"), ("BTC-USD", "BTC (BTC-USD)")]:
    calc_d = tous_calculs.get(sym_double)
    if calc_d is not None:
      sv_d = calc_d["suivi_virtuel"]
      pr_d = calc_d["probas"]
      mode_d = (
          f"XTB {calc_d['offset_repere']:+.2f}"
          if calc_d["offset_repere"] != 0.0
          else "Yahoo décalé"
      )
      resume_double.append(
          f"<b>{lib_double}</b> [{mode_d}] : {sv_d['statut']} (Bilan"
          f" {sv_d['wins']}W/{sv_d['losses']}L | Entrée {pr_d['p_entree']}% •"
          f" TP1 {pr_d['p_tp1']}% • TP2 {pr_d['p_tp2']}% • TP3"
          f" {pr_d['p_tp3']}% • Stop {pr_d['p_stop']}%)"
      )
  resume_double_html = " &nbsp;|&nbsp; ".join(resume_double)

  st.markdown(
      f"""
      <div class="box-dual">
        🗓️ <b>Ce que voit la Journée (1d) :</b> {j_info['sens_txt']} — Structure : <b>{j_info['structure']}</b> | Cycle : <b>{j_info['phase']}</b> | Repère : <b>{j_info['evenement']}</b><br/>
        ⏱️ <b>Ce que tu vois à l'heure ({horizon_choix} / {cible_courante['source_chiffres_txt']}) :</b> <b>{cible_courante['alignement_txt']}</b> — Zone : <b>{liq_info['fib_info']['position_txt']}</b> (0.5 : {formater_prix(liq_info['fib_info']['eq_50'])} | 0.618 : {formater_prix(liq_info['fib_info']['fib_618'])} | 0.786 : {formater_prix(liq_info['fib_info']['fib_786'])})<br/>
        🤖 <b>Apprentissage continu Or & BTC :</b> {resume_double_html}<br/>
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
  elif cible_courante["recalibre_apres_stop"] or cible_courante["invalidation_proche"]:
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
          🎯 <b>{cible_courante['note_paliers']}</b> ({cible_courante['etat_niveaux_txt']}) — TP2 : {formater_prix(tp2_auto)} ({probas['p_tp2']}%) | TP3 : {formater_prix(tp3_auto)} ({probas['p_tp3']}%)
        </div>
        """,
        unsafe_allow_html=True,
    )

  st.markdown(
      f"""
      <div class="box-favori">
        ⭐ <b>Scénario favorisé (le plus probable) :</b> {cible_courante['scenario_favori']}<br/>
        <span style="font-size:0.85rem;color:#93c5fd;">Suivi niveaux : <b>{cible_courante['etat_niveaux_txt']}</b> | {p_actif['focus']}</span>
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
          <div class="chip">🎯 <b>Entrée idéale ({probas['p_entree']}% chance) :</b> {formater_prix(entree_auto)} <span style="color:#93c5fd;">({cible_courante['etat_entree_txt']})</span></div>
          <div class="chip">🛑 <b>Stop ({probas['p_stop']}% risque) :</b> {formater_prix(stop_auto)}</div>
          <div class="chip">🎯 <b>TP1 {'✓' if cible_courante['tp1_atteint'] else ''} ({probas['p_tp1']}% chance) :</b> {formater_prix(tp1_auto)}</div>
          <div class="chip">🔁 <b>TP2 {'✓' if cible_courante['tp2_atteint'] else ''} ({probas['p_tp2']}% chance) :</b> {formater_prix(tp2_auto)}</div>
          <div class="chip">⚡ <b>TP3 {'✓' if cible_courante['tp3_franchi'] else ''} ({probas['p_tp3']}% chance) :</b> {formater_prix(tp3_auto)}</div>
          <div class="chip">✅ <b>Limite auto (= TP1) :</b> {formater_prix(lim_auto)}</div>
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
          f"Entrée : {formater_prix(entree_auto)} ({probas['p_entree']}%)"
      ),
      delta_color="off",
  )
  m2.metric(
      f"TP1 ({probas['p_tp1']}% chance)",
      formater_prix(lim_auto),
      delta=f"+{cible_courante['gain_eur']:.2f} € net visés",
  )
  m3.metric(
      f"Stop ({probas['p_stop']}% risque)",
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

  fig.add_trace(
      go.Scatter(
          x=df_cible.index,
          y=df_cible["EMA_21"],
          name="EMA 9",
          line=dict(width=1.4, color="#38bdf8"),
      ),
      row=1,
      col=1,
  )
  fig.add_trace(
      go.Scatter(
          x=df_cible.index,
          y=df_cible["EMA_50"],
          name="EMA 21",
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

  if est_hausse:
    point_retest = max(
        stop_auto + abs(entree_auto - stop_auto) * 0.25,
        min(prix_act, fib_info["fib_618"]),
    )
  else:
    point_retest = min(
        stop_auto - abs(stop_auto - entree_auto) * 0.25,
        max(prix_act, fib_info["eq_50"]),
    )

  x_proj = [
      df_cible.index[-1],
      df_cible.index[-1] + pas_temps * 2,
      df_cible.index[-1] + pas_temps * 5,
      df_cible.index[-1] + pas_temps * 8,
      df_cible.index[-1] + pas_temps * 11,
  ]
  y_proj = [
      prix_act,
      float(point_retest),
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
          name="Scénario retest → impulsion (TP1→TP3)",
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
      annotation_text=f"TP1 / $$$ ({formater_prix(lim_auto)})",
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
      "🤖 Journal virtuel & auto-ajustement Or / BTC (hors graphique)",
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
          "Suivi continu actif sur Or (GC=F) et BTC (BTC-USD) : tourne en"
          " décalé Yahoo Finance par défaut, bascule sur ton repère XTB dès"
          " que tu le cales, et enregistre ici chaque Entrée, Stop et"
          " TP1/TP2/TP3."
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
            <tr>
              <td><b>BUY / SELL</b></td>
              <td>Achat / Vente</td>
              <td><b>BUY</b> = on parie que le prix va monter. <b>SELL</b> = on parie que le prix va descendre.</td>
            </tr>
            <tr>
              <td><b>Entrée idéale</b></td>
              <td>Zone d'entrée optimisée</td>
              <td>Le niveau visé pour acheter plutôt <b>en bas</b> (sur repli) ou vendre plutôt <b>en haut</b> (sur rebond) afin de maximiser le gain potentiel.</td>
            </tr>
            <tr>
              <td><b>TP1 / TP2 / TP3</b></td>
              <td>Take Profit 1, 2, 3</td>
              <td>Les 3 paliers d'objectifs de gain où le prix a des chances d'aller (du plus proche au plus loin).</td>
            </tr>
            <tr>
              <td><b>Stop / Invalidation</b></td>
              <td>Stop-Loss</td>
              <td>Le prix limite de sécurité : si le marché le touche, le scénario est annulé pour couper la perte.</td>
            </tr>
            <tr>
              <td><b>Spread</b></td>
              <td>Écart achat / vente</td>
              <td>La petite différence de prix prise par le courtier (ex. XTB) au moment d'ouvrir une position.</td>
            </tr>
            <tr>
              <td><b>BSL (ou $$$)</b></td>
              <td>Buy-Side Liquidity</td>
              <td>Réserve d'ordres située <b>au-dessus</b> des anciens sommets (zone souvent attirée quand ça monte).</td>
            </tr>
            <tr>
              <td><b>SSL</b></td>
              <td>Sell-Side Liquidity</td>
              <td>Réserve d'ordres située <b>en dessous</b> des anciens creux (zone souvent attirée quand ça descend).</td>
            </tr>
            <tr>
              <td><b>EQH / EQL</b></td>
              <td>Equal Highs / Equal Lows</td>
              <td>Plusieurs sommets (EQH) ou plusieurs creux (EQL) presque au même niveau : zone de liquidité importante.</td>
            </tr>
            <tr>
              <td><b>HH / HL</b></td>
              <td>Higher High / Higher Low</td>
              <td>Sommets et creux de plus en plus hauts = signe d'une tendance <b>haussière</b>.</td>
            </tr>
            <tr>
              <td><b>LH / LL</b></td>
              <td>Lower High / Lower Low</td>
              <td>Sommets et creux de plus en plus bas = signe d'une tendance <b>baissière</b>.</td>
            </tr>
            <tr>
              <td><b>BOS</b></td>
              <td>Break of Structure</td>
              <td>Cassure franche d'un sommet ou d'un creux qui confirme que la tendance continue dans le même sens.</td>
            </tr>
            <tr>
              <td><b>CHoCH</b></td>
              <td>Change of Character</td>
              <td>Premier vrai retournement de structure (ex. une hausse casse son dernier creux et passe en baisse).</td>
            </tr>
            <tr>
              <td><b>OB (Demand / Supply)</b></td>
              <td>Orderblock</td>
              <td>Zone où les gros acheteurs (<b>Demand</b>, bleu/vert) ou gros vendeurs (<b>Supply</b>, rouge) ont lancé un gros mouvement.</td>
            </tr>
            <tr>
              <td><b>FVG / Imbalance</b></td>
              <td>Fair Value Gap</td>
              <td>Trou / déséquilibre laissé entre 3 bougies lors d'un mouvement rapide : le prix revient souvent le combler.</td>
            </tr>
            <tr>
              <td><b>CRT-D-H / CRT-D-L</b></td>
              <td>Candle Range Theory High / Low</td>
              <td>Le point le plus haut (<b>H</b>) et le point le plus bas (<b>L</b>) de la plage récente (24 bougies).</td>
            </tr>
            <tr>
              <td><b>Fib 0.5 / 0.618 / 0.786</b></td>
              <td>Retracements de Fibonacci</td>
              <td>Niveaux de repli classiques (50%, 61.8%, 78.6%) où le prix rebondit souvent avant de repartir.</td>
            </tr>
            <tr>
              <td><b>Discount / Premium</b></td>
              <td>Zone basse / Zone haute</td>
              <td><b>Discount</b> (&lt; 0.5) = prix « en promo » (favorable aux achats). <b>Premium</b> (&gt; 0.5) = prix « cher » (favorable aux ventes/prises de profit).</td>
            </tr>
            <tr>
              <td><b>VWAP</b></td>
              <td>Volume Weighted Average Price</td>
              <td>Prix moyen pondéré par les volumes : sert d'aimant et de repère entre acheteurs et vendeurs.</td>
            </tr>
            <tr>
              <td><b>EMA 9 / EMA 21</b></td>
              <td>Moyennes Mobiles Exponentielles</td>
              <td>Courbes qui suivent le prix moyen récent (rapide = 9, plus lente = 21) pour voir le sens du mouvement.</td>
            </tr>
            <tr>
              <td><b>RSI (14)</b></td>
              <td>Relative Strength Index</td>
              <td>Indicateur de force de 0 à 100 : au-dessus de 70 = surachat (très haut), en dessous de 30 = survente (très bas).</td>
            </tr>
            <tr>
              <td><b>SMC</b></td>
              <td>Smart Money Concepts</td>
              <td>Méthode de lecture du graphique basée sur la liquidité (BSL/SSL), les Orderblocks (OB) et les cassures (BOS/CHoCH).</td>
            </tr>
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
      actif_cible, float(spread_points), contexte_catalyseur, mode_lecture_journee
  )
if donnees_graph is not None:
  afficher_graphique_seul(donnees_graph)

afficher_journal_virtuel()
afficher_lexique_sigles()
