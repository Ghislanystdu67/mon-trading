from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image, ImageDraw, ImageFont
import streamlit as st
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange

try:
  import yfinance as yf
except Exception:
  yf = None

st.set_page_config(page_title="App Trading — 3 Confirmations & Audit", layout="wide")

PARIS_TZ = ZoneInfo("Europe/Paris")
FICHIER_MEMOIRE = Path("memoire_trading.json")

CATALOGUE_FIGURES = [
    {"Famille": "3 Confirmations", "Nom": "Tendance + Zone S/R + Englobante (R:R >= 2)"},
    {"Famille": "Sweep / Liq", "Nom": "Previous Week Sweep"},
    {"Famille": "Sweep / Liq", "Nom": "PDL Sweep Strategy"},
    {"Famille": "Structure", "Nom": "Wolfe Wave Strategy"},
    {"Famille": "SMC / Price Action", "Nom": "Rejection Block Strategy"},
    {"Famille": "SMC", "Nom": "MSS + FVG"},
    {"Famille": "Session", "Nom": "AMD"},
    {"Famille": "SMC", "Nom": "IFVG"},
    {"Famille": "SMC", "Nom": "Breaker Block"},
    {"Famille": "Tendance", "Nom": "Golden / Death Cross"},
]

st.session_state.setdefault("nonce_fetch", 0)
st.session_state.setdefault("zoom_pause_active", False)
st.session_state.setdefault("zoom_reset_seq", 0)
st.session_state.setdefault("nb_bougies_visibles", 120)
st.session_state.setdefault("alignement_direct", {})
st.session_state.setdefault("dernier_alignement_log", {})
st.session_state.setdefault("dernier_calcul_actif", {})
st.session_state.setdefault("ajustements_auto", {})
st.session_state.setdefault("backtest_cache", {})
st.session_state.setdefault("trades_virtuels", {})
st.session_state.setdefault("plans_actifs", {})
st.session_state.setdefault("briefs_veille", {})
st.session_state.setdefault("journal_virtuel", [])
st.session_state.setdefault("dernier_cycle_30m", "")

st.markdown(
    """
    <style>
      .box-brief, .box-open, .box-closed, .box-timing-go, .box-timing-wait,
      .box-dual, .box-signal, .box-liq, .box-chart-hdr, .box-legende-pie {
        background:#0f172a;border:1px solid #1e293b;border-radius:10px;
        padding:10px 12px;margin:6px 0;font-size:0.9rem;color:#e2e8f0;
      }
      .box-open { border-color:#10b981; }
      .box-closed { border-color:#ef4444; }
      .box-timing-go { border-color:#22c55e; }
      .box-timing-wait { border-color:#f59e0b; }
      .chips { display:flex;flex-wrap:wrap;gap:6px;margin-top:6px; }
      .chip { background:#111827;border:1px solid #334155;border-radius:6px;padding:3px 8px;font-size:0.8rem; }
      .tag-up { background:#064e3b;color:#6ee7b7;padding:2px 8px;border-radius:6px;font-weight:700; }
      .tag-down { background:#7f1d1d;color:#fca5a5;padding:2px 8px;border-radius:6px;font-weight:700; }
      .tag-wait { background:#78350f;color:#fde68a;padding:2px 8px;border-radius:6px;font-weight:700; }
      .bande-wrap { position:relative;height:14px;background:#1e293b;border-radius:7px;margin-top:8px;overflow:hidden; }
      .bande-stop { position:absolute;top:0;height:100%;background:rgba(239,68,68,0.55); }
      .bande-tp { position:absolute;top:0;height:100%;background:rgba(16,185,129,0.55); }
      .bande-curseur { position:absolute;top:-2px;width:4px;height:18px;background:#f8fafc; }
      .bande-legend { display:flex;justify-content:space-between;flex-wrap:wrap;font-size:0.76rem;color:#94a3b8;margin-top:4px; }
      .table-lexique { width:100%;border-collapse:collapse;font-size:0.86rem; }
      .table-lexique th, .table-lexique td { border:1px solid #334155;padding:6px 8px;text-align:left; }
    </style>
    """,
    unsafe_allow_html=True,
)


def maintenant_paris() -> datetime:
  return datetime.now(PARIS_TZ)


def heure_paris_maintenant() -> str:
  return maintenant_paris().strftime("%H:%M:%S")


def actif_par_defaut_selon_jour(dt: datetime) -> str:
  return "BTC-USD" if dt.weekday() >= 5 else "GC=F"


def categorie_actif(symbole: str) -> str:
  s = symbole.upper()
  if "BTC" in s or "ETH" in s or "CRYPTO" in s:
    return "crypto"
  if "GC" in s or "XAU" in s or "GOLD" in s:
    return "or"
  return "petrole"


def profil_actif(symbole: str) -> dict:
  cat = categorie_actif(symbole)
  if cat == "crypto":
    return {"nom": "Bitcoin"}
  if cat == "or":
    return {"nom": "Or (Gold)"}
  return {"nom": "Pétrole Brent"}


def statut_marche_actif(symbole: str, dt: datetime) -> dict:
  if categorie_actif(symbole) == "crypto":
    return {"ouvert": True, "label": "Marché crypto ouvert 24/7"}
  if dt.weekday() >= 5:
    return {"ouvert": False, "label": "Marché fermé (week-end)"}
  return {"ouvert": True, "label": "Séance ouverte"}


def _est_nombre_fini(val: float | int | None) -> bool:
  if val is None:
    return False
  try:
    return bool(np.isfinite(float(val)))
  except Exception:
    return False


def formater_prix(val: float | int | None) -> str:
  if not _est_nombre_fini(val):
    return "N/A"
  v = float(val)
  return f"{v:,.4f}" if abs(v) < 100 else f"{v:,.2f}"


def formater_statut_bsl(niveau: float, prix: float, haut_recent: float) -> str:
  return f"{formater_prix(niveau)} ({'balayé' if haut_recent >= niveau else 'au-dessus'})"


def formater_statut_ssl(niveau: float, prix: float, bas_recent: float) -> str:
  return f"{formater_prix(niveau)} ({'balayé' if bas_recent <= niveau else 'en-dessous'})"


def verifier_df_valide(df: pd.DataFrame | None, min_lignes: int = 1) -> bool:
  if df is None or not isinstance(df, pd.DataFrame) or len(df) < min_lignes:
    return False
  return all(c in df.columns for c in ("Open", "High", "Low", "Close"))


def sauvegarder_memoire_disque() -> None:
  payload = {
      "alignement_direct": st.session_state.alignement_direct,
      "ajustements_auto": st.session_state.ajustements_auto,
      "briefs_veille": st.session_state.briefs_veille,
      "journal_virtuel": st.session_state.journal_virtuel[-200:],
  }
  try:
    FICHIER_MEMOIRE.write_text(json.dumps(payload, default=str, ensure_ascii=False), encoding="utf-8")
  except Exception:
    pass


def ajouter_entree_journal(entry: dict) -> None:
  st.session_state.journal_virtuel.append(entry)
  st.session_state.journal_virtuel = st.session_state.journal_virtuel[-200:]
  sauvegarder_memoire_disque()


def _df_synthetique(symbole: str, periode: str, intervalle: str) -> pd.DataFrame:
  n = {"1m": 180, "5m": 220, "15m": 200, "30m": 200, "1h": 180, "1d": 180}.get(intervalle, 160)
  freq = {"1m": "1min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h", "1d": "1D"}.get(intervalle, "5min")
  base = 92000.0 if categorie_actif(symbole) == "crypto" else (2750.0 if categorie_actif(symbole) == "or" else 76.0)
  vol = base * (0.0018 if intervalle in ("1m", "5m") else 0.005)
  rng = np.random.default_rng(abs(hash((symbole, intervalle, st.session_state.nonce_fetch))) % (2**32))
  pas = rng.normal(0.0, vol, size=n)
  closes = base + np.cumsum(pas)
  opens = np.roll(closes, 1)
  opens[0] = base
  highs = np.maximum(opens, closes) + np.abs(rng.normal(vol * 0.4, vol * 0.35, size=n))
  lows = np.minimum(opens, closes) - np.abs(rng.normal(vol * 0.4, vol * 0.35, size=n))
  vols = rng.integers(100, 1500, size=n).astype(float)
  idx = pd.date_range(end=maintenant_paris().replace(tzinfo=None), periods=n, freq=freq)
  return pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols}, index=idx)


@st.cache_data(ttl=25, show_spinner=False)
def _fetch_yf(symbole: str, periode: str, intervalle: str, nonce: int) -> pd.DataFrame:
  if yf is None:
    return pd.DataFrame()
  try:
    df = yf.download(symbole, period=periode, interval=intervalle, progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
      df.columns = df.columns.get_level_values(0)
    if verifier_df_valide(df, min_lignes=1):
      df = df.dropna(subset=["Open", "High", "Low", "Close"]).copy()
      if "Volume" not in df.columns:
        df["Volume"] = 0.0
      return df
  except Exception:
    pass
  return pd.DataFrame()


def charger_donnees(symbole: str, periode: str, intervalle: str, min_lignes: int = 1, utiliser_tick_yf: bool = True) -> pd.DataFrame:
  df = _fetch_yf(symbole, periode, intervalle, st.session_state.nonce_fetch) if utiliser_tick_yf else pd.DataFrame()
  if not verifier_df_valide(df, min_lignes=min_lignes):
    return _df_synthetique(symbole, periode, intervalle)
  return df


def ajouter_niveau_droit(
    fig,
    y_val: float | None,
    texte: str,
    couleur: str,
    row: int | None = None,
    col: int | None = None,
    x_paper: float = 1.002,
    dash: str = "solid",
    width: float = 1.3,
) -> None:
  if not _est_nombre_fini(y_val):
    return
  y_num = float(y_val)
  kw = {"row": row, "col": col} if row is not None and col is not None else {}
  fig.add_hline(y=y_num, line_dash=dash, line_width=width, line_color=couleur, **kw)
  fig.add_annotation(
      xref="paper",
      yref=f"y{'' if row in (None, 1) else row}",
      x=x_paper,
      y=y_num,
      text=f"{texte} {formater_prix(y_num)}",
      showarrow=False,
      xanchor="left",
      yanchor="middle",
      font=dict(size=8, color=couleur),
      bgcolor="rgba(11,15,23,0.85)",
  )


def afficher_plotly_plein_ecran(fig, key: str, config: dict | None = None) -> None:
  st.plotly_chart(fig, use_container_width=True, key=key, config=config or {"scrollZoom": True, "displayModeBar": True})


def extraire_texte_ocr(img: Image.Image) -> str:
  return ""


def detecter_ut_depuis_texte(texte: str, nom_fich: str) -> str:
  t = f"{texte} {nom_fich}".lower()
  if "1d" in t or "daily" in t:
    return "1d"
  if "1h" in t or "h1" in t:
    return "1h"
  if "15m" in t or "m15" in t:
    return "15m"
  return "5m"


def extraire_prix_candidats_ocr(texte: str, prix_ref: float) -> list[float]:
  return []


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


def analyser_3_confirmations_video(df: pd.DataFrame, atr_val: float | None = None) -> dict:
  """
  Règle de la vidéo (60seconde trading) :
  1) Tendance : LH/LL (baissier) ou HH/HL (haussier)
  2) Zone : ancien support cassé devenu résistance (ou inverse) retesté
  3) Bougie : englobante clôturée sur la zone
  + Entrée sous/sur clôture, Stop au-dessus/dessous de la mèche + marge, TP >= 2x risque.
  """
  vide = {
      "valide_3": False,
      "confirmations": 0,
      "sens": 0,
      "tendance_ok": False,
      "zone_ok": False,
      "bougie_ok": False,
      "zone_prix": None,
      "zone_type": "Aucune",
      "bougie_type": "Aucune",
      "entree": None,
      "stop": None,
      "tp_min_2r": None,
      "resume": "0/3 confirmations",
  }
  if not verifier_df_valide(df, min_lignes=20):
    return vide

  opens = df["Open"].to_numpy(dtype=float)
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  n = len(df)

  smc = analyser_structure_smc(df)
  biais = smc["biais_structure"]
  if biais is None:
    ema20 = float(EMAIndicator(close=df["Close"], window=min(20, n)).ema_indicator().iloc[-1])
    ema50 = float(EMAIndicator(close=df["Close"], window=min(50, n)).ema_indicator().iloc[-1])
    biais = True if ema20 > ema50 else (False if ema20 < ema50 else None)
  if biais is None:
    return vide

  sens = 1 if biais else -1
  tendance_ok = True

  # Zone : ancien support cassé -> résistance (pour vente) ou ancienne résistance cassée -> support (pour achat)
  zone_prix = None
  zone_type = "Aucune"
  zone_ok = False
  tol_zone = max(float(atr_val) * 0.35 if _est_nombre_fini(atr_val) else closes[-1] * 0.002, closes[-1] * 0.001)

  if sens == -1:
    for i in range(n - 4, max(2, n - 45), -1):
      support_i = float(lows[i])
      casse_bas = bool(np.any(closes[i + 1 : min(n, i + 8)] < support_i))
      retest_haut = bool(np.max(highs[max(i + 1, n - 6) : n]) >= support_i - tol_zone)
      if casse_bas and retest_haut:
        zone_prix = support_i
        zone_type = "Ex-support → Résistance"
        zone_ok = True
        break
  else:
    for i in range(n - 4, max(2, n - 45), -1):
      resistance_i = float(highs[i])
      casse_haut = bool(np.any(closes[i + 1 : min(n, i + 8)] > resistance_i))
      retest_bas = bool(np.min(lows[max(i + 1, n - 6) : n]) <= resistance_i + tol_zone)
      if casse_haut and retest_bas:
        zone_prix = resistance_i
        zone_type = "Ex-résistance → Support"
        zone_ok = True
        break

  # Bougie : englobante clôturée sur la dernière bougie
  o_prev, c_prev = float(opens[-2]), float(closes[-2])
  o_curr, h_curr, l_curr, c_curr = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
  bougie_ok = False
  bougie_type = "Aucune"
  if sens == -1 and c_prev > o_prev and c_curr < o_curr and o_curr >= c_prev and c_curr <= o_prev:
    bougie_ok = True
    bougie_type = "Englobante baissière"
  elif sens == 1 and c_prev < o_prev and c_curr > o_curr and o_curr <= c_prev and c_curr >= o_prev:
    bougie_ok = True
    bougie_type = "Englobante haussière"

  marge = max((float(atr_val) * 0.15 if _est_nombre_fini(atr_val) else abs(h_curr - l_curr) * 0.2), closes[-1] * 0.0008)
  if sens == -1:
    entree = c_curr - marge * 0.25
    stop = h_curr + marge
    risque = max(stop - entree, closes[-1] * 0.0015)
    tp_min_2r = entree - 2.0 * risque
  else:
    entree = c_curr + marge * 0.25
    stop = max(0.0001, l_curr - marge)
    risque = max(entree - stop, closes[-1] * 0.0015)
    tp_min_2r = entree + 2.0 * risque

  confirmations = int(tendance_ok) + int(zone_ok) + int(bougie_ok)
  valide_3 = confirmations == 3
  return {
      "valide_3": valide_3,
      "confirmations": confirmations,
      "sens": sens,
      "tendance_ok": tendance_ok,
      "zone_ok": zone_ok,
      "bougie_ok": bougie_ok,
      "zone_prix": zone_prix,
      "zone_type": zone_type,
      "bougie_type": bougie_type,
      "entree": float(entree),
      "stop": float(stop),
      "tp_min_2r": float(tp_min_2r),
      "resume": f"{confirmations}/3 ({'VENTE' if sens == -1 else 'ACHAT'} • {bougie_type})",
  }


def analyser_fusion_bougies(df: pd.DataFrame) -> dict:
  if not verifier_df_valide(df, min_lignes=3):
    return {"valide": False, "sens": 0, "motif": "Neutre", "resume": "Neutre", "x_fusion": None, "fusion_high": None, "fusion_low": None}
  o, h, l, c = float(df["Open"].iloc[-2]), float(df["High"].iloc[-2:].max()), float(df["Low"].iloc[-2:].min()), float(df["Close"].iloc[-1])
  corps = abs(c - o)
  amp = max(h - l, 1e-9)
  if c > o and (o - l) > corps * 1.6 and amp > 0:
    return {"valide": True, "sens": 1, "motif": "Fusion Hammer", "resume": "Fusion Hammer (↑)", "x_fusion": df.index[-1], "fusion_high": h, "fusion_low": l}
  if c < o and (h - o) > corps * 1.6 and amp > 0:
    return {"valide": True, "sens": -1, "motif": "Fusion Shooting Star", "resume": "Fusion Shooting Star (↓)", "x_fusion": df.index[-1], "fusion_high": h, "fusion_low": l}
  return {"valide": False, "sens": 0, "motif": "Neutre", "resume": "Neutre", "x_fusion": None, "fusion_high": None, "fusion_low": None}


def analyser_nouvelles_figures_et_courbe(df: pd.DataFrame) -> dict:
  closes = df["Close"].astype(float)
  lows = df["Low"].astype(float)
  highs = df["High"].astype(float)
  ma20 = closes.rolling(min(20, len(df)), min_periods=1).mean()
  ma60 = closes.rolling(min(60, len(df)), min_periods=1).mean()
  pdl = float(lows.iloc[-48:-1].min()) if len(df) >= 50 else float(lows.min())
  pwh = float(highs.iloc[-48:-1].max()) if len(df) >= 50 else float(highs.max())
  pdl_sweep = "PDL Sweep Reclaim" if float(lows.iloc[-3:].min()) < pdl and float(closes.iloc[-1]) > pdl else "Neutre"
  pws = "PWS Buy Sweep" if pdl_sweep != "Neutre" else ("PWS Sell Sweep" if float(highs.iloc[-3:].max()) > pwh and float(closes.iloc[-1]) < pwh else "Neutre")
  wolfe = "Wolfe Wave 5 Reversal" if (len(df) >= 15 and float(closes.iloc[-1]) > float(closes.iloc[-5]) and float(closes.iloc[-5]) < float(closes.iloc[-12])) else "Neutre"
  corps = (closes - df["Open"].astype(float)).abs()
  meche_bas = (np.minimum(closes, df["Open"].astype(float)) - lows)
  rej_active = bool(meche_bas.iloc[-1] > corps.iloc[-1] * 1.8)
  rej_txt = "Rejection Block Bull" if rej_active else "Neutre"
  sens = 1 if (pdl_sweep != "Neutre" or wolfe != "Neutre" or rej_active or float(ma20.iloc[-1]) >= float(ma60.iloc[-1])) else (-1 if "Sell" in pws else 0)
  courbe = (0.55 * closes + 0.25 * ma20 + 0.20 * ma60)
  return {
      "sens": sens,
      "pdl_sweep": pdl_sweep,
      "pws": pws,
      "wolfe_wave": wolfe,
      "rejection_block": rej_txt,
      "rejection_zone": {"low": float(lows.iloc[-1]), "high": float(min(closes.iloc[-1], df["Open"].iloc[-1]))} if rej_active else None,
      "ifvg_zone": None,
      "breaker_zone": None,
      "pdl_level": pdl,
      "epa_target": float(closes.iloc[-1] * 1.008),
      "courbe_prix": courbe,
      "prochaine_direction": "HAUSSE" if sens == 1 else ("BAISSE" if sens == -1 else "NEUTRE"),
      "rr_sweep_ok": True,
      "resume": f"{pdl_sweep} | {wolfe} | {rej_txt}",
  }


def calculer_volume_profile_veille(df_30: pd.DataFrame) -> dict:
  if not verifier_df_valide(df_30, min_lignes=10):
    return {"valide": False, "resume": "VP indisponible", "niveau_rejet": "Aucun", "position_va": "N/A"}
  dates = pd.Series(df_30.index.date)
  jours = sorted(dates.unique())
  date_ref = jours[-2] if len(jours) >= 2 else jours[-1]
  sub = df_30[dates.to_numpy() == date_ref]
  if sub.empty:
    sub = df_30.tail(48)
  high_j1, low_j1 = float(sub["High"].max()), float(sub["Low"].min())
  bins_prix = np.linspace(low_j1, max(high_j1, low_j1 + 1e-6), 24)
  vol = sub["Volume"].fillna(1.0).to_numpy(dtype=float)
  closes = sub["Close"].to_numpy(dtype=float)
  bins_vol, _ = np.histogram(closes, bins=bins_prix, weights=vol)
  centers = 0.5 * (bins_prix[:-1] + bins_prix[1:])
  poc = float(centers[int(np.argmax(bins_vol))])
  vah, val = float(np.percentile(closes, 70)), float(np.percentile(closes, 30))
  prix = float(df_30["Close"].iloc[-1])
  rejet_sens = 1 if prix <= val else (-1 if prix >= vah else 0)
  return {
      "valide": True,
      "date_veille": str(date_ref),
      "poc": poc,
      "vah": vah,
      "val": val,
      "high_j1": high_j1,
      "low_j1": low_j1,
      "moy_veille": {"mid_j1": 0.5 * (high_j1 + low_j1)},
      "bins_prix": centers,
      "bins_vol": bins_vol,
      "rejet_sens": rejet_sens,
      "position_va": "Sous VAL" if prix < val else ("Au-dessus VAH" if prix > vah else "Dans VA"),
      "niveau_rejet": "Rejet VAL" if rejet_sens == 1 else ("Rejet VAH" if rejet_sens == -1 else "Neutre"),
      "resume": f"POC {formater_prix(poc)}",
  }


def calculer_frvp_structure(df: pd.DataFrame, hausse: bool) -> dict:
  if not verifier_df_valide(df, min_lignes=12):
    return {"valide": False, "poc_structure": None, "rejet_poc": False, "etat_retracement": "N/A", "resume": "FRVP N/A"}
  fen = df.tail(48)
  sw_l, sw_h = float(fen["Low"].min()), float(fen["High"].max())
  poc_s = float(fen["Close"].median())
  prix = float(fen["Close"].iloc[-1])
  rejet = abs(prix - poc_s) <= max((sw_h - sw_l) * 0.08, 1e-6)
  return {
      "valide": True,
      "poc_structure": poc_s,
      "swing_low": sw_l,
      "swing_high": sw_h,
      "rejet_poc": rejet,
      "etat_retracement": "Sur POC" if rejet else "En route",
      "resume": f"POC {formater_prix(poc_s)}",
  }


def calculer_sneaky_pivot_m15(symbole: str, df_15: pd.DataFrame, df_30: pd.DataFrame, mode_veille_btc: str = "00:00 UTC") -> dict:
  if not verifier_df_valide(df_15, min_lignes=12):
    return {"valide": False}
  fen = df_15.tail(32)
  kal_h, kal_l = float(fen["High"].max()), float(fen["Low"].min())
  amp = max(kal_h - kal_l, 1e-6)
  next_h, next_l = kal_h + amp * 0.25, kal_l - amp * 0.25
  prix = float(fen["Close"].iloc[-1])
  zone = "VENDRE" if prix >= kal_h else ("ACHETER" if prix <= kal_l else "NEUTRE")
  return {
      "valide": True,
      "date_ref": str(fen.index[-1].date()),
      "kal_high": kal_h,
      "kal_low": kal_l,
      "next_high": next_h,
      "next_low": next_l,
      "zone": zone,
      "action": f"{zone} M15",
      "entree": prix,
      "stop": kal_l if zone == "ACHETER" else kal_h,
      "tp": next_h if zone == "ACHETER" else next_l,
      "filtre_15m_ok": True,
      "minutes_ouverture": 15,
      "bougie_sournoise": "OK",
      "resume": f"{zone} ({formater_prix(prix)})",
  }


def profil_schema_normalise(nom_figure: str) -> np.ndarray:
  x = np.linspace(0.0, 1.0, 36)
  profiles = {
      "Double Bottom": ([0.0, 0.2, 0.5, 0.8, 1.0], [0.8, 0.15, 0.65, 0.18, 0.92]),
      "Double Top": ([0.0, 0.2, 0.5, 0.8, 1.0], [0.2, 0.88, 0.4, 0.85, 0.12]),
      "Rounding Bottom": ([0.0, 0.25, 0.5, 0.75, 1.0], [0.85, 0.32, 0.18, 0.32, 0.88]),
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
    fusion_info: dict | None = None, regle_3c: dict | None = None,
) -> tuple[float, float, float, float, float, float, str]:
  prix_act = max(float(prix_act), 1e-9)
  vp, frvp, smc, s3b, fus, r3c = vp_veille or {}, frvp_struct or {}, smc_video or {}, setup_3b or {}, fusion_info or {}, regle_3c or {}
  sens_cible = 1 if est_hausse else -1
  valide_video = bool(
      r3c.get("valide_3") or (smc.get("valide") and smc.get("sens") == sens_cible)
      or (s3b.get("valide") and s3b.get("sens") == sens_cible) or (fus.get("valide") and fus.get("sens") == sens_cible)
      or (vp.get("valide") and vp.get("rejet_sens") == sens_cible) or (frvp.get("valide") and frvp.get("rejet_poc"))
  )

  if est_hausse:
    entree_n = float(r3c["entree"]) if (r3c.get("sens") == 1 and _est_nombre_fini(r3c.get("entree"))) else float(entree)
    stop_n = float(r3c["stop"]) if (r3c.get("sens") == 1 and _est_nombre_fini(r3c.get("stop"))) else float(stop)
    if stop_n >= entree_n:
      stop_n = max(1e-9, entree_n - max(abs(float(tp1) - entree_n) * 0.5, prix_act * 0.0025))
    risque = max(entree_n - stop_n, prix_act * 0.0015)
    tp_2r = entree_n + 2.0 * risque
    cibles_haut = [float(v) for v in (tp_2r, r3c.get("tp_min_2r"), vp.get("vah"), vp.get("high_j1"), frvp.get("swing_high"), tp1, tp2, tp3) if _est_nombre_fini(v) and float(v) >= tp_2r]
    tp3_n = max(cibles_haut) if cibles_haut else tp_2r
    return entree_n, stop_n, entree_n + (tp3_n - entree_n) * 0.45, entree_n + (tp3_n - entree_n) * 0.75, tp3_n, tp3_n, ("3 Confirmations R:R>=2 OK" if valide_video else "Moy. séance réf.")

  entree_n = float(r3c["entree"]) if (r3c.get("sens") == -1 and _est_nombre_fini(r3c.get("entree"))) else max(float(entree), prix_act)
  stop_n = float(r3c["stop"]) if (r3c.get("sens") == -1 and _est_nombre_fini(r3c.get("stop"))) else float(stop)
  if stop_n <= entree_n:
    stop_n = entree_n + max(abs(entree_n - float(tp1)) * 0.5, prix_act * 0.0025)
  risque = max(stop_n - entree_n, prix_act * 0.0015)
  tp_2r = max(0.0001, entree_n - 2.0 * risque)
  cibles_bas = [float(v) for v in (tp_2r, r3c.get("tp_min_2r"), vp.get("val"), vp.get("low_j1"), frvp.get("swing_low"), tp1, tp2, tp3) if _est_nombre_fini(v) and 0 < float(v) <= tp_2r]
  tp3_n = min(cibles_bas) if cibles_bas else tp_2r
  return entree_n, stop_n, entree_n - (entree_n - tp3_n) * 0.45, entree_n - (entree_n - tp3_n) * 0.75, tp3_n, tp3_n, ("3 Confirmations R:R>=2 OK" if valide_video else "Moy. séance réf.")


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

  r3c = cible.get("regle_3c", {})
  conf_ok = bool(r3c.get("valide_3"))
  gain_brut = abs(float(cible["tp1"]) - float(cible["entree"]))
  risque_brut = max(abs(float(cible["entree"]) - float(cible["stop"])), 1e-9)
  rr_ok = (abs(float(cible["tp3"]) - float(cible["entree"])) / risque_brut) >= 1.8
  spread_ok = (gain_brut > float(spread_val) * 0.4) if (mode_actif and spread_val > 0) else (gain_brut > float(spread_val) * 1.2 if spread_val > 0 else True)
  aligne_1d = True if mode_actif else (cible.get("alignement_txt") != "CONTRE-SENS (1j)")
  timing_ok = bool(cible.get("timing_info", {}).get("bon_moment") or (mode_actif and cible.get("signal_valide_prix", True)))

  if (conf_ok or (mode_actif and cible.get("signal_confirme"))) and timing_ok and spread_ok and rr_ok and (aligne_1d or cible.get("liq", {}).get("retournement_rapide")):
    return {
        "verdict": sens_txt,
        "short": sens_txt,
        "couleur": "#10b981" if est_hausse else "#ef4444",
        "symbole_pt": "triangle-up" if est_hausse else "triangle-down",
        "raison": "3/3 confirmations (tendance + zone + englobante)" if conf_ok else "Mode actif : setup validé",
    }
  return {
      "verdict": "ATTENDRE",
      "short": "ATTENDRE",
      "couleur": "#f59e0b",
      "symbole_pt": "diamond",
      "raison": f"Pas de trade : {r3c.get('confirmations', 0)}/3 confirmations",
  }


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
    marge_i = atr_i * 0.15
    entree_i = float(closes[i])
    stop_i = max(0.0001, float(lows[i]) - marge_i) if hausse_i else float(highs[i]) + marge_i
    risque_i = max(abs(entree_i - stop_i), atr_i * 0.5)
    tp1_i = entree_i + 2.0 * risque_i if hausse_i else max(0.0001, entree_i - 2.0 * risque_i)
    entree_ok = (closes[i] >= opens[i]) if hausse_i else (closes[i] <= opens[i])
    stop_assez_loin = risque_i >= atr_i * seuil_atr_stop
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
    motif.append("Marge SL élargie (+0.15 ATR)")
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
  atr_s = AverageTrueRange(high=df_graph["High"], low=df_graph["Low"], close=df_graph["Close"], window=min(14, len(df_graph))).average_true_range()
  essais = tp1_ok = stop_ok = 0
  marqueurs = []
  for i in range(max(14, len(df_graph) - 90), len(df_graph) - 6):
    atr_i = float(atr_s.iloc[i]) if pd.notna(atr_s.iloc[i]) and atr_s.iloc[i] > 0 else closes[i] * 0.01
    hausse_i = bool(closes[i] >= opens[i])
    entree_i = float(closes[i])
    stop_i = max(0.0001, float(lows[i]) - atr_i * 0.15) if hausse_i else float(highs[i]) + atr_i * 0.15
    risque_i = max(abs(entree_i - stop_i), atr_i * 0.5)
    tp1_i = entree_i + 2.0 * risque_i if hausse_i else max(0.0001, entree_i - 2.0 * risque_i)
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


def estimer_prochaine_bougie_et_auto_corriger(cible: dict) -> dict:
  df = cible["df"]
  r3c = cible.get("regle_3c", {})
  nouv = cible.get("nouvelles_figures", {})
  fus = cible.get("fusion_info", {})
  smc = cible.get("smc_video", {})
  fig = cible.get("liq", {}).get("figure_match", {})
  audit = cible.get("audit_g1", {})

  prix = float(cible["prix"])
  atr_s = AverageTrueRange(high=df["High"], low=df["Low"], close=df["Close"], window=min(14, len(df))).average_true_range()
  atr = float(atr_s.iloc[-1]) if pd.notna(atr_s.iloc[-1]) and atr_s.iloc[-1] > 0 else prix * 0.004

  score = 0.0
  actifs = []
  if r3c.get("confirmations", 0) > 0:
    s_3c = r3c.get("sens", 0)
    score += (1.8 if r3c.get("valide_3") else 0.8) * s_3c
    actifs.append(f"3C {r3c.get('resume')}")
  if nouv.get("pdl_sweep") != "Neutre":
    score += 1.2
    actifs.append(nouv["pdl_sweep"])
  if nouv.get("wolfe_wave") != "Neutre":
    score += 1.2
    actifs.append(nouv["wolfe_wave"])
  if nouv.get("rejection_block") != "Neutre":
    score += 1.0
    actifs.append(nouv["rejection_block"])
  if fus.get("valide"):
    score += 1.0 * fus["sens"]
    actifs.append(fus["motif"])
  if smc.get("valide"):
    score += 1.0 * smc["sens"]
    actifs.append(smc["structure_evt"])
  if fig.get("sens", 0) != 0 and fig.get("candidat") != "Structure libre":
    score += 1.0 * fig["sens"]
    actifs.append(fig["nom"])

  prob_up = float(np.clip(50.0 + score * 8.0, 15.0, 85.0))
  sens_proj = 1 if prob_up >= 52.0 else (-1 if prob_up <= 48.0 else 0)

  corps_proj = atr * (0.45 + min(0.45, abs(score) * 0.08))
  entree_est = float(cible["entree"])
  stop_est = float(cible["stop"])
  tp1_est = float(cible["tp1"])
  if sens_proj >= 0:
    close_proj = prix + corps_proj
    high_proj = close_proj + atr * 0.35
    low_proj = min(prix - atr * 0.25, stop_est * 0.5 + prix * 0.5)
  else:
    close_proj = prix - corps_proj
    low_proj = close_proj - atr * 0.35
    high_proj = max(prix + atr * 0.25, stop_est * 0.5 + prix * 0.5)

  correspond = None
  diagnostic = "En attente de clôture"
  correction = "Aucune"
  if len(df) >= 2:
    c_prev, c_curr = float(df["Close"].iloc[-2]), float(df["Close"].iloc[-1])
    real_dir = 1 if c_curr >= c_prev else -1
    correspond = (sens_proj == real_dir) if sens_proj != 0 else None
    if correspond is True:
      diagnostic = "OK — Direction validée sur la dernière bougie"
      correction = "Garder les paramètres (mèche + marge & R:R >= 2)"
    elif correspond is False:
      sl_courts = int(audit.get("stop_trop_court", 0))
      entrees_ko = int(audit.get("mauvaise_entree", 0))
      if sl_courts >= entrees_ko:
        diagnostic = "KO — Faux mouvement / mèche trop courte"
        correction = "Élargir la marge du SL ou attendre le retest de zone"
      else:
        diagnostic = "KO — Entrée trop tôt (3 confirmations non validées)"
        correction = "Attendre tendance + zone S/R + englobante clôturée"

  return {
      "prob_up": prob_up,
      "sens_proj": sens_proj,
      "actifs": actifs,
      "entree_est": entree_est,
      "stop_est": stop_est,
      "tp1_est": tp1_est,
      "proj_candle": {"open": prix, "high": high_proj, "low": low_proj, "close": close_proj},
      "correspond": correspond,
      "diagnostic": diagnostic,
      "correction": correction,
  }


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
  r3c = cible.get("regle_3c", {})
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
      chips_extra = (
          '<div class="chips">'
          f'<div class="chip">📅 <b>Séance réf. :</b> {vp["date_veille"]}</div>'
          f'<div class="chip">📊 <b>Sens journée :</b> {sens_j}</div>'
          f'<div class="chip">🎯 <b>POC FRVP :</b> {poc_frvp_txt}</div>'
          f'<div class="chip">⚖️ <b>Moy. réf. :</b> {mid_txt}</div>'
          f'<div class="chip">🧲 <b>POC réf. :</b> {formater_prix(vp["poc"])}</div>'
          f'<div class="chip">📈 <b>VAH réf. :</b> {formater_prix(vp["vah"])}</div>'
          f'<div class="chip">📉 <b>VAL réf. :</b> {formater_prix(vp["val"])}</div>'
          "</div>"
          f'<div style="font-size:0.84rem;color:#93c5fd;margin-top:6px;">💡 <b>Règle vidéo :</b> {r3c.get("resume", "N/A")} • Zone : {r3c.get("zone_type", "N/A")}{" • <b>" + note_plan + "</b>" if note_plan else ""}</div>'
      )
  return (
      '<div class="box-chart-hdr">'
      f'<b>{titre_gauche}</b> • <span style="color:{v_info["couleur"]};font-weight:700;">VERDICT : {v_info["verdict"]}</span>'
      '<div class="chips">'
      f'<div class="chip">🎯 <b>Entrée :</b> {formater_prix(cible["entree"])}</div>'
      f'<div class="chip">🛑 <b>Stop (mèche+marge) :</b> {formater_prix(cible["stop"])}</div>'
      f'<div class="chip">🎯 <b>TP1 :</b> {formater_prix(cible["tp1"])}</div>'
      f'<div class="chip">🔁 <b>TP2 :</b> {formater_prix(cible["tp2"])}</div>'
      f'<div class="chip">⚡ <b>TP3 (>=2R) :</b> {formater_prix(cible["tp3"])}</div>'
      f'<div class="chip">✅ <b>3C :</b> {r3c.get("confirmations", 0)}/3</div>'
      f'</div>{chips_extra}{construire_bande_niveaux(cible)}</div>'
  )


def construire_decision_simple(cible: dict) -> dict:
  r3c = cible.get("regle_3c", {})
  rr_tp3 = abs(float(cible["tp3"]) - float(cible["entree"])) / max(abs(float(cible["entree"]) - float(cible["stop"])), 1e-9)
  verdict_short = cible.get("verdict_info", {}).get("short", "ATTENDRE")
  if verdict_short in ("ACHETER", "VENDRE"):
    verbe = "ACHETER (LONG)" if verdict_short == "ACHETER" else "VENDRE (SHORT)"
    phrase = f"<b>{verbe}</b> autour de <b>{formater_prix(cible['entree'])}</b> • Stop (mèche+marge) : <b>{formater_prix(cible['stop'])}</b> • Objectif (≥2R) : <b>{formater_prix(cible['tp3'])}</b> (TP1 {formater_prix(cible['tp1'])})"
    couleur_box = "#10b981" if verdict_short == "ACHETER" else "#ef4444"
  else:
    phrase = f"<b>PAS DE TRADE (ATTENDRE)</b> — {r3c.get('confirmations', 0)}/3 confirmations (Tendance {'✓' if r3c.get('tendance_ok') else '✗'} • Zone {'✓' if r3c.get('zone_ok') else '✗'} • Englobante {'✓' if r3c.get('bougie_ok') else '✗'})"
    couleur_box = "#f59e0b"
  return {
      "html": (
          f'<div style="background:#0f172a;border:2px solid {couleur_box};border-radius:12px;padding:12px 14px;margin:8px 0 12px 0;">'
          f'<div style="font-size:1rem;line-height:1.45;">🎯 {phrase}</div>'
          f'<div style="font-size:0.84rem;color:#94a3b8;margin-top:6px;">'
          f'Zone : <b>{r3c.get("zone_type", "Aucune")}</b> • Bougie : <b>{r3c.get("bougie_type", "Aucune")}</b> • '
          f'Ratio max : <b>1:{rr_tp3:.2f}</b> • Gain : <b>+{cible["gain_eur"]:.2f} €</b> / Perte max : <b>-{cible["risque_eur"]:.2f} €</b></div></div>'
      ),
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
mode_actif_signaux = st.sidebar.selectbox("Mode signaux", ["Strict (3/3 confirmations vidéo)", "Actif (plus d'entrées)"], 0).startswith("Actif")
horizon_choix = st.sidebar.selectbox("Bougies graphique", ["5m (scalp XTB)", "15m (rapide)", "1h (moyen)", "1d (journalier)"], 0)
cfg = config_horizon[horizon_choix]
chiffres_choix = st.sidebar.selectbox("Bougies chiffres", ["1m (vérifié)", "5m (vérifié)"], 0)
cfg_rapide = config_chiffres_rapides[chiffres_choix]

sync_auto_30m = st.sidebar.checkbox("Cycle auto M30 / VP veille (30 min)", value=True)
afficher_graph_vp = st.sidebar.checkbox("Graphique 2 : VP réf. & Sessions", value=True)
afficher_graph_sneaky = st.sidebar.checkbox("Graphique 3 : Sneaky Pivot M15 (Or & BTC)", value=True)
afficher_graph_4_proj = st.sidebar.checkbox("Graphique 4 : Projection prochaine bougie & audit", value=True)
afficher_courbe_nouvelles_regles = st.sidebar.checkbox("Courbe comparative nouvelles règles", value=True)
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
  regle_3c = analyser_3_confirmations_video(df_g, atr_val=atr_g)

  hausse_b = (regle_3c["sens"] == 1) if regle_3c["sens"] != 0 else bool(liq["sens_brut"])
  frvp_struct = calculer_frvp_structure(df_g, hausse_b)

  biais_j = journee_info["biais_jour"]
  aligne_journee = True if biais_j is None else (bool(biais_j) == bool(hausse_b))
  if mode_journee.startswith("Option A") and biais_j is not None and not aligne_journee and not liq["retournement_rapide"]:
    hausse_b, aligne_journee = bool(biais_j), True

  cle_mem, cle_plan = f"{symbole}|{cfg['intervalle']}", f"{symbole}|{cfg['intervalle']}|yahoo"
  aj = obtenir_ajustement_auto(cle_mem)
  bt_info = executer_essais_historiques(cle_mem, df_g, cfg["mult_stop"])
  audit_g1 = auditer_bougies_graphique(df_g, cfg["mult_stop"], est_hausse_ref=hausse_b)
  audit_g2 = auditer_bougies_graphique(df_30, cfg["mult_stop"], est_hausse_ref=hausse_b)

  if regle_3c["sens"] != 0 and _est_nombre_fini(regle_3c["entree"]) and _est_nombre_fini(regle_3c["stop"]):
    entree_v = float(regle_3c["entree"])
    stop_v = float(regle_3c["stop"])
    risque_r = max(abs(entree_v - stop_v), prix_v * 0.0015)
    tp3_v = entree_v + 2.0 * risque_r if hausse_b else max(0.0001, entree_v - 2.0 * risque_r)
    tp1_v = entree_v + 1.0 * risque_r if hausse_b else max(0.0001, entree_v - 1.0 * risque_r)
    tp2_v = entree_v + 1.5 * risque_r if hausse_b else max(0.0001, entree_v - 1.5 * risque_r)
  else:
    dist_s = max(atr_g * max(0.5, cfg["mult_stop"] + float(aj["mult_stop_bonus"])), prix_v * 0.0025)
    entree_v = prix_v + (spread_val if hausse_b else 0.0)
    stop_v = max(0.0001, entree_v - dist_s) if hausse_b else entree_v + dist_s
    risque_r = max(abs(entree_v - stop_v), prix_v * 0.0015)
    tp3_v = entree_v + 2.0 * risque_r if hausse_b else max(0.0001, entree_v - 2.0 * risque_r)
    tp1_v = entree_v + 1.0 * risque_r if hausse_b else max(0.0001, entree_v - 1.0 * risque_r)
    tp2_v = entree_v + 1.5 * risque_r if hausse_b else max(0.0001, entree_v - 1.5 * risque_r)

  affin = affiner_prochaine_bougie(cle_mem, audit_g1, audit_g2, prix_v, entree_v, hausse_b)
  if auto_affinage_actif and not regle_3c["valide_3"]:
    entree_v = float(affin["entree_affine"])

  entree_v, stop_v, tp1_v, tp2_v, tp3_v, sortie_v, note_plan = normaliser_plan_avec_video_et_veille(
      hausse_b, prix_v, entree_v, stop_v, tp1_v, tp2_v, tp3_v, vp_veille, frvp_struct, smc_video, setup_3b, fusion_info, regle_3c
  )

  signal_valide_prix = (stop_v < prix_v) if hausse_b else (stop_v > prix_v)
  signal_confirme = bool(signal_valide_prix and (regle_3c["valide_3"] or simuler_3_3 or mode_actif_signaux))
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
      "regle_3c": regle_3c, "journee_info": journee_info,
      "alignement_txt": "ALIGNÉ (1j)" if aligne_journee else "CONTRE-SENS (1j)",
      "source_prix": f"Yahoo + offset {offset:+.2f}" if offset != 0.0 else "Yahoo Finance direct",
      "prix": prix_v, "prix_yahoo": prix_yahoo_courant, "entree": entree_v, "sortie": sortie_v,
      "tp1": tp1_v, "tp2": tp2_v, "tp3": tp3_v, "stop": stop_v, "note_plan": note_plan,
      "qte": risque_v / risque_u, "risque_eur": risque_v, "gain_eur": risque_v * (max(0.0, abs(tp3_v - entree_v) - spread_val) / risque_u),
      "est_hausse": hausse_b, "signal_confirme": signal_confirme, "signal_valide_prix": signal_valide_prix,
      "invalidation_touchee": inv_touchee, "tp1_atteint": tp1_atteint, "tp3_franchi": tp3_franchi,
      "liq": liq, "fig_m30": fig_m30, "badge_fig_m30": badge_fig_m30, "smc_video": smc_video,
      "setup_3b": setup_3b, "trendline": tl, "suivi_virtuel": suivi_virtuel, "bt_info": bt_info,
      "audit_g1": audit_g1, "audit_g2": audit_g2, "affinage": affin,
      "timing_info": {"bon_moment": bool(signal_confirme and not inv_touchee and not tp1_atteint), "verdict_timing": "3/3 CONFIRMATIONS OK" if (signal_confirme and not inv_touchee and not tp1_atteint) else "PAS DE TRADE"},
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
    st.warning(f"Flux {actif_cible} temporairement indisponible.")
    return None
  marche = statut_marche_actif(actif_cible, maintenant_paris())
  v_info, liq, sv, bt, vp, frvp, sp_info, fus, r3c = (
      cible["verdict_info"], cible["liq"], cible["suivi_virtuel"], cible["bt_info"],
      cible["vp_veille"], cible["frvp_struct"], cible.get("sneaky_info", {}), cible.get("fusion_info", {}), cible.get("regle_3c", {}),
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
  st.markdown(f'<div class="{"box-timing-go" if cible["timing_info"]["bon_moment"] else "box-timing-wait"}">✅ <b>3 Confirmations :</b> {r3c.get("confirmations", 0)}/3 (Tendance {"✓" if r3c.get("tendance_ok") else "✗"} • Zone {"✓" if r3c.get("zone_ok") else "✗"} • Bougie {"✓" if r3c.get("bougie_ok") else "✗"}) | 🕯️ <b>Fusion :</b> {fus.get("resume", "Neutre")} | 🧲 <b>FRVP :</b> {frvp["resume"]} | 🧪 <b>Essais ({bt["essais"]}) :</b> TP1 {bt["tp1_pct"]}% / Stop {bt["stop_pct"]}%</div>', unsafe_allow_html=True)
  st.markdown(f'<div class="box-dual">🗓️ <b>1j :</b> {cible["journee_info"]["sens_txt"]} | ⏱️ <b>{horizon_choix} :</b> {cible["alignement_txt"]} | 📦 <b>VP réf. :</b> {vp["resume"]} ({vp["niveau_rejet"]}) | 🤖 <b>Bilan :</b> {sv["wins"]}G / {sv["losses"]}P ({sv["statut"]})</div>', unsafe_allow_html=True)
  st.markdown(f'<div class="box-dual">🔎 <b>Audit G1 ({cfg["intervalle"]}) :</b> {a1["taux_reussite"]}% ({a1["gagnes"]}G/{a1["perdus"]}P, SL court {a1["stop_trop_court"]}, entrée KO {a1["mauvaise_entree"]}) | <b>Audit G2 (M30) :</b> {a2["taux_reussite"]}% ({a2["gagnes"]}G/{a2["perdus"]}P) | ⚙️ <b>Affinage :</b> {aff["resume"]}</div>', unsafe_allow_html=True)
  tag = '<span class="tag-up">▲ ACHETER</span>' if v_info["short"] == "ACHETER" else ('<span class="tag-down">▼ VENDRE</span>' if v_info["short"] == "VENDRE" else f'<span class="tag-wait">◆ {v_info["verdict"]}</span>')
  st.markdown(f'<div class="box-signal">{tag} <b>{v_info["raison"]}</b> • <span style="color:#94a3b8;">{liq["structure_txt"]}</span><div class="chips"><div class="chip">⚖️ <b>VWAP :</b> {formater_prix(liq["vwap"])}</div><div class="chip">📊 <b>Structure :</b> {liq["structure_label"]}</div></div></div>', unsafe_allow_html=True)
  bsl_html = " | ".join(formater_statut_bsl(x, prix_act, liq["haut_recent"]) for x in liq["bsl"])
  ssl_html = " | ".join(formater_statut_ssl(x, prix_act, liq["bas_recent"]) for x in liq["ssl"])
  st.markdown(f'<div class="box-liq">🔴 <b>Liquidité haute :</b> {bsl_html} | 🟢 <b>Liquidité basse :</b> {ssl_html}</div>', unsafe_allow_html=True)
  m1, m2, m3, m4 = st.columns(4)
  m1.metric("Prix affiché", formater_prix(prix_act))
  m2.metric("TP3 (≥2R)", formater_prix(cible["tp3"]), f"+{cible['gain_eur']:.2f} €")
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
      " • <b>POC FRVP</b> : plus gros volume • <b>POC / VAH / VAL réf.</b> : séance précédente"
      if avec_vp else " • <b>Zone 3C</b> : ancien support/résistance retesté • <b>SL</b> : mèche + marge • <b>TP3</b> : objectif ≥ 2× risque"
  )
  st.markdown(f'<div class="box-legende-pie"><b>Légende :</b> <b>SL</b> = stop-loss • <b>TP1–TP3</b> = prises de profit • <b>EMA 21</b> • <b>VWAP</b> • <b>RSI</b>{vp_txt}</div>', unsafe_allow_html=True)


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

  liq, smc_vid, frvp, fus, nouv, r3c = cible["liq"], cible["smc_video"], cible.get("frvp_struct", {}), cible.get("fusion_info", {}), cible.get("nouvelles_figures", {}), cible.get("regle_3c", {})
  fig_match = liq["figure_match"]
  st.markdown(construire_carte_niveaux(cible, f'{actif_cible} ({cfg["intervalle"]})', avec_journee=False), unsafe_allow_html=True)
  fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.79, 0.21], subplot_titles=("Prix, Zone 3C, Englobante & Niveaux (R:R >= 2)", "RSI (14)"))
  fig.add_trace(go.Candlestick(x=df_cible.index, open=df_cible["Open"], high=df_cible["High"], low=df_cible["Low"], close=df_cible["Close"], name="Prix", increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"), decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444")), row=1, col=1)
  if afficher_zones_smc:
    if _est_nombre_fini(r3c.get("zone_prix")):
      ajouter_niveau_droit(fig, float(r3c["zone_prix"]), "ZONE 3C", "#f59e0b", row=1, col=1, dash="dash", width=1.6)
    if _est_nombre_fini(frvp.get("poc_structure")):
      ajouter_niveau_droit(fig, float(frvp["poc_structure"]), "POC FRVP", "#facc15", row=1, col=1, dash="dashdot", width=1.4)
    for yv, col, lbl in [(cible["entree"], "#60a5fa", "ENTRÉE"), (cible["stop"], "#f87171", "SL"), (cible["tp1"], "#6ee7b7", "TP1"), (cible["tp2"], "#34d399", "TP2"), (cible["tp3"], "#10b981", "TP3")]:
      ajouter_niveau_droit(fig, yv, lbl, col, row=1, col=1)
  if afficher_courbe_nouvelles_regles and isinstance(nouv.get("courbe_prix"), pd.Series) and not nouv["courbe_prix"].empty:
    c_sub = nouv["courbe_prix"].reindex(df_cible.index).ffill().bfill()
    fig.add_trace(go.Scatter(x=df_cible.index, y=c_sub, name="Courbe nouvelles règles", line=dict(width=2.0, color="#f59e0b", dash="dashdot")), row=1, col=1)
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
  fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#111827", autosize=True, height=780, dragmode="pan", xaxis_rangeslider_visible=False, hovermode="x unified", legend=dict(orientation="h", yanchor="top", y=-0.11, xanchor="left", x=0.0, font=dict(size=8.5)), margin=dict(l=2, r=82, t=36, b=88), uirevision=f"{actif_cible}_{horizon_choix}_{st.session_state.zoom_reset_seq}")
  afficher_plotly_plein_ecran(fig, key=f"chart_{actif_cible}_{horizon_choix}")
  afficher_legende_pie(avec_vp=False)


def afficher_graphique_vp_supplementaire(cible: dict) -> None:
  if not afficher_graph_vp:
    return
  df_30, vp, frvp = cible.get("df_m30"), cible.get("vp_veille", {}), cible.get("frvp_struct", {})
  if df_30 is None or df_30.empty or not vp.get("valide"):
    return
  st.markdown(f"### 📦 Graphique 2 — M30 Sessions & Volume Profile réf. ({vp['date_veille']})")
  st.markdown(construire_carte_niveaux(cible, f'{actif_cible} (M30 • réf. {vp["date_veille"]})', avec_journee=True), unsafe_allow_html=True)
  df_v = df_30.tail(min(len(df_30), 160))
  fig_vp = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.84, 0.16], horizontal_spacing=0.012)
  fig_vp.add_trace(go.Candlestick(x=df_v.index, open=df_v["Open"], high=df_v["High"], low=df_v["Low"], close=df_v["Close"], name="M30", increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"), decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444")), row=1, col=1)
  for yv, col, lbl in [(vp["vah"], "#38bdf8", "VAH réf."), (vp["poc"], "#facc15", "POC réf."), (vp["val"], "#a78bfa", "VAL réf.")]:
    ajouter_niveau_droit(fig_vp, yv, lbl, col, row=1, col=1, x_paper=1.004, width=1.6)
  fig_vp.add_trace(go.Bar(x=vp["bins_vol"], y=vp["bins_prix"], orientation="h", name="Profil réf.", marker=dict(color="rgba(56, 189, 248, 0.45)")), row=1, col=2)
  fig_vp.update_layout(template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#111827", autosize=True, height=640, xaxis_rangeslider_visible=False, margin=dict(l=2, r=86, t=34, b=76))
  afficher_plotly_plein_ecran(fig_vp, key=f"chart_vp_{actif_cible}")
  afficher_legende_pie(avec_vp=True)


def afficher_graphique_sneaky_pivot(cible: dict) -> None:
  if not afficher_graph_sneaky or categorie_actif(actif_cible) not in ("or", "crypto"):
    return
  df_15, sp = cible.get("df_m15"), cible.get("sneaky_info", {})
  if df_15 is None or df_15.empty or not sp.get("valide"):
    return
  df_s = df_15.tail(min(len(df_15), 140))
  kal_h, kal_l = float(sp["kal_high"]), float(sp["kal_low"])
  next_h, next_l = float(sp["next_high"]), float(sp["next_low"])
  st.markdown(f"### 🎯 Graphique 3 — Sneaky Pivot M15 ({profil_actif(actif_cible)['nom']}) • **{sp['action']}**")
  fig_sp = go.Figure()
  fig_sp.add_trace(go.Candlestick(x=df_s.index, open=df_s["Open"], high=df_s["High"], low=df_s["Low"], close=df_s["Close"], name="M15", increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"), decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444")))
  ajouter_niveau_droit(fig_sp, next_h, "NEXT HIGH", "#a855f7", width=1.8)
  ajouter_niveau_droit(fig_sp, kal_h, "HAUT RÉF.", "#f8fafc", width=1.8)
  ajouter_niveau_droit(fig_sp, kal_l, "BAS RÉF.", "#f8fafc", width=1.8)
  ajouter_niveau_droit(fig_sp, next_l, "NEXT LOW", "#a855f7", width=1.8)
  fig_sp.update_layout(template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#111827", autosize=True, height=580, xaxis_rangeslider_visible=False, margin=dict(l=2, r=92, t=28, b=68))
  afficher_plotly_plein_ecran(fig_sp, key=f"chart_sneaky_{actif_cible}")


def afficher_graphique_4_projection_et_audit(cible: dict) -> None:
  if not afficher_graph_4_proj:
    return
  df = cible["df"].tail(80).copy()
  if df.empty:
    return
  est = estimer_prochaine_bougie_et_auto_corriger(cible)
  pc = est["proj_candle"]
  pas_temps = df.index[-1] - df.index[-2] if len(df) >= 2 else pd.Timedelta(minutes=5)
  next_x = df.index[-1] + pas_temps
  figurer_txt = ", ".join(est["actifs"]) if est["actifs"] else "Aucune figure active"

  st.markdown("### 🔮 Graphique 4 — Vraies bougies + Prochaine bougie estimée + Auto-correction")
  st.markdown(
      f'<div class="box-dual">'
      f'<b>Prob. hausse estimée :</b> {est["prob_up"]:.1f}% | '
      f'<b>Entrée :</b> {formater_prix(est["entree_est"])} | '
      f'<b>SL :</b> {formater_prix(est["stop_est"])} | '
      f'<b>TP1 :</b> {formater_prix(est["tp1_est"])}<br>'
      f'<b>Vérif. :</b> {est["diagnostic"]} | <b>Correction :</b> {est["correction"]}<br>'
      f'<span style="color:#94a3b8;font-size:0.84rem;">Figures actives : {figurer_txt}</span>'
      f'</div>',
      unsafe_allow_html=True,
  )

  fig4 = go.Figure()
  fig4.add_trace(go.Candlestick(
      x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
      name="Vraies bougies",
      increasing=dict(line=dict(color="#10b981"), fillcolor="#10b981"),
      decreasing=dict(line=dict(color="#ef4444"), fillcolor="#ef4444"),
  ))
  col_proj = "#38bdf8" if float(pc["close"]) >= float(pc["open"]) else "#fb923c"
  fig4.add_trace(go.Candlestick(
      x=[next_x],
      open=[float(pc["open"])],
      high=[float(pc["high"])],
      low=[float(pc["low"])],
      close=[float(pc["close"])],
      name="Prochaine bougie (estimée)",
      increasing=dict(line=dict(color=col_proj), fillcolor="rgba(56,189,248,0.28)"),
      decreasing=dict(line=dict(color=col_proj), fillcolor="rgba(251,146,60,0.28)"),
  ))

  ok_pts = [m for m in cible.get("audit_g1", {}).get("marqueurs", []) if m["x"] >= df.index[0] and m["issue"] == "GAGNÉ"]
  ko_pts = [m for m in cible.get("audit_g1", {}).get("marqueurs", []) if m["x"] >= df.index[0] and m["issue"] != "GAGNÉ"]
  if ok_pts:
    fig4.add_trace(go.Scatter(x=[m["x"] for m in ok_pts], y=[m["y"] for m in ok_pts], mode="markers+text", text=["OK"] * len(ok_pts), textposition="top center", marker=dict(size=9, color="#10b981", symbol="circle"), name="Audit OK"))
  if ko_pts:
    fig4.add_trace(go.Scatter(x=[m["x"] for m in ko_pts], y=[m["y"] for m in ko_pts], mode="markers+text", text=["KO"] * len(ko_pts), textposition="bottom center", marker=dict(size=9, color="#ef4444", symbol="x"), name="Audit KO"))

  ajouter_niveau_droit(fig4, est["entree_est"], "ENT EST", "#60a5fa", dash="dot")
  ajouter_niveau_droit(fig4, est["stop_est"], "SL EST", "#f87171", dash="dash")
  ajouter_niveau_droit(fig4, est["tp1_est"], "TP1 EST", "#34d399", dash="dash")

  fig4.update_layout(template="plotly_dark", paper_bgcolor="#0b0f17", plot_bgcolor="#111827", autosize=True, height=560, xaxis_rangeslider_visible=False, hovermode="x unified", margin=dict(l=2, r=92, t=28, b=76))
  afficher_plotly_plein_ecran(fig4, key=f"chart_4_proj_{actif_cible}_{horizon_choix}")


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
  afficher_graphique_4_projection_et_audit(donnees_graph)

with st.expander("📐 Figures enregistrées (catalogue dédupliqué)", expanded=False):
  st.dataframe(pd.DataFrame(CATALOGUE_FIGURES), use_container_width=True, hide_index=True)

with st.expander("🤖 Journal virtuel & mémoire disque", expanded=False):
  if st.session_state.journal_virtuel:
    st.dataframe(pd.DataFrame(st.session_state.journal_virtuel), use_container_width=True, hide_index=True)
  else:
    st.caption(f"Mémoire locale : {FICHIER_MEMOIRE.name}")