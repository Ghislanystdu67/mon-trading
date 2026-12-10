from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator
from ta.volatility import AverageTrueRange
import yfinance as yf

PARIS_TZ = ZoneInfo("Europe/Paris")

st.set_page_config(
    page_title="Trading Live — Bougies & Retournements",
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
    </style>
    """,
    unsafe_allow_html=True,
)


def heure_paris_maintenant() -> str:
  return datetime.now(PARIS_TZ).strftime("%H:%M:%S")


def rafraichissement_continu_js(secondes: int) -> None:
  """Actualise la page côté navigateur sans bloquer Streamlit."""
  if secondes <= 0:
    return
  ms = secondes * 1000
  components.html(
      f"""
      <script>
        setTimeout(function() {{
          const parentDoc = window.parent.document;
          const buttons = Array.from(parentDoc.querySelectorAll('button'));
          const refreshBtn = buttons.find(b => b.innerText && b.innerText.includes('Actualiser'));
          if (refreshBtn) {{
            refreshBtn.click();
          }} else {{
            window.parent.location.reload();
          }}
        }}, {ms});
      </script>
      """,
      height=0,
      width=0,
  )


def formater_prix(val: float) -> str:
  if abs(val) >= 100:
    return f"{val:,.2f}"
  if abs(val) >= 1:
    return f"{val:,.4f}"
  return f"{val:.6f}"


@st.cache_data(ttl=1)
def charger_donnees(symbole: str, periode: str, intervalle: str) -> pd.DataFrame:
  df_tmp = yf.download(
      symbole, period=periode, interval=intervalle, progress=False, threads=False
  )
  if df_tmp is None or df_tmp.empty:
    return pd.DataFrame()
  if isinstance(df_tmp.columns, pd.MultiIndex):
    df_tmp.columns = df_tmp.columns.get_level_values(0)
  df_tmp = df_tmp.dropna().copy()
  idx = pd.to_datetime(df_tmp.index)
  if idx.tz is None:
    idx = idx.tz_localize("UTC").tz_convert("Europe/Paris")
  else:
    idx = idx.tz_convert("Europe/Paris")
  df_tmp.index = idx.tz_localize(None)
  return df_tmp


def detecter_patterns_retournement(
    df: pd.DataFrame, atr_v: float, prix_act: float
) -> dict:
  highs = df["High"].to_numpy(dtype=float)
  lows = df["Low"].to_numpy(dtype=float)
  closes = df["Close"].to_numpy(dtype=float)
  n = len(df)
  projection_y = max(atr_v * 1.6, prix_act * 0.008)

  fenetre = min(n, 65)
  start_i = n - fenetre
  pics_idx = []
  creux_idx = []
  for i in range(max(start_i + 1, 2), n - 1):
    if highs[i] >= highs[i - 1] and highs[i] >= highs[i + 1]:
      pics_idx.append(i)
    if lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]:
      creux_idx.append(i)

  patterns_trouves = []

  def tol(a: float, b: float, pct: float = 0.012) -> bool:
    denom = max(abs(a), abs(b), 1e-9)
    return abs(a - b) / denom <= pct

  if len(pics_idx) >= 2:
    i1, i2 = pics_idx[-2], pics_idx[-1]
    if tol(highs[i1], highs[i2], 0.012) and i2 - i1 >= 4:
      patterns_trouves.append({
          "nom": "Double Top",
          "direction": "DESCEND (BAISSE) → VENDRE",
          "est_hausse": False,
          "points_idx": [i1, i2],
          "points_y": [float(highs[i1]), float(highs[i2])],
          "cible_y": prix_act - projection_y,
          "explication": "Deux sommets proches : le prix risque de descendre.",
      })

  if len(creux_idx) >= 2:
    c1, c2 = creux_idx[-2], creux_idx[-1]
    if tol(lows[c1], lows[c2], 0.012) and c2 - c1 >= 4:
      patterns_trouves.append({
          "nom": "Double Bottom",
          "direction": "MONTE (HAUSSE) → ACHETER",
          "est_hausse": True,
          "points_idx": [c1, c2],
          "points_y": [float(lows[c1]), float(lows[c2])],
          "cible_y": prix_act + projection_y,
          "explication": "Deux creux proches : le prix risque de monter.",
      })

  if len(pics_idx) >= 3:
    i1, i2, i3 = pics_idx[-3], pics_idx[-2], pics_idx[-1]
    if tol(highs[i1], highs[i2], 0.015) and tol(highs[i2], highs[i3], 0.015):
      patterns_trouves.append({
          "nom": "Triple Top",
          "direction": "DESCEND (BAISSE) → VENDRE",
          "est_hausse": False,
          "points_idx": [i1, i2, i3],
          "points_y": [float(highs[i1]), float(highs[i2]), float(highs[i3])],
          "cible_y": prix_act - projection_y,
          "explication": (
              "Trois sommets alignés : résistance haute, descente probable."
          ),
      })

  if len(creux_idx) >= 3:
    c1, c2, c3 = creux_idx[-3], creux_idx[-2], creux_idx[-1]
    if tol(lows[c1], lows[c2], 0.015) and tol(lows[c2], lows[c3], 0.015):
      patterns_trouves.append({
          "nom": "Triple Bottom",
          "direction": "MONTE (HAUSSE) → ACHETER",
          "est_hausse": True,
          "points_idx": [c1, c2, c3],
          "points_y": [float(lows[c1]), float(lows[c2]), float(lows[c3])],
          "cible_y": prix_act + projection_y,
          "explication": "Trois creux alignés : support bas, montée probable.",
      })

  if len(pics_idx) >= 3:
    g, t, d = pics_idx[-3], pics_idx[-2], pics_idx[-1]
    if (
        highs[t] > highs[g] * 1.005
        and highs[t] > highs[d] * 1.005
        and tol(highs[g], highs[d], 0.02)
    ):
      patterns_trouves.append({
          "nom": "Head & Shoulders",
          "direction": "DESCEND (BAISSE) → VENDRE",
          "est_hausse": False,
          "points_idx": [g, t, d],
          "points_y": [float(highs[g]), float(highs[t]), float(highs[d])],
          "cible_y": prix_act - projection_y,
          "explication": "Épaule-Tête-Épaule : retournement vers le bas.",
      })

  if len(creux_idx) >= 3:
    g, t, d = creux_idx[-3], creux_idx[-2], creux_idx[-1]
    if (
        lows[t] < lows[g] * 0.995
        and lows[t] < lows[d] * 0.995
        and tol(lows[g], lows[d], 0.02)
    ):
      patterns_trouves.append({
          "nom": "Inverse Head & Shoulders",
          "direction": "MONTE (HAUSSE) → ACHETER",
          "est_hausse": True,
          "points_idx": [g, t, d],
          "points_y": [float(lows[g]), float(lows[t]), float(lows[d])],
          "cible_y": prix_act + projection_y,
          "explication": "Épaule-Tête-Épaule inversée : retournement vers le haut.",
      })

  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    p1, p2 = pics_idx[-2], pics_idx[-1]
    c1, c2 = creux_idx[-2], creux_idx[-1]
    pente_haut = (highs[p2] - highs[p1]) / max(p2 - p1, 1)
    pente_bas = (lows[c2] - lows[c1]) / max(c2 - c1, 1)
    if pente_haut > 0 and pente_bas > 0 and pente_bas > pente_haut:
      patterns_trouves.append({
          "nom": "Rising Wedge",
          "direction": "DESCEND (BAISSE) → VENDRE",
          "est_hausse": False,
          "points_idx": [p1, p2],
          "points_y": [float(highs[p1]), float(highs[p2])],
          "cible_y": prix_act - projection_y,
          "explication": (
              "Biseau ascendant : essoufflement de la hausse, descente probable."
          ),
      })
    elif pente_haut < 0 and pente_bas < 0 and abs(pente_bas) < abs(pente_haut):
      patterns_trouves.append({
          "nom": "Falling Wedge",
          "direction": "MONTE (HAUSSE) → ACHETER",
          "est_hausse": True,
          "points_idx": [c1, c2],
          "points_y": [float(lows[c1]), float(lows[c2])],
          "cible_y": prix_act + projection_y,
          "explication": "Biseau descendant : fin de la baisse, montée probable.",
      })

  if n >= 20:
    zone_20 = lows[-20:]
    tiers = len(zone_20) // 3
    m_gauche = float(np.mean(zone_20[:tiers]))
    m_milieu = float(np.mean(zone_20[tiers : 2 * tiers]))
    m_droite = float(np.mean(zone_20[2 * tiers :]))
    if (
        m_milieu < m_gauche * 0.992
        and m_milieu < m_droite * 0.992
        and m_droite > m_milieu * 1.005
    ):
      idx_min_20 = int(n - 20 + np.argmin(zone_20))
      patterns_trouves.append({
          "nom": "Rounding Bottom",
          "direction": "MONTE (HAUSSE) → ACHETER",
          "est_hausse": True,
          "points_idx": [n - 20, idx_min_20, n - 1],
          "points_y": [float(lows[n - 20]), float(np.min(zone_20)), prix_act],
          "cible_y": prix_act + projection_y,
          "explication": "Creux arrondi : reprise haussière.",
      })

  if len(pics_idx) >= 2 and len(creux_idx) >= 2:
    p1, p2 = pics_idx[-2], pics_idx[-1]
    c1, c2 = creux_idx[-2], creux_idx[-1]
    if highs[p2] > highs[p1] * 1.005 and lows[c2] < lows[c1] * 0.995:
      patterns_trouves.append({
          "nom": "Broadening Top",
          "direction": "DESCEND (BAISSE) → VENDRE",
          "est_hausse": False,
          "points_idx": [p1, p2],
          "points_y": [float(highs[p1]), float(highs[p2])],
          "cible_y": prix_act - projection_y,
          "explication": (
              "Sommet élargi : forte volatilité en haut, descente probable."
          ),
      })

  ema_court = float(
      EMAIndicator(close=df["Close"], window=9).ema_indicator().iloc[-1]
  )
  ema_long = float(
      EMAIndicator(close=df["Close"], window=21).ema_indicator().iloc[-1]
  )
  rsi_act = float(RSIIndicator(close=df["Close"], window=14).rsi().iloc[-1])

  if patterns_trouves:
    principal = patterns_trouves[-1]
  elif ema_court >= ema_long:
    principal = {
        "nom": "Tendance haussière (EMA 9 > EMA 21)",
        "direction": "MONTE (HAUSSE) → ACHETER",
        "est_hausse": True,
        "points_idx": [max(0, n - 8), n - 1],
        "points_y": [float(closes[max(0, n - 8)]), prix_act],
        "cible_y": prix_act + projection_y,
        "explication": f"Le prix monte (RSI : {rsi_act:.1f}).",
    }
  else:
    principal = {
        "nom": "Tendance baissière (EMA 9 < EMA 21)",
        "direction": "DESCEND (BAISSE) → VENDRE",
        "est_hausse": False,
        "points_idx": [max(0, n - 8), n - 1],
        "points_y": [float(closes[max(0, n - 8)]), prix_act],
        "cible_y": prix_act - projection_y,
        "explication": f"Le prix descend (RSI : {rsi_act:.1f}).",
    }

  return {"principal": principal, "tous": patterns_trouves}


st.sidebar.header("1. Actifs (Or, Cryptos, ETF)")
liste_brute = st.sidebar.text_area(
    "Liste (séparés par virgule)",
    value="GC=F, BTC-USD, SOL-USD, SPY, QQQ, GLD",
    height=72,
)
tickers = [t.strip().upper() for t in liste_brute.split(",") if t.strip()]
if not tickers:
  tickers = ["GC=F", "BTC-USD", "SPY"]

actif_cible = st.sidebar.selectbox("Actif affiché", options=tickers, index=0)
decalage_prix = st.sidebar.number_input(
    "Ajustement prix courtier (+/-)",
    value=-22.49,
    step=0.01,
    format="%.2f",
)

horizon_choix = st.sidebar.selectbox(
    "Bougies",
    options=["15m (rapide)", "1h (moyen)", "1d (swing)"],
    index=1,
)
config_horizon = {
    "15m (rapide)": {
        "periode": "5d",
        "intervalle": "15m",
        "mult_stop": 1.2,
        "rr": 2.0,
    },
    "1h (moyen)": {
        "periode": "1mo",
        "intervalle": "1h",
        "mult_stop": 1.5,
        "rr": 2.0,
    },
    "1d (swing)": {
        "periode": "6mo",
        "intervalle": "1d",
        "mult_stop": 2.0,
        "rr": 2.5,
    },
}
cfg = config_horizon[horizon_choix]

st.sidebar.header("2. Capital & Risque")
reservoir = st.sidebar.number_input(
    "Fonds disponibles (€)", min_value=1.0, value=48.36, step=1.0
)
risque_pct = st.sidebar.slider(
    "Risque / trade (%)", min_value=0.5, max_value=10.0, value=2.0, step=0.5
)

st.sidebar.header("3. Direct non-stop")
vitesse_sec = st.sidebar.selectbox(
    "Rythme d'actualisation",
    options=[1, 2, 5, 0],
    format_func=lambda x: "Pause" if x == 0 else f"Toutes les {x} sec (non-stop)",
    index=0,
)
if st.sidebar.button("Actualiser"):
  st.cache_data.clear()
  st.rerun()


def calculer_actif_auto(symbole: str, offset: float = 0.0) -> dict | None:
  df_tmp = charger_donnees(symbole, cfg["periode"], cfg["intervalle"])
  if df_tmp.empty or len(df_tmp) < 25:
    return None

  df_out = df_tmp.copy()
  if offset != 0.0:
    for col in ["Open", "High", "Low", "Close"]:
      if col in df_out.columns:
        df_out[col] = df_out[col] + offset

  close_s = df_out["Close"]
  high_s = df_out["High"]
  low_s = df_out["Low"]

  df_out["EMA_12"] = EMAIndicator(close=close_s, window=12).ema_indicator()
  df_out["EMA_26"] = EMAIndicator(close=close_s, window=26).ema_indicator()
  df_out["RSI_14"] = RSIIndicator(close=close_s, window=14).rsi()
  atr_s = AverageTrueRange(
      high=high_s, low=low_s, close=close_s, window=14
  ).average_true_range()

  prix_v = float(close_s.iloc[-1])
  atr_v = (
      float(atr_s.iloc[-1])
      if pd.notna(atr_s.iloc[-1]) and atr_s.iloc[-1] > 0
      else prix_v * 0.01
  )

  pat_res = detecter_patterns_retournement(df_out, atr_v, prix_v)
  pat_p = pat_res["principal"]
  hausse_b = bool(pat_p["est_hausse"])

  # Zones de blocage probables : TP1 (prudent), TP2 (intermédiaire), TP3 (extension incertaine)
  pas_tp = max(atr_v * 0.85, prix_v * 0.0025)
  dist_s = max(atr_v * cfg["mult_stop"], prix_v * 0.003)
  dist_l = max(dist_s * cfg["rr"], pas_tp * 2.0)

  entree_v = prix_v
  if hausse_b:
    tp1_v = entree_v + pas_tp
    tp2_v = entree_v + pas_tp * 1.8
    tp3_v = entree_v + pas_tp * 2.7
    lim_v = entree_v + dist_l
    stop_v = max(0.0001, entree_v - dist_s)
  else:
    tp1_v = max(0.0001, entree_v - pas_tp)
    tp2_v = max(0.0001, entree_v - pas_tp * 1.8)
    tp3_v = max(0.0001, entree_v - pas_tp * 2.7)
    lim_v = max(0.0001, entree_v - dist_l)
    stop_v = entree_v + dist_s

  risque_v = reservoir * (risque_pct / 100.0)
  risque_u = abs(entree_v - stop_v)
  qte_v = risque_v / risque_u if risque_u > 0 else 0.0
  gain_v = risque_v * cfg["rr"]

  return {
      "df": df_out,
      "prix": prix_v,
      "entree": entree_v,
      "tp1": tp1_v,
      "tp2": tp2_v,
      "tp3": tp3_v,
      "limite": lim_v,
      "stop": stop_v,
      "qte": qte_v,
      "risque_eur": risque_v,
      "gain_eur": gain_v,
      "pat_info": pat_res,
  }


cible_courante = calculer_actif_auto(actif_cible, decalage_prix)
if cible_courante is None:
  st.error(f"Impossible de charger les bougies pour {actif_cible}.")
  st.stop()

df_cible = cible_courante["df"]
pat_princ = cible_courante["pat_info"]["principal"]
est_hausse = bool(pat_princ["est_hausse"])
prix_act = cible_courante["prix"]
entree_auto = cible_courante["entree"]
tp1_auto = cible_courante["tp1"]
tp2_auto = cible_courante["tp2"]
tp3_auto = cible_courante["tp3"]
lim_auto = cible_courante["limite"]
stop_auto = cible_courante["stop"]
rsi_valeur = (
    float(df_cible["RSI_14"].iloc[-1])
    if pd.notna(df_cible["RSI_14"].iloc[-1])
    else 50.0
)
heure_exacte = heure_paris_maintenant()

if rsi_valeur >= 70:
  zone_rsi_texte = f"Surachat ({rsi_valeur:.1f})"
elif rsi_valeur <= 30:
  zone_rsi_texte = f"Survente ({rsi_valeur:.1f})"
else:
  zone_rsi_texte = f"Neutre ({rsi_valeur:.1f})"

st.markdown(f"### 📊 {actif_cible} — {formater_prix(prix_act)} | 🕒 {heure_exacte}")

tag_html = (
    f'<span class="tag-up">▲ {pat_princ["direction"]}</span>'
    if est_hausse
    else f'<span class="tag-down">▼ {pat_princ["direction"]}</span>'
)

st.markdown(
    f"""
    <div class="box-signal">
      {tag_html}
      <b>{pat_princ['nom']}</b> — <span style="color:#cbd5e1;">{pat_princ['explication']}</span>
      <div class="chips">
        <div class="chip">🎯 <b>Entrée auto :</b> {formater_prix(entree_auto)}</div>
        <div class="chip">✅ <b>Limite auto :</b> {formater_prix(lim_auto)}</div>
        <div class="chip">🛑 <b>Stop auto :</b> {formater_prix(stop_auto)}</div>
        <div class="chip">🎯 <b>TP1 (blocage probable) :</b> {formater_prix(tp1_auto)}</div>
        <div class="chip">🎯 <b>TP2 (zone suivante) :</b> {formater_prix(tp2_auto)}</div>
        <div class="chip">⚡ <b>TP3 (incertain) :</b> {formater_prix(tp3_auto)}</div>
        <div class="chip">📈 <b>RSI (14) :</b> {zone_rsi_texte}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Ordre demandé : Limite avant Stop
m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Prix direct",
    formater_prix(prix_act),
    delta=f"Entrée : {formater_prix(entree_auto)}",
    delta_color="off",
)
m2.metric(
    "Limite auto",
    formater_prix(lim_auto),
    delta=f"+{cible_courante['gain_eur']:.2f} € visés",
)
m3.metric(
    "Stop auto",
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
        f"Bougies {actif_cible} ({cfg['intervalle']}) | Prix : {formater_prix(prix_act)}",
        f"RSI (14) — {zone_rsi_texte}",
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
        y=df_cible["EMA_12"],
        name="EMA 12",
        line=dict(width=1.5, color="#38bdf8"),
    ),
    row=1,
    col=1,
)
fig.add_trace(
    go.Scatter(
        x=df_cible.index,
        y=df_cible["EMA_26"],
        name="EMA 26",
        line=dict(width=1.5, color="#f59e0b"),
    ),
    row=1,
    col=1,
)

pts_x = [
    df_cible.index[min(max(int(i), 0), len(df_cible) - 1)]
    for i in pat_princ["points_idx"]
]
pts_y = [float(y) for y in pat_princ["points_y"]]
couleur_sens = "#34d399" if est_hausse else "#f87171"

fig.add_trace(
    go.Scatter(
        x=pts_x,
        y=pts_y,
        mode="lines+markers",
        name=pat_princ["nom"],
        line=dict(color=couleur_sens, width=2.4, dash="dot"),
        marker=dict(
            size=8, color=couleur_sens, line=dict(color="#ffffff", width=1)
        ),
    ),
    row=1,
    col=1,
)

fig.add_annotation(
    x=df_cible.index[-1],
    y=float(pat_princ["cible_y"]),
    ax=df_cible.index[-1],
    ay=prix_act,
    xref="x",
    yref="y",
    axref="x",
    ayref="y",
    showarrow=True,
    arrowhead=3,
    arrowsize=1.5,
    arrowwidth=2.6,
    arrowcolor=couleur_sens,
    text="MONTE ▲" if est_hausse else "DESCEND ▼",
    font=dict(color=couleur_sens, size=12),
    yshift=14 if est_hausse else -16,
    row=1,
    col=1,
)

# Ordre demandé : Entrée -> Limite -> Stop, puis TP1 / TP2 / TP3
fig.add_hline(
    y=entree_auto,
    line_dash="solid",
    line_color="#60a5fa",
    annotation_text=f"Entrée {formater_prix(entree_auto)}",
    annotation_position="top left",
    row=1,
    col=1,
)
fig.add_hline(
    y=lim_auto,
    line_dash="dash",
    line_color="#34d399",
    annotation_text=f"Limite {formater_prix(lim_auto)}",
    annotation_position="top left",
    row=1,
    col=1,
)
fig.add_hline(
    y=stop_auto,
    line_dash="dash",
    line_color="#f87171",
    annotation_text=f"Stop {formater_prix(stop_auto)}",
    annotation_position="bottom left",
    row=1,
    col=1,
)
fig.add_hline(
    y=tp1_auto,
    line_dash="dot",
    line_color="#a3e635",
    annotation_text=f"TP1 {formater_prix(tp1_auto)}",
    annotation_position="bottom right",
    row=1,
    col=1,
)
fig.add_hline(
    y=tp2_auto,
    line_dash="dot",
    line_color="#facc15",
    annotation_text=f"TP2 {formater_prix(tp2_auto)}",
    annotation_position="bottom right",
    row=1,
    col=1,
)
fig.add_hline(
    y=tp3_auto,
    line_dash="dot",
    line_color="#fb923c",
    annotation_text=f"TP3 (incertain) {formater_prix(tp3_auto)}",
    annotation_position="bottom right",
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
    annotation_text="Surachat (70)",
    annotation_position="top left",
    row=2,
    col=1,
)
fig.add_hline(
    y=50,
    line_dash="dash",
    line_color="#94a3b8",
    annotation_text="Neutre (50)",
    annotation_position="top left",
    row=2,
    col=1,
)
fig.add_hline(
    y=30,
    line_dash="dot",
    line_color="#34d399",
    annotation_text="Survente (30)",
    annotation_position="bottom left",
    row=2,
    col=1,
)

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
    legend=dict(
        orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0
    ),
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Autres actifs (Or, Cryptos, ETF)", expanded=False):
  lignes_autres = []
  for sym in tickers:
    d = (
        cible_courante
        if sym == actif_cible
        else calculer_actif_auto(sym, decalage_prix)
    )
    if d is not None:
      p = d["pat_info"]["principal"]
      lignes_autres.append({
          "Actif": sym,
          "Prix": formater_prix(d["prix"]),
          "Sens": p["direction"],
          "Figure": p["nom"],
          "Entrée": formater_prix(d["entree"]),
          "Limite": formater_prix(d["limite"]),
          "Stop": formater_prix(d["stop"]),
          "TP1": formater_prix(d["tp1"]),
          "TP2": formater_prix(d["tp2"]),
          "TP3": formater_prix(d["tp3"]),
      })
  if lignes_autres:
    st.dataframe(
        pd.DataFrame(lignes_autres), use_container_width=True, hide_index=True
    )

rafraichissement_continu_js(vitesse_sec)
