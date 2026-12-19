Python

from __future__ import annotations

import json
import logging
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None

try:
    from PIL import Image
except ImportError:
    Image = None


# =============================================================================
# CONFIGURATION
# =============================================================================

APP_DIR = Path(__file__).resolve().parent
MEMORY_FILE = APP_DIR / "memoire_trading_auto.json"
PARIS_TZ = ZoneInfo("Europe/Paris")
LOGGER = logging.getLogger("trading_live")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ASSETS = {
    "Or (Gold)": "GC=F",
    "Bitcoin": "BTC-USD",
    "Pétrole Brent": "BZ=F",
}

HORIZONS = {
    "Scalp 5 minutes": {"period": "5d", "interval": "5m", "bars": 180},
    "Intraday 1 heure": {"period": "60d", "interval": "1h", "bars": 240},
}

DEFAULTS = {
    "risk_pct": 1.0,
    "atr_stop": 1.5,
    "rr_tp1": 1.0,
    "rr_tp2": 2.0,
    "min_score": 4,
    "refresh_seconds": 15,
    "capital": 1000.0,
}

st.set_page_config(
    page_title="Trading Live Pro H24",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {background:#0b1020;color:#e5e7eb}
    section[data-testid="stSidebar"] {background:#111827}
    .block-container {padding-top:1rem;padding-bottom:2rem}
    div[data-testid="stMetric"] {background:#111a2e;border:1px solid #263653;padding:12px;border-radius:12px}
    .signal-card {padding:14px;border-radius:12px;background:#111a2e;border:1px solid #263653}
    .muted {color:#94a3b8;font-size:.88rem}
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# PERSISTENCE
# =============================================================================

def load_memory() -> dict:
    default = {"journal": [], "settings": {}}
    try:
        if MEMORY_FILE.exists():
            data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                default["journal"] = data.get("journal", [])[-100:]
                default["settings"] = data.get("settings", {})
    except (OSError, json.JSONDecodeError, TypeError) as exc:
        LOGGER.warning("Impossible de lire la mémoire: %s", exc)
    return default


def save_memory() -> None:
    payload = {
        "journal": st.session_state.get("journal", [])[-100:],
        "settings": st.session_state.get("settings", {}),
    }
    try:
        temp = MEMORY_FILE.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(MEMORY_FILE)
    except OSError as exc:
        LOGGER.warning("Impossible de sauvegarder la mémoire: %s", exc)


def init_state() -> None:
    if "journal" not in st.session_state:
        mem = load_memory()
        st.session_state.journal = mem["journal"]
        st.session_state.settings = mem["settings"]
    if "last_analysis" not in st.session_state:
        st.session_state.last_analysis = None


def add_journal_entry(entry: dict) -> None:
    st.session_state.journal.insert(0, entry)
    st.session_state.journal = st.session_state.journal[:100]
    save_memory()


# =============================================================================
# DATA
# =============================================================================

def market_status(symbol: str, now: datetime | None = None) -> tuple[str, str]:
    now = now or datetime.now(PARIS_TZ)
    if symbol.endswith("-USD"):
        return "Ouvert", "Marché crypto généralement ouvert 24h/24, 7j/7."
    if now.weekday() >= 5:
        return "Fermé", "Les contrats or et pétrole sont généralement fermés le week-end."
    if now.time() >= time(23, 0) or now.time() < time(0, 5):
        return "Pause possible", "Une interruption quotidienne peut s'appliquer selon le contrat et le courtier."
    return "Horaires de séance", "Vérifie les horaires exacts auprès de ton courtier."


def normalize_yfinance_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()

    if isinstance(df.columns, pd.MultiIndex):
        wanted = {"Open", "High", "Low", "Close", "Volume"}
        for level in range(df.columns.nlevels):
            values = set(map(str, df.columns.get_level_values(level)))
            if wanted.intersection(values):
                df.columns = df.columns.get_level_values(level)
                break

    df.columns = [str(c).title() for c in df.columns]

    required = ["Open", "High", "Low", "Close"]
    if not set(required).issubset(df.columns):
        return pd.DataFrame()

    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required)
    df = df[(df["Close"] > 0) & (df["High"] >= df["Low"])]

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")

    df.index = df.index.tz_convert(PARIS_TZ)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    return df


@st.cache_data(ttl=30, show_spinner=False)
def download_market_data(symbol: str, period: str, interval: str) -> pd.DataFrame:
    try:
        raw = yf.download(
            symbol,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=False,
            threads=False,
            prepost=False,
        )
        return normalize_yfinance_frame(raw)
    except Exception as exc:
        LOGGER.exception("Erreur Yahoo Finance pour %s: %s", symbol, exc)
        return pd.DataFrame()


def get_market_data(symbol: str, period: str, interval: str) -> pd.DataFrame:
    return download_market_data(symbol, period, interval)


# =============================================================================
# INDICATORS AND MARKET STRUCTURE
# =============================================================================

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    high, low = out["High"], out["Low"]

    out["EMA9"] = close.ewm(span=9, adjust=False).mean()
    out["EMA21"] = close.ewm(span=21, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI"] = 100 - (100 / (1 + rs))
    out["RSI"] = out["RSI"].fillna(50)

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["ATR"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False).mean()

    typical = (high + low + close) / 3
    vol = out["Volume"].clip(lower=0)
    day_key = pd.Index(out.index.date)
    pv = typical * vol
    cum_pv = pv.groupby(day_key).cumsum()
    cum_vol = vol.groupby(day_key).cumsum().replace(0, np.nan)
    out["VWAP"] = (cum_pv / cum_vol).fillna(typical)

    out["VOL_SMA20"] = vol.rolling(20, min_periods=5).mean()
    return out.replace([np.inf, -np.inf], np.nan)


def find_market_structure(df: pd.DataFrame, lookback: int = 60) -> dict:
    """Swing points confirmed by the following candle."""
    if len(df) < 8:
        return {
            "label": "Données insuffisantes",
            "bias": 0,
            "event": "Surveillance",
            "swing_highs": [],
            "swing_lows": [],
        }

    start = max(2, len(df) - lookback)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    swing_highs, swing_lows = [], []

    for i in range(start, len(df) - 1):
        if highs[i] > highs[i - 1] and highs[i] >= highs[i + 1]:
            swing_highs.append((i, float(highs[i])))
        if lows[i] < lows[i - 1] and lows[i] <= lows[i + 1]:
            swing_lows.append((i, float(lows[i])))

    label, bias, event = "Range / indéterminé", 0, "Surveillance"

    if len(swing_highs) >= 2 and len(swing_lows) >= 2:
        h_prev, h_last = swing_highs[-2][1], swing_highs[-1][1]
        l_prev, l_last = swing_lows[-2][1], swing_lows[-1][1]

        if h_last > h_prev and l_last > l_prev:
            label, bias = "Haussière (HH / HL)", 1
        elif h_last < h_prev and l_last < l_prev:
            label, bias = "Baissière (LH / LL)", -1
        else:
            label = "Structure mixte"

        last_close = float(df["Close"].iloc[-1])
        last_atr = float(df["ATR"].iloc[-1]) if "ATR" in df and pd.notna(df["ATR"].iloc[-1]) else 0

        if last_atr > 0 and swing_highs and swing_lows:
            if last_close > swing_highs[-1][1] + 0.05 * last_atr:
                event = "BOS haussier" if bias >= 0 else "CHoCH haussier"
                bias = 1
            elif last_close < swing_lows[-1][1] - 0.05 * last_atr:
                event = "BOS baissier" if bias <= 0 else "CHoCH baissier"
                bias = -1
            else:
                event = "Structure en cours"

    return {
        "label": label,
        "bias": bias,
        "event": event,
        "swing_highs": swing_highs,
        "swing_lows": swing_lows,
    }


def liquidity_levels(df: pd.DataFrame, structure: dict, price: float, atr: float) -> dict:
    margin = max(atr * 0.2, price * 0.001)
    highs = [v for _, v in structure["swing_highs"] if v > price + margin]
    lows = [v for _, v in structure["swing_lows"] if v < price - margin]

    return {
        "bsl": sorted(set(highs))[:3],
        "ssl": sorted(set(lows), reverse=True)[:3],
    }


# =============================================================================
# SIGNAL ENGINE AND RISK MANAGEMENT
# =============================================================================

def analyze_market(
    df_raw: pd.DataFrame,
    min_score: int,
    atr_stop: float,
    rr_tp1: float,
    rr_tp2: float,
) -> dict:

    if df_raw.empty or len(df_raw) < 55:
        raise ValueError("Pas assez de bougies. Il en faut au moins 55 pour une analyse fiable.")

    df = add_indicators(df_raw).dropna(subset=["EMA50", "ATR"])

    if len(df) < 5:
        raise ValueError("Indicateurs indisponibles sur cette période.")

    last = df.iloc[-1]
    prev = df.iloc[-2]
    price = float(last["Close"])
    atr = float(last["ATR"])

    if not np.isfinite(atr) or atr <= 0:
        raise ValueError("ATR invalide : impossible de calculer le risque.")

    structure = find_market_structure(df)
    liq = liquidity_levels(df, structure, price, atr)

    score_buy, score_sell = 0, 0
    reasons_buy, reasons_sell = [], []

    def award(condition: bool, side: str, points: int, reason: str) -> None:
        nonlocal score_buy, score_sell
        if condition:
            if side == "BUY":
                score_buy += points
                reasons_buy.append(reason)
            else:
                score_sell += points
                reasons_sell.append(reason)

    award(last["EMA9"] > last["EMA21"], "BUY", 1, "EMA 9 au-dessus EMA 21")
    award(last["EMA9"] < last["EMA21"], "SELL", 1, "EMA 9 sous EMA 21")
    award(last["Close"] > last["EMA50"], "BUY", 1, "Prix au-dessus EMA 50")
    award(last["Close"] < last["EMA50"], "SELL", 1, "Prix sous EMA 50")
    award(last["MACD"] > last["MACD_SIGNAL"], "BUY", 1, "MACD haussier")
    award(last["MACD"] < last["MACD_SIGNAL"], "SELL", 1, "MACD baissier")
    award(52 <= last["RSI"] <= 68, "BUY", 1, "RSI confirme une dynamique positive")
    award(32 <= last["RSI"] <= 48, "SELL", 1, "RSI confirme une dynamique négative")
    award(structure["bias"] == 1, "BUY", 2, "Structure de marché haussière")
    award(structure["bias"] == -1, "SELL", 2, "Structure de marché baissière")
    award(last["Close"] > last["VWAP"], "BUY", 1, "Prix au-dessus VWAP")
    award(last["Close"] < last["VWAP"], "SELL", 1, "Prix sous VWAP")
    award(last["Close"] > prev["Close"], "BUY", 1, "Dernière clôture en hausse")
    award(last["Close"] < prev["Close"], "SELL", 1, "Dernière clôture en baisse")

    difference = score_buy - score_sell

    if score_buy >= min_score and difference >= 2:
        direction = "BUY"
        score = score_buy
        reasons = reasons_buy
    elif score_sell >= min_score and difference <= -2:
        direction = "SELL"
        score = score_sell
        reasons = reasons_sell
    else:
        direction = "ATTENTE"
        score = max(score_buy, score_sell)
        reasons = ["Confluence insuffisante : attendre une confirmation."]

    risk_distance = max(atr * atr_stop, price * 0.001)

    if direction == "BUY":
        entry = price
        stop = price - risk_distance
        tp1 = price + risk_distance * rr_tp1
        tp2 = price + risk_distance * rr_tp2
    elif direction == "SELL":
        entry = price
        stop = price + risk_distance
        tp1 = price - risk_distance * rr_tp1
        tp2 = price - risk_distance * rr_tp2
    else:
        entry = stop = tp1 = tp2 = None

    return {
        "df": df,
        "price": price,
        "atr": atr,
        "rsi": float(last["RSI"]),
        "ema9": float(last["EMA9"]),
        "ema21": float(last["EMA21"]),
        "ema50": float(last["EMA50"]),
        "vwap": float(last["VWAP"]),
        "macd": float(last["MACD"]),
        "macd_signal": float(last["MACD_SIGNAL"]),
        "score_buy": score_buy,
        "score_sell": score_sell,
        "direction": direction,
        "score": score,
        "reasons": reasons,
        "structure": structure,
        "liquidity": liq,
        "entry": entry,
        "stop": stop,
        "tp1": tp1,
        "tp2": tp2,
        "risk_distance": risk_distance if direction != "ATTENTE" else None,
    }


def calculate_position_size(
    capital: float,
    risk_pct: float,
    entry: float,
    stop: float,
) -> dict:

    risk_amount = max(0.0, capital) * max(0.0, risk_pct) / 100.0
    distance = abs(entry - stop)
    quantity = risk_amount / distance if distance > 0 else 0.0
    notional = quantity * entry

    return {
        "risk_amount": risk_amount,
        "quantity": quantity,
        "notional": notional,
    }


# =============================================================================
# BACKTEST WITHOUT LOOK-AHEAD
# =============================================================================

def run_simple_backtest(
    df_raw: pd.DataFrame,
    min_score: int,
    atr_stop: float,
    rr_tp1: float,
    max_trades: int = 100,
) -> dict:

    if len(df_raw) < 80:
        return {
            "trades": [],
            "count": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "note": "Historique insuffisant pour le backtest.",
        }

    df = add_indicators(df_raw).dropna(subset=["EMA50", "ATR"]).copy()
    trades = []
    start = max(55, len(df) - 350)
    i = start

    while i < len(df) - 2 and len(trades) < max_trades:
        hist = df.iloc[:i + 1]

        try:
            a = analyze_market(hist, min_score, atr_stop, rr_tp1, 2.0)
        except ValueError:
            i += 1
            continue

        side = a["direction"]

        if side == "ATTENTE":
            i += 1
            continue

        entry_idx = i + 1
        entry = float(df["Open"].iloc[entry_idx])
        atr = float(df["ATR"].iloc[i])
        dist = max(atr * atr_stop, entry * 0.001)

        if side == "BUY":
            stop, target = entry - dist, entry + dist * rr_tp1
        else:
            stop, target = entry + dist, entry - dist * rr_tp1

        end_idx = min(len(df) - 1, entry_idx + 12)
        outcome = "Ouvert / non atteint"
        exit_idx = end_idx
        exit_price = float(df["Close"].iloc[end_idx])

        for j in range(entry_idx, min(len(df), entry_idx + 13)):
            high = float(df["High"].iloc[j])
            low = float(df["Low"].iloc[j])

            if side == "BUY":
                if low <= stop:
                    outcome, exit_idx, exit_price = "STOP", j, stop
                    break
                if high >= target:
                    outcome, exit_idx, exit_price = "TP", j, target
                    break
            else:
                if high >= stop:
                    outcome, exit_idx, exit_price = "STOP", j, stop
                    break
                if low <= target:
                    outcome, exit_idx, exit_price = "TP", j, target
                    break

        pnl_pct = ((exit_price - entry) / entry * 100) * (1 if side == "BUY" else -1)

        trades.append({
            "Date": df.index[entry_idx].strftime("%Y-%m-%d %H:%M"),
            "Sens": side,
            "Entrée": entry,
            "Sortie": exit_price,
            "Résultat": outcome,
            "Perf %": pnl_pct,
        })

        i = max(i + 1, exit_idx + 1)

    wins = sum(t["Résultat"] == "TP" for t in trades)
    losses = sum(t["Résultat"] == "STOP" for t in trades)
    resolved = wins + losses

    return {
        "trades": trades,
        "count": len(trades),
        "wins": wins,
        "losses": losses,
        "win_rate": (wins / resolved * 100) if resolved else 0.0,
        "note": "Simulation indicative, sans frais, spread, slippage ni exécution réelle.",
    }


# =============================================================================
# SCREENSHOT READING
# =============================================================================

def analyze_screenshot(uploaded_file) -> dict | None:
    if uploaded_file is None:
        return None

    if Image is None:
        return {
            "bias": 0,
            "green_pct": 50.0,
            "summary": "Installe Pillow pour lire les captures.",
        }

    try:
        uploaded_file.seek(0)
        img = Image.open(uploaded_file).convert("RGB")
        width, height = img.size

        crop = img.crop((
            int(width * .45),
            int(height * .10),
            int(width * .95),
            int(height * .85),
        ))

        arr = np.asarray(crop, dtype=np.int16)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        green = int(np.sum((g > r + 25) & (g > b + 20) & (g > 80)))
        red = int(np.sum((r > g + 25) & (r > b + 20) & (r > 80)))
        total = green + red

        if total < 50:
            return {
                "bias": 0,
                "green_pct": 50.0,
                "summary": "Capture reçue, lecture neutre.",
            }

        pct = green / total * 100

        if pct >= 56:
            bias, summary = 1, f"Dominante verte ({pct:.0f}%)."
        elif pct <= 44:
            bias, summary = -1, f"Dominante rouge ({100-pct:.0f}%)."
        else:
            bias, summary = 0, f"Couleurs équilibrées ({pct:.0f}% vert)."

        return {"bias": bias, "green_pct": pct, "summary": summary}

    except Exception:
        return {
            "bias": 0,
            "green_pct": 50.0,
            "summary": "Capture illisible.",
        }


# =============================================================================
# CHARTS AND DISPLAY
# =============================================================================

def fmt_price(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    if abs(value) >= 100:
        return f"{value:,.2f}"
    if abs(value) >= 1:
        return f"{value:,.4f}"
    return f"{value:.6f}"


def build_chart(analysis: dict, symbol: str, bars: int) -> go.Figure:
    df = analysis["df"].tail(bars)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.76, 0.24],
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="Prix",
        ),
        row=1,
        col=1,
    )

    for col, name in [
        ("EMA9", "EMA 9"),
        ("EMA21", "EMA 21"),
        ("EMA50", "EMA 50"),
        ("VWAP", "VWAP"),
    ]:
        fig.add_trace(
            go.Scatter(x=df.index, y=df[col], mode="lines", name=name),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], name="Volume", opacity=.45),
        row=2,
        col=1,
    )

    for key, label in [
        ("entry", "Entrée"),
        ("stop", "Stop"),
        ("tp1", "TP1"),
        ("tp2", "TP2"),
    ]:
        value = analysis.get(key)
        if value is not None:
            fig.add_hline(
                y=value,
                line_dash="dash",
                annotation_text=f"{label}: {fmt_price(value)}",
                row=1,
                col=1,
            )

    fig.update_layout(
        template="plotly_dark",
        height=650,
        margin=dict(l=10, r=10, t=35, b=10),
        paper_bgcolor="#0b1020",
        plot_bgcolor="#111827",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", y=1.02),
        title=f"{symbol} — analyse technique",
    )

    fig.update_yaxes(title_text="Prix", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)

    return fig


def render_analysis(
    analysis: dict,
    symbol: str,
    capital: float,
    risk_pct: float,
) -> None:

    direction = analysis["direction"]
    color = "🟢" if direction == "BUY" else "🔴" if direction == "SELL" else "🟡"

    st.markdown(f"### {color} Signal : **{direction}**")

    st.caption(
        f"Confluence acheteuse {analysis['score_buy']} — "
        f"vendeuse {analysis['score_sell']} — score retenu {analysis['score']}"
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Prix", fmt_price(analysis["price"]))
    m2.metric("RSI 14", f"{analysis['rsi']:.1f}")
    m3.metric("ATR 14", fmt_price(analysis["atr"]))
    m4.metric("Structure", analysis["structure"]["label"])

    if direction != "ATTENTE":
        p = calculate_position_size(
            capital,
            risk_pct,
            analysis["entry"],
            analysis["stop"],
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Entrée indicative", fmt_price(analysis["entry"]))
        c2.metric("Stop théorique", fmt_price(analysis["stop"]))
        c3.metric("TP1", fmt_price(analysis["tp1"]))
        c4.metric("TP2", fmt_price(analysis["tp2"]))

        st.info(
            f"Risque théorique: **{p['risk_amount']:.2f} €** "
            f"({risk_pct:.2f}% du capital) · "
            f"Quantité théorique: **{p['quantity']:.6g}** · "
            f"Notionnel estimé: **{p['notional']:.2f} €**. "
            "À adapter au contrat, à la devise, au levier et aux spécifications du courtier."
        )
    else:
        st.warning("Pas de configuration suffisamment confirmée. Ne force pas une entrée.")

    with st.expander("Pourquoi ce signal ?"):
        for reason in analysis["reasons"]:
            st.write(f"• {reason}")

        st.write(f"Événement de structure : **{analysis['structure']['event']}**")
        st.write(
            f"EMA 9 / 21 / 50 : "
            f"{fmt_price(analysis['ema9'])} / "
            f"{fmt_price(analysis['ema21'])} / "
            f"{fmt_price(analysis['ema50'])}"
        )
        st.write(f"VWAP : {fmt_price(analysis['vwap'])}")
        st.write(
            f"MACD : {analysis['macd']:.5f} | "
            f"Signal : {analysis['macd_signal']:.5f}"
        )

    liq = analysis["liquidity"]
    l1, l2 = st.columns(2)

    l1.write("**Liquidité au-dessus (BSL)**")
    l1.write(
        ", ".join(fmt_price(x) for x in liq["bsl"])
        if liq["bsl"]
        else "Aucun niveau proche détecté"
    )

    l2.write("**Liquidité en dessous (SSL)**")
    l2.write(
        ", ".join(fmt_price(x) for x in liq["ssl"])
        if liq["ssl"]
        else "Aucun niveau proche détecté"
    )


# =============================================================================
# APPLICATION
# =============================================================================

def main() -> None:
    init_state()

    st.title("📊 Trading Live Pro H24")
    st.caption(
        "Analyse technique multi-actifs · Signaux indicatifs · Gestion du risque"
    )

    with st.sidebar:
        st.header("⚙️ Configuration")

        asset_label = st.selectbox("Actif", list(ASSETS.keys()), index=0)
        symbol = ASSETS[asset_label]

        horizon_label = st.selectbox(
            "Horizon",
            list(HORIZONS.keys()),
            index=0,
        )
        horizon = HORIZONS[horizon_label]

        capital = st.number_input(
            "Capital de référence (€)",
            min_value=0.0,
            value=float(DEFAULTS["capital"]),
            step=100.0,
        )

        risk_pct = st.slider(
            "Risque par position (%)",
            min_value=0.1,
            max_value=3.0,
            value=float(DEFAULTS["risk_pct"]),
            step=0.1,
        )

        min_score = st.slider(
            "Score minimum",
            min_value=3,
            max_value=8,
            value=int(DEFAULTS["min_score"]),
        )

        atr_stop = st.slider(
            "Stop (multiple ATR)",
            min_value=0.5,
            max_value=3.0,
            value=float(DEFAULTS["atr_stop"]),
            step=0.1,
        )

        rr_tp1 = st.slider(
            "TP1 (ratio R)",
            min_value=0.5,
            max_value=3.0,
            value=float(DEFAULTS["rr_tp1"]),
            step=0.1,
        )

        rr_tp2 = st.slider(
            "TP2 (ratio R)",
            min_value=1.0,
            max_value=5.0,
            value=float(DEFAULTS["rr_tp2"]),
            step=0.1,
        )

        refresh_seconds = st.select_slider(
            "Rafraîchissement",
            options=[5, 10, 15, 30, 60],
            value=15,
        )

        st.caption(
            "Les cours Yahoo Finance peuvent être différés et ne constituent pas un flux d'exécution."
        )

    if st_autorefresh is not None:
        st_autorefresh(
            interval=refresh_seconds * 1000,
            key="market_refresh",
        )
    else:
        st.warning(
            "Pour actualiser automatiquement: installe streamlit-autorefresh. "
            "Le bouton Actualiser reste disponible."
        )

    if st.button("🔄 Actualiser maintenant"):
        download_market_data.clear()
        st.rerun()

    status, status_detail = market_status(symbol)

    if status == "Fermé":
        st.warning(f"Marché: {status}. {status_detail}")
    else:
        st.info(f"Marché: {status}. {status_detail}")

    with st.spinner(f"Récupération des données {asset_label}..."):
        raw = get_market_data(
            symbol,
            horizon["period"],
            horizon["interval"],
        )

    if raw.empty:
        st.error(
            "Aucune donnée reçue de Yahoo Finance. "
            "Réessaie plus tard ou vérifie le symbole/la connexion."
        )
        return

    try:
        analysis = analyze_market(
            raw,
            min_score,
            atr_stop,
            rr_tp1,
            rr_tp2,
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    st.markdown(f"### {asset_label} · {horizon_label}")

    st.caption(
        f"Dernière bougie disponible : "
        f"{analysis['df'].index[-1].strftime('%d/%m/%Y %H:%M:%S %Z')}"
    )

    render_analysis(
        analysis,
        symbol,
        capital,
        risk_pct,
    )

    st.plotly_chart(
        build_chart(analysis, symbol, horizon["bars"]),
        use_container_width=True,
    )

    col_a, col_b = st.columns(2)

    with col_a:
        if st.button(
            "➕ Ajouter le signal au journal",
            disabled=analysis["direction"] == "ATTENTE",
            use_container_width=True,
        ):
            add_journal_entry({
                "date": datetime.now(PARIS_TZ).isoformat(timespec="seconds"),
                "actif": asset_label,
                "symbole": symbol,
                "sens": analysis["direction"],
                "prix": analysis["price"],
                "stop": analysis["stop"],
                "tp1": analysis["tp1"],
                "tp2": analysis["tp2"],
                "score_achat": analysis["score_buy"],
                "score_vente": analysis["score_sell"],
            })

            st.success("Signal ajouté au journal.")

    with col_b:
        if st.button(
            "🧪 Lancer le backtest",
            use_container_width=True,
        ):
            with st.spinner("Backtest en cours..."):
                bt = run_simple_backtest(
                    raw,
                    min_score,
                    atr_stop,
                    rr_tp1,
                )

            st.session_state.backtest_result = bt

    if "backtest_result" in st.session_state:
        bt = st.session_state.backtest_result

        st.subheader("🧪 Backtest historique")

        b1, b2, b3, b4 = st.columns(4)

        b1.metric("Transactions simulées", bt["count"])
        b2.metric("TP atteints", bt["wins"])
        b3.metric("Stops touchés", bt["losses"])
        b4.metric(
            "Taux TP parmi trades résolus",
            f"{bt['win_rate']:.1f}%",
        )

        st.caption(bt["note"])

        if bt["trades"]:
            st.dataframe(
                pd.DataFrame(bt["trades"]),
                use_container_width=True,
                hide_index=True,
            )

    st.subheader("🖼️ Lecture heuristique d'une capture")

    uploaded = st.file_uploader(
        "Importer une capture de graphique (facultatif)",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded is not None:
        result = analyze_screenshot(uploaded)

        st.image(
            uploaded,
            caption="Capture importée",
            use_container_width=True,
        )

        st.info(
            result["summary"]
            + " Cette lecture par couleurs est très approximative "
            + "et n'entre pas dans le calcul du signal."
        )

    st.subheader("📓 Journal des signaux")

    if st.session_state.journal:
        journal_df = pd.DataFrame(st.session_state.journal)

        st.dataframe(
            journal_df,
            use_container_width=True,
            hide_index=True,
        )

        if st.button("Effacer le journal"):
            st.session_state.journal = []
            save_memory()
            st.rerun()
    else:
        st.caption("Aucun signal enregistré pour le moment.")

    with st.expander("ℹ️ Limites et précautions"):
        st.markdown(
            """
            - Cette application fournit une aide à l'analyse, pas une recommandation financière.
            - Yahoo Finance n'est pas garanti temps réel; les données peuvent être différées, incomplètes ou indisponibles.
            - Les signaux reposent sur des règles techniques simples et peuvent produire de faux signaux.
            - Le backtest est une simulation simplifiée: frais, spread, slippage, liquidité, financement et contraintes des contrats ne sont pas modélisés.
            - Si une bougie touche le stop et l'objectif dans la même période, le backtest retient le stop en premier (hypothèse prudente).
            - Le dimensionnement est théorique. Vérifie la valeur du point, la taille du contrat, la devise et le levier chez ton courtier.
            - Aucun ordre n'est envoyé à un courtier. Le passage d'ordre reste manuel.
            """
        )


if __name__ == "__main__":
    main()
