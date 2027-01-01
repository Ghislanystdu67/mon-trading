from __future__ import annotations

import csv
import io
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Iterable

import pandas as pd
import streamlit as st

DB_PATH = Path("analytics.db")
DEFAULT_MONTH = datetime.now().strftime("%Y-%m")


@dataclass
class SessionRecord:
    source: str
    month: str = DEFAULT_MONTH
    kind: str = "inline"  # "video_ref" | "data_file" | "inline"
    weight: float = 1.0
    tp1: float | None = None
    tp2: float | None = None
    tp3: float | None = None
    entries: list[float] = field(default_factory=list)
    exits: list[float] = field(default_factory=list)


def _safe_mean(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(mean(vals), 4) if vals else None


def _safe_median(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(median(vals), 4) if vals else None


def _safe_weighted_mean(pairs: Iterable[tuple[float | None, float]]) -> float | None:
    valid = [(v, w) for v, w in pairs if v is not None and w > 0]
    if not valid:
        return None
    total_w = sum(w for _, w in valid)
    return round(sum(v * w for v, w in valid) / total_w, 4)


def _safe_std(values: Iterable[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return round(pstdev(vals), 4) if len(vals) > 1 else 0.0


def _parse_float_list(raw: str | None) -> list[float]:
    if not raw:
        return []
    parts = raw.replace(";", "|").replace(",", "|").split("|")
    out: list[float] = []
    for p in parts:
        s = p.strip()
        if s:
            out.append(float(s))
    return out


def _parse_optional_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    return float(s) if s else None


def _fmt(val: float | None) -> str:
    return "-" if val is None else str(val)


class AnalyticsStore:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()
        if self.count_records() == 0:
            self._seed_examples()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source TEXT NOT NULL,
                    month TEXT NOT NULL DEFAULT '2027-01',
                    kind TEXT NOT NULL,
                    weight REAL NOT NULL,
                    tp1 REAL,
                    tp2 REAL,
                    tp3 REAL,
                    entries_json TEXT NOT NULL,
                    exits_json TEXT NOT NULL
                )
                """
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(records)").fetchall()}
            if "month" not in cols:
                conn.execute(
                    f"ALTER TABLE records ADD COLUMN month TEXT NOT NULL DEFAULT '{DEFAULT_MONTH}'"
                )

    def _seed_examples(self) -> None:
        samples = [
            SessionRecord("lot_aout", "2026-08", "inline", 1.0, 101.5, 105.0, 109.0, [98.5, 99.5], [104.0, 108.0]),
            SessionRecord("lot_sept", "2026-09", "inline", 1.0, 102.0, 106.5, 111.0, [99.0, 100.5], [105.0, 110.0]),
            SessionRecord("lot_oct", "2026-10", "inline", 1.2, 102.8, 107.2, 112.0, [99.8, 101.0], [106.5, 111.2]),
            SessionRecord("lot_nov", "2026-11", "inline", 1.3, 103.2, 107.8, 112.8, [100.2, 101.4], [107.0, 112.0]),
            SessionRecord("lot_dec", "2026-12", "inline", 1.5, 103.5, 108.0, 113.0, [100.0, 101.2], [107.0, 112.5]),
            SessionRecord("lot_jan", "2027-01", "inline", 1.5, 104.0, 108.6, 113.8, [100.5, 101.8], [108.0, 113.2]),
        ]
        for rec in samples:
            self.add_record(rec)

    def count_records(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM records").fetchone()
            return int(row[0]) if row else 0

    def list_records(self) -> list[tuple[int, SessionRecord]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, source, month, kind, weight, tp1, tp2, tp3, entries_json, exits_json
                FROM records
                ORDER BY month ASC, id ASC
                """
            ).fetchall()
        out: list[tuple[int, SessionRecord]] = []
        for row_id, source, month, kind, weight, tp1, tp2, tp3, entries_json, exits_json in rows:
            out.append(
                (
                    int(row_id),
                    SessionRecord(
                        source=source,
                        month=month or DEFAULT_MONTH,
                        kind=kind,
                        weight=float(weight),
                        tp1=tp1,
                        tp2=tp2,
                        tp3=tp3,
                        entries=json.loads(entries_json),
                        exits=json.loads(exits_json),
                    ),
                )
            )
        return out

    def add_record(self, rec: SessionRecord) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO records (source, month, kind, weight, tp1, tp2, tp3, entries_json, exits_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.source,
                    rec.month.strip() or DEFAULT_MONTH,
                    rec.kind,
                    max(0.0001, float(rec.weight)),
                    rec.tp1,
                    rec.tp2,
                    rec.tp3,
                    json.dumps(rec.entries),
                    json.dumps(rec.exits),
                ),
            )
            return int(cur.lastrowid)

    def delete_record(self, record_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM records WHERE id = ?", (record_id,))
            return cur.rowcount > 0

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM records")

    def import_json_bytes(self, content: bytes, filename: str) -> int:
        data = json.loads(content.decode("utf-8"))
        items = data if isinstance(data, list) else [data]
        added = 0
        for idx, item in enumerate(items, start=1):
            self.add_record(
                SessionRecord(
                    source=str(item.get("source") or f"{filename}#{idx}"),
                    month=str(item.get("month") or DEFAULT_MONTH),
                    kind=str(item.get("kind") or "data_file"),
                    weight=max(0.0001, float(item.get("weight") or 1.0)),
                    tp1=float(item["tp1"]) if item.get("tp1") is not None else None,
                    tp2=float(item["tp2"]) if item.get("tp2") is not None else None,
                    tp3=float(item["tp3"]) if item.get("tp3") is not None else None,
                    entries=[float(x) for x in item.get("entries", [])],
                    exits=[float(x) for x in item.get("exits", [])],
                )
            )
            added += 1
        return added

    def import_csv_bytes(self, content: bytes, filename: str) -> int:
        text = content.decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        added = 0
        for idx, row in enumerate(reader, start=1):
            self.add_record(
                SessionRecord(
                    source=(row.get("source") or f"{filename}#row{idx}").strip(),
                    month=(row.get("month") or DEFAULT_MONTH).strip(),
                    kind=(row.get("kind") or "data_file").strip(),
                    weight=max(0.0001, float(row.get("weight") or 1.0)),
                    tp1=_parse_optional_float(row.get("tp1")),
                    tp2=_parse_optional_float(row.get("tp2")),
                    tp3=_parse_optional_float(row.get("tp3")),
                    entries=_parse_float_list(row.get("entries")),
                    exits=_parse_float_list(row.get("exits")),
                )
            )
            added += 1
        return added

    def compute_summary(self, indexed: list[tuple[int, SessionRecord]]) -> dict:
        recs = [r for _, r in indexed]
        all_entries = [x for r in recs for x in r.entries]
        all_exits = [x for r in recs for x in r.exits]

        avg_tp1 = _safe_mean(r.tp1 for r in recs)
        avg_tp2 = _safe_mean(r.tp2 for r in recs)
        avg_tp3 = _safe_mean(r.tp3 for r in recs)
        avg_entries = _safe_mean(all_entries)
        avg_exits = _safe_mean(all_exits)

        w_tp1 = _safe_weighted_mean((r.tp1, r.weight) for r in recs)
        w_tp2 = _safe_weighted_mean((r.tp2, r.weight) for r in recs)
        w_tp3 = _safe_weighted_mean((r.tp3, r.weight) for r in recs)
        w_entries = _safe_weighted_mean((mean(r.entries), r.weight) for r in recs if r.entries)
        w_exits = _safe_weighted_mean((mean(r.exits), r.weight) for r in recs if r.exits)

        tp_candidates = [v for v in (w_tp1, w_tp2, w_tp3) if v is not None]
        best_tp_estimate = round(mean(tp_candidates), 4) if tp_candidates else None
        net_flow = (
            round(w_exits - w_entries, 4)
            if (w_exits is not None and w_entries is not None)
            else None
        )

        months = sorted({r.month for r in recs})
        monthly_rows = []
        for m in months:
            m_recs = [r for r in recs if r.month == m]
            m_entries = [x for r in m_recs for x in r.entries]
            m_exits = [x for r in m_recs for x in r.exits]
            m_w_entries = _safe_weighted_mean((mean(r.entries), r.weight) for r in m_recs if r.entries)
            m_w_exits = _safe_weighted_mean((mean(r.exits), r.weight) for r in m_recs if r.exits)
            monthly_rows.append(
                {
                    "month": m,
                    "entries_avg": _safe_mean(m_entries) or 0.0,
                    "tp1_avg": _safe_weighted_mean((r.tp1, r.weight) for r in m_recs) or 0.0,
                    "tp2_avg": _safe_weighted_mean((r.tp2, r.weight) for r in m_recs) or 0.0,
                    "tp3_avg": _safe_weighted_mean((r.tp3, r.weight) for r in m_recs) or 0.0,
                    "exits_avg": _safe_mean(m_exits) or 0.0,
                    "net_flow": (
                        round(m_w_exits - m_w_entries, 4)
                        if (m_w_exits is not None and m_w_entries is not None)
                        else 0.0
                    ),
                }
            )

        return {
            "counts": {
                "records": len(recs),
                "video_refs": sum(1 for r in recs if r.kind == "video_ref"),
                "entries": len(all_entries),
                "exits": len(all_exits),
            },
            "averages_simple": {
                "entries": avg_entries,
                "tp1": avg_tp1,
                "tp2": avg_tp2,
                "tp3": avg_tp3,
                "exits": avg_exits,
            },
            "averages_weighted": {
                "entries": w_entries,
                "tp1": w_tp1,
                "tp2": w_tp2,
                "tp3": w_tp3,
                "exits": w_exits,
            },
            "medians": {
                "entries": _safe_median(all_entries),
                "tp1": _safe_median(r.tp1 for r in recs),
                "tp2": _safe_median(r.tp2 for r in recs),
                "tp3": _safe_median(r.tp3 for r in recs),
                "exits": _safe_median(all_exits),
            },
            "dispersion_std": {
                "entries": _safe_std(all_entries),
                "tp1": _safe_std(r.tp1 for r in recs),
                "tp2": _safe_std(r.tp2 for r in recs),
                "tp3": _safe_std(r.tp3 for r in recs),
                "exits": _safe_std(all_exits),
            },
            "estimation": {
                "best_tp_estimate": best_tp_estimate,
                "tp_min": min(tp_candidates) if tp_candidates else None,
                "tp_max": max(tp_candidates) if tp_candidates else None,
                "net_flow": net_flow,
                "confidence_score": round(min(1.0, len(recs) / 10.0), 2),
            },
            "monthly": monthly_rows,
            "records": [
                {
                    "id": row_id,
                    "month": r.month,
                    "source": r.source,
                    "kind": r.kind,
                    "weight": r.weight,
                    "tp1": r.tp1,
                    "tp2": r.tp2,
                    "tp3": r.tp3,
                    "entries": r.entries,
                    "exits": r.exits,
                }
                for row_id, r in indexed
            ],
        }

    def to_csv(self, data: dict) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["metric", "simple_avg", "weighted_avg", "median", "std_dev"])
        for key, label in [
            ("entries", "Entrées"),
            ("tp1", "TP1"),
            ("tp2", "TP2"),
            ("tp3", "TP3"),
            ("exits", "Sorties"),
        ]:
            writer.writerow(
                [
                    label,
                    data["averages_simple"][key],
                    data["averages_weighted"][key],
                    data["medians"][key],
                    data["dispersion_std"][key],
                ]
            )
        return buf.getvalue()


st.set_page_config(page_title="TP1 / TP2 / TP3 & Flux", layout="wide")
store = AnalyticsStore()

st.title("Tableau de bord — Entrées, TP1, TP2, TP3, Sorties")

all_indexed = store.list_records()
all_months = sorted({r.month for _, r in all_indexed})
selected_months = st.multiselect(
    "Filtrer par mois (à jour)",
    options=all_months,
    default=all_months,
)

filtered_indexed = (
    [item for item in all_indexed if item[1].month in selected_months]
    if selected_months
    else all_indexed
)
data = store.compute_summary(filtered_indexed)
est = data["estimation"]

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Sources", data["counts"]["records"])
c2.metric("Réf. vidéos", data["counts"]["video_refs"])
c3.metric("Estimation cible TP", _fmt(est["best_tp_estimate"]))
c4.metric("Fourchette TP", f"{_fmt(est['tp_min'])} → {_fmt(est['tp_max'])}")
c5.metric("Flux net", _fmt(est["net_flow"]))
c6.metric("Confiance", f"{int((est['confidence_score'] or 0) * 100)}%")

left, right = st.columns(2)

with left:
    st.subheader("Ajouter une mesure / référence")
    with st.form("add_form", clear_on_submit=True):
        source = st.text_input("Source", placeholder="video_1.mp4 ou lot_jan")
        month = st.text_input("Mois (AAAA-MM)", value=DEFAULT_MONTH)
        kind = st.selectbox("Type", ["inline", "data_file", "video_ref"])
        weight = st.number_input("Poids", min_value=0.0001, value=1.0, step=0.1)
        entries_raw = st.text_input("Entrées (séparées par virgule)", placeholder="100.5, 101.8")
        tp1 = st.number_input("TP1", value=0.0, step=0.5)
        tp2 = st.number_input("TP2", value=0.0, step=0.5)
        tp3 = st.number_input("TP3", value=0.0, step=0.5)
        exits_raw = st.text_input("Sorties (séparées par virgule)", placeholder="108, 113.2")
        submitted = st.form_submit_button("Ajouter")
        if submitted and source.strip():
            store.add_record(
                SessionRecord(
                    source=source.strip(),
                    month=month.strip() or DEFAULT_MONTH,
                    kind=kind,
                    weight=float(weight),
                    tp1=float(tp1) if tp1 != 0.0 else None,
                    tp2=float(tp2) if tp2 != 0.0 else None,
                    tp3=float(tp3) if tp3 != 0.0 else None,
                    entries=_parse_float_list(entries_raw),
                    exits=_parse_float_list(exits_raw),
                )
            )
            st.rerun()

with right:
    st.subheader("Import / Export (SQLite)")
    uploaded = st.file_uploader("Importer .json ou .csv", type=["json", "csv"])
    if uploaded is not None and st.button("Importer le fichier"):
        raw = uploaded.getvalue()
        try:
            if uploaded.name.lower().endswith(".csv"):
                n = store.import_csv_bytes(raw, uploaded.name)
            else:
                n = store.import_json_bytes(raw, uploaded.name)
            st.success(f"{n} ligne(s) importée(s).")
            st.rerun()
        except Exception as exc:
            st.error(f"Erreur d'import : {exc}")

    col_dl1, col_dl2, col_clr = st.columns(3)
    col_dl1.download_button(
        "Export CSV",
        data=store.to_csv(data),
        file_name="summary_metrics.csv",
        mime="text/csv",
    )
    col_dl2.download_button(
        "Export JSON",
        data=json.dumps(data, indent=2, ensure_ascii=False),
        file_name="summary.json",
        mime="application/json",
    )
    if col_clr.button("Vider"):
        store.clear()
        st.rerun()

g1, g2 = st.columns(2)

with g1:
    st.subheader("Graphique comparatif (Moyennes & Médiane)")
    keys = ["entries", "tp1", "tp2", "tp3", "exits"]
    labels = ["Entrées", "TP1", "TP2", "TP3", "Sorties"]
    comp_df = pd.DataFrame(
        {
            "Moyenne simple": [data["averages_simple"][k] or 0.0 for k in keys],
            "Moyenne pondérée": [data["averages_weighted"][k] or 0.0 for k in keys],
            "Médiane": [data["medians"][k] or 0.0 for k in keys],
        },
        index=labels,
    )
    st.bar_chart(comp_df)

with g2:
    st.subheader("Évolution mensuelle (TP1 / TP2 / TP3)")
    if data["monthly"]:
        m_df = pd.DataFrame(data["monthly"]).set_index("month")
        st.line_chart(m_df[["tp1_avg", "tp2_avg", "tp3_avg"]])
    else:
        st.info("Aucune donnée mensuelle.")

g3, g4 = st.columns(2)

with g3:
    st.subheader("Flux net mensuel")
    if data["monthly"]:
        m_df = pd.DataFrame(data["monthly"]).set_index("month")
        st.area_chart(m_df[["net_flow", "entries_avg", "exits_avg"]])

with g4:
    st.subheader("Dispersion (Écart-type)")
    std_df = pd.DataFrame(
        {"Écart-type": [data["dispersion_std"][k] or 0.0 for k in keys]},
        index=labels,
    )
    st.bar_chart(std_df)

st.subheader("Sources enregistrées")
if data["records"]:
    st.dataframe(pd.DataFrame(data["records"]), use_container_width=True)
    del_id = st.number_input("ID à supprimer", min_value=1, step=1)
    if st.button("Supprimer l'ID"):
        if store.delete_record(int(del_id)):
            st.rerun()
        else:
            st.warning("ID introuvable.")
else:
    st.info("Aucune source enregistrée.")