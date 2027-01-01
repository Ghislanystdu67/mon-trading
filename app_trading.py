from __future__ import annotations

import csv
import io
import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Iterable

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

DB_PATH = Path("analytics.db")


@dataclass
class SessionRecord:
    source: str
    kind: str = "inline"  # "video_ref" | "data_file" | "inline"
    weight: float = 1.0
    tp1: float | None = None
    tp2: float | None = None
    tp3: float | None = None
    entries: list[float] = field(default_factory=list)
    exits: list[float] = field(default_factory=list)


class RecordPayload(BaseModel):
    source: str = "session_manuelle"
    kind: str = "inline"
    weight: float = Field(default=1.0, gt=0)
    tp1: float | None = None
    tp2: float | None = None
    tp3: float | None = None
    entries: list[float] = Field(default_factory=list)
    exits: list[float] = Field(default_factory=list)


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

    def _seed_examples(self) -> None:
        samples = [
            SessionRecord("exemple_1", "inline", 1.0, 102.0, 106.5, 111.0, [99.0, 100.5], [105.0, 110.0]),
            SessionRecord("exemple_2", "inline", 1.5, 103.5, 108.0, 113.0, [100.0, 101.2], [107.0, 112.5]),
        ]
        for rec in samples:
            self.add_record(
                RecordPayload(
                    source=rec.source,
                    kind=rec.kind,
                    weight=rec.weight,
                    tp1=rec.tp1,
                    tp2=rec.tp2,
                    tp3=rec.tp3,
                    entries=rec.entries,
                    exits=rec.exits,
                )
            )

    def count_records(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM records").fetchone()
            return int(row[0]) if row else 0

    def list_records(self) -> list[tuple[int, SessionRecord]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, source, kind, weight, tp1, tp2, tp3, entries_json, exits_json
                FROM records
                ORDER BY id ASC
                """
            ).fetchall()
        out: list[tuple[int, SessionRecord]] = []
        for row_id, source, kind, weight, tp1, tp2, tp3, entries_json, exits_json in rows:
            out.append(
                (
                    int(row_id),
                    SessionRecord(
                        source=source,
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

    def add_record(self, payload: RecordPayload) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO records (source, kind, weight, tp1, tp2, tp3, entries_json, exits_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.source,
                    payload.kind,
                    payload.weight,
                    payload.tp1,
                    payload.tp2,
                    payload.tp3,
                    json.dumps(payload.entries),
                    json.dumps(payload.exits),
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
                RecordPayload(
                    source=str(item.get("source") or f"{filename}#{idx}"),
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
                RecordPayload(
                    source=(row.get("source") or f"{filename}#row{idx}").strip(),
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

    def summary(self) -> dict:
        indexed = self.list_records()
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
        confidence_score = round(min(1.0, len(recs) / 10.0), 2)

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
                "confidence_score": confidence_score,
            },
            "records": [
                {
                    "id": row_id,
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

    def to_csv(self) -> str:
        s = self.summary()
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
                    s["averages_simple"][key],
                    s["averages_weighted"][key],
                    s["medians"][key],
                    s["dispersion_std"][key],
                ]
            )
        return buf.getvalue()


app = FastAPI(title="TP & Flux Analytics App v2")
store = AnalyticsStore()


HTML_PAGE = """<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <title>Application TP1 / TP2 / TP3 & Flux (v2)</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    body { font-family: system-ui, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; margin-bottom: 20px; }
    .card { background: #1e293b; border-radius: 12px; padding: 16px; border: 1px solid #334155; }
    input, select, button { padding: 8px 10px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; margin: 4px 0; }
    button { cursor: pointer; background: #2563eb; border: none; font-weight: 600; }
    button.secondary { background: #475569; }
    button.danger { background: #b91c1c; padding: 4px 8px; font-size: 12px; }
    table { width: 100%; border-collapse: collapse; font-size: 14px; }
    th, td { border-bottom: 1px solid #334155; padding: 8px; text-align: left; }
    .kpis { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }
    .kpi { background: #1e293b; padding: 12px 16px; border-radius: 10px; border: 1px solid #334155; min-width: 150px; }
  </style>
</head>
<body>
  <h1>Tableau de bord v2 — Entrées, TP1, TP2, TP3, Sorties</h1>
  <div class="kpis" id="kpis"></div>

  <div class="grid">
    <div class="card">
      <h3>Ajouter une mesure / référence</h3>
      <form id="addForm">
        <input id="source" placeholder="Source (ex: video_1.mp4 ou lot_a)" required />
        <select id="kind">
          <option value="inline">inline (données)</option>
          <option value="data_file">data_file</option>
          <option value="video_ref">video_ref (référence vidéo)</option>
        </select>
        <input id="weight" type="number" step="any" value="1" placeholder="Poids" />
        <input id="entries" placeholder="Entrées (ex: 99, 100.5)" />
        <input id="tp1" type="number" step="any" placeholder="TP1" />
        <input id="tp2" type="number" step="any" placeholder="TP2" />
        <input id="tp3" type="number" step="any" placeholder="TP3" />
        <input id="exits" placeholder="Sorties (ex: 105, 110)" />
        <button type="submit">Ajouter</button>
      </form>
    </div>

    <div class="card">
      <h3>Import / Export (SQLite activé)</h3>
      <p>Importer un fichier <strong>.json</strong> ou <strong>.csv</strong> :</p>
      <input type="file" id="fileInput" accept=".json,.csv" />
      <button onclick="uploadFile()">Importer</button>
      <div style="margin-top:12px;">
        <a href="/api/export.csv"><button type="button" class="secondary">Export CSV</button></a>
        <a href="/api/export.json"><button type="button" class="secondary">Export JSON</button></a>
        <button type="button" class="secondary" onclick="resetData()">Vider</button>
      </div>
    </div>
  </div>

  <div class="card" style="margin-bottom:20px;">
    <canvas id="chart" height="90"></canvas>
  </div>

  <div class="card">
    <h3>Sources enregistrées</h3>
    <table>
      <thead>
        <tr><th>ID</th><th>Source</th><th>Type</th><th>Poids</th><th>Entrées</th><th>TP1</th><th>TP2</th><th>TP3</th><th>Sorties</th><th>Action</th></tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
  </div>

  <script>
    let chart;
    const parseNums = (s) => s.split(',').map(x => parseFloat(x.trim())).filter(x => !Number.isNaN(x));

    async function refresh() {
      const res = await fetch('/api/summary');
      const data = await res.json();
      const est = data.estimation;

      document.getElementById('kpis').innerHTML = `
        <div class="kpi"><div>Sources</div><strong>${data.counts.records}</strong></div>
        <div class="kpi"><div>Réf. vidéos</div><strong>${data.counts.video_refs}</strong></div>
        <div class="kpi"><div>Estimation cible TP</div><strong>${est.best_tp_estimate ?? '-'}</strong></div>
        <div class="kpi"><div>Fourchette TP</div><strong>${est.tp_min ?? '-'} → ${est.tp_max ?? '-'}</strong></div>
        <div class="kpi"><div>Flux net</div><strong>${est.net_flow ?? '-'}</strong></div>
        <div class="kpi"><div>Confiance</div><strong>${Math.round((est.confidence_score ?? 0) * 100)}%</strong></div>
      `;

      const labels = ['Entrées', 'TP1', 'TP2', 'TP3', 'Sorties'];
      const keys = ['entries', 'tp1', 'tp2', 'tp3', 'exits'];
      const simpleVals = keys.map(k => data.averages_simple[k] ?? 0);
      const weightedVals = keys.map(k => data.averages_weighted[k] ?? 0);
      const medianVals = keys.map(k => data.medians[k] ?? 0);

      if (chart) chart.destroy();
      chart = new Chart(document.getElementById('chart'), {
        type: 'bar',
        data: {
          labels,
          datasets: [
            { label: 'Moyenne simple', data: simpleVals },
            { label: 'Moyenne pondérée', data: weightedVals },
            { label: 'Médiane', data: medianVals, type: 'line' },
          ]
        },
        options: { responsive: true }
      });

      document.getElementById('rows').innerHTML = data.records.map(r => `
        <tr>
          <td>${r.id}</td>
          <td>${r.source}</td>
          <td>${r.kind}</td>
          <td>${r.weight}</td>
          <td>${r.entries.join(', ')}</td>
          <td>${r.tp1 ?? '-'}</td>
          <td>${r.tp2 ?? '-'}</td>
          <td>${r.tp3 ?? '-'}</td>
          <td>${r.exits.join(', ')}</td>
          <td><button class="danger" onclick="deleteRecord(${r.id})">Suppr.</button></td>
        </tr>
      `).join('');
    }

    document.getElementById('addForm').addEventListener('submit', async (e) => {
      e.preventDefault();
      const payload = {
        source: document.getElementById('source').value,
        kind: document.getElementById('kind').value,
        weight: parseFloat(document.getElementById('weight').value || '1'),
        entries: parseNums(document.getElementById('entries').value),
        tp1: document.getElementById('tp1').value ? parseFloat(document.getElementById('tp1').value) : null,
        tp2: document.getElementById('tp2').value ? parseFloat(document.getElementById('tp2').value) : null,
        tp3: document.getElementById('tp3').value ? parseFloat(document.getElementById('tp3').value) : null,
        exits: parseNums(document.getElementById('exits').value),
      };
      await fetch('/api/records', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
      e.target.reset();
      refresh();
    });

    async function deleteRecord(id) {
      await fetch(`/api/records/${id}`, { method: 'DELETE' });
      refresh();
    }

    async function uploadFile() {
      const input = document.getElementById('fileInput');
      if (!input.files.length) return;
      const fd = new FormData();
      fd.append('file', input.files[0]);
      const res = await fetch('/api/import', { method: 'POST', body: fd });
      const out = await res.json();
      if (!res.ok) alert(out.detail || 'Erreur import');
      refresh();
    }

    async function resetData() {
      await fetch('/api/clear', { method: 'POST' });
      refresh();
    }

    refresh();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


@app.get("/api/summary")
def api_summary() -> dict:
    return store.summary()


@app.post("/api/records")
def api_add_record(payload: RecordPayload) -> dict:
    rec_id = store.add_record(payload)
    return {"status": "ok", "id": rec_id, "source": payload.source}


@app.delete("/api/records/{record_id}")
def api_delete_record(record_id: int) -> dict:
    if not store.delete_record(record_id):
        raise HTTPException(status_code=404, detail="Enregistrement introuvable")
    return {"status": "deleted", "id": record_id}


@app.post("/api/import")
async def api_import(file: UploadFile = File(...)) -> dict:
    content = await file.read()
    name = (file.filename or "upload").lower()
    try:
        if name.endswith(".csv"):
            count = store.import_csv_bytes(content, file.filename or "upload.csv")
        elif name.endswith(".json"):
            count = store.import_json_bytes(content, file.filename or "upload.json")
        else:
            raise HTTPException(status_code=400, detail="Formats acceptés : .json ou .csv")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Import invalide : {exc}") from exc
    return {"status": "ok", "imported": count}


@app.post("/api/clear")
def api_clear() -> dict:
    store.clear()
    return {"status": "cleared"}


@app.get("/api/export.json")
def export_json() -> JSONResponse:
    return JSONResponse(content=store.summary())


@app.get("/api/export.csv")
def export_csv() -> Response:
    return Response(
        content=store.to_csv(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=summary_metrics.csv"},
    )