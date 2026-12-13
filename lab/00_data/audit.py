"""Auditoría visual en HTML del corpus limpio (Capa 1 — Siglo de Oro).

Lee data/processed/siglo_de_oro.jsonl y data/processed/dedup_log.json,
y genera un reporte autocontenido en lab/00_data/out/report.html.

Uso:
    uv run python lab/00_data/audit.py
"""

from __future__ import annotations

import html
import json
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JSONL_PATH = ROOT / "data" / "processed" / "siglo_de_oro.jsonl"
DEDUP_PATH = ROOT / "data" / "processed" / "dedup_log.json"
OUT_HTML = Path(__file__).resolve().parent / "out" / "report.html"

# Conjunto esperado de caracteres estándar en español clásico/moderno
STANDARD_CHARS = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "áéíóúüñÁÉÍÓÚÜÑàèìòùÀÈÌÒÙçÇ"
    "0123456789"
    " \n.,;:?!¿¡'\"«»—–-()[]{}…/ºª*"
)


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def fmt_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.2f} MB"


def build_report() -> None:
    if not JSONL_PATH.exists():
        raise SystemExit(
            f"No existe {JSONL_PATH}. Ejecutá primero: uv run python -m rocinante.data.clean"
        )

    docs = [json.loads(line) for line in JSONL_PATH.read_text(encoding="utf-8").splitlines() if line]
    dedup_log = json.loads(DEDUP_PATH.read_text(encoding="utf-8")) if DEDUP_PATH.exists() else []

    total_docs = len(docs)
    total_chars = 0
    total_bytes = 0
    total_words = 0

    by_genre: dict[str, dict] = defaultdict(lambda: {"docs": 0, "bytes": 0, "words": 0})
    by_source: dict[str, dict] = defaultdict(lambda: {"docs": 0, "bytes": 0, "words": 0})
    by_author: dict[str, dict] = defaultdict(lambda: {"docs": 0, "bytes": 0, "words": 0})
    char_counts: Counter[str] = Counter()

    flattened_plays: list[dict] = []
    short_docs: list[dict] = []
    samples: list[dict] = []
    sampled_keys: set[tuple[str, str]] = set()

    for d in docs:
        txt = d["text"]
        b = len(txt.encode("utf-8"))
        w = len(txt.split())
        c = len(txt)

        total_docs_inc = 1
        total_chars += c
        total_bytes += b
        total_words += w

        for bucket, key in (
            (by_genre, d["genre"]),
            (by_source, d["source"]),
            (by_author, d["author"]),
        ):
            bucket[key]["docs"] += total_docs_inc
            bucket[key]["bytes"] += b
            bucket[key]["words"] += w

        char_counts.update(txt)

        # Chequeo de salud en teatro: detectar obras "aplastadas" (sin saltos de verso)
        if d["genre"] == "teatro":
            non_empty = [len(ln) for ln in txt.split("\n") if ln and not ln.endswith(":")]
            if non_empty:
                med = statistics.median(non_empty)
                p90 = sorted(non_empty)[int(0.9 * (len(non_empty) - 1))]
                if med > 95 or p90 > 220:
                    flattened_plays.append(
                        {
                            "id": d["id"],
                            "author": d["author"],
                            "title": d["title"],
                            "median_line": round(med, 1),
                            "p90_line": p90,
                            "kb": round(b / 1024, 1),
                        }
                    )

        if c < 300 and d["genre"] != "poesia":
            short_docs.append({"id": d["id"], "title": d["title"], "chars": c})

        sk = (d["source"], d["genre"])
        if sk not in sampled_keys and c >= 400:
            sampled_keys.add(sk)
            samples.append(
                {
                    "id": d["id"],
                    "source": d["source"],
                    "genre": d["genre"],
                    "author": d["author"],
                    "title": d["title"],
                    "excerpt": txt[:2500],
                }
            )

    est_tokens = int(total_bytes / 3.8)
    unusual_chars = [
        (ch, cnt) for ch, cnt in char_counts.most_common() if ch not in STANDARD_CHARS
    ]

    # Helpers para tablas HTML
    def render_breakdown_rows(bucket: dict[str, dict], limit: int | None = None) -> str:
        items = sorted(bucket.items(), key=lambda kv: kv[1]["bytes"], reverse=True)
        if limit:
            items = items[:limit]
        max_b = max((v["bytes"] for _, v in items), default=1)
        rows = []
        for k, v in items:
            pct = 100.0 * v["bytes"] / max(1, total_bytes)
            bar_w = 100.0 * v["bytes"] / max(1, max_b)
            rows.append(
                f"<tr>"
                f"<td><strong>{html.escape(k)}</strong></td>"
                f"<td class='num'>{fmt_int(v['docs'])}</td>"
                f"<td class='num'>{fmt_mb(v['bytes'])}</td>"
                f"<td class='num'>{fmt_int(v['words'])}</td>"
                f"<td class='num'>{pct:.1f}%</td>"
                f"<td class='bar-cell'><div class='bar' style='width:{bar_w:.1f}%'></div></td>"
                f"</tr>"
            )
        return "\n".join(rows)

    char_rows = []
    for ch, cnt in char_counts.most_common():
        cp = f"U+{ord(ch):04X}"
        name = unicodedata.name(ch, "UNKNOWN")
        cat = unicodedata.category(ch)
        is_unusual = ch not in STANDARD_CHARS
        display = repr(ch) if ch in ("\n", "\t", " ") or cat.startswith("C") else ch
        cls = "unusual" if is_unusual else "standard"
        badge = "<span class='tag warn'>raro</span>" if is_unusual else "<span class='tag ok'>std</span>"
        char_rows.append(
            f"<tr class='char-row {cls}' data-search='{html.escape((display + ' ' + cp + ' ' + name).lower())}'>"
            f"<td class='glyph'>{html.escape(display)}</td>"
            f"<td><code>{cp}</code></td>"
            f"<td>{html.escape(name)}</td>"
            f"<td><code>{cat}</code></td>"
            f"<td class='num'>{fmt_int(cnt)}</td>"
            f"<td>{badge}</td>"
            f"</tr>"
        )

    flattened_rows = "\n".join(
        f"<tr><td><code>{html.escape(p['id'])}</code></td>"
        f"<td>{html.escape(p['author'])}</td>"
        f"<td>{html.escape(p['title'])}</td>"
        f"<td class='num'>{p['median_line']}</td>"
        f"<td class='num'>{p['p90_line']}</td>"
        f"<td class='num'>{p['kb']} KB</td></tr>"
        for p in sorted(flattened_plays, key=lambda x: x["p90_line"], reverse=True)[:40]
    )

    dedup_rows = "\n".join(
        f"<tr><td><code>{html.escape(r['dropped_id'])}</code></td>"
        f"<td>{html.escape(r['dropped_title'])}</td>"
        f"<td><code>{html.escape(r['matched_id'])}</code></td>"
        f"<td>{html.escape(r['reason'])}</td>"
        f"<td class='num'>{r['similarity']}</td></tr>"
        for r in dedup_log[:80]
    )

    sample_tabs = []
    sample_panels = []
    for idx, s in enumerate(samples):
        active = "active" if idx == 0 else ""
        label = f"{s['source']} · {s['genre']}"
        sample_tabs.append(
            f"<button class='tab-btn {active}' onclick='showSample({idx})'>{html.escape(label)}</button>"
        )
        sample_panels.append(
            f"<div class='sample-panel {active}' id='sample-{idx}'>"
            f"<div class='sample-meta'><strong>{html.escape(s['title'])}</strong> — "
            f"{html.escape(s['author'])} <code>{html.escape(s['id'])}</code></div>"
            f"<pre>{html.escape(s['excerpt'])}</pre>"
            f"</div>"
        )

    page = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Rocinante LM — Auditoría del Corpus (Capa 1)</title>
<style>
  :root {{
    --bg: #0f1117; --card: #171a23; --border: #272c3a;
    --text: #e6e8ef; --muted: #9aa2b6; --accent: #f59e0b;
    --ok: #22c55e; --warn: #ef4444;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px; background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ margin: 0 0 4px; font-size: 1.8rem; }}
  h2 {{ margin: 32px 0 12px; font-size: 1.25rem; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .subtitle {{ color: var(--muted); margin-bottom: 24px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }}
  .card .label {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .val {{ font-size: 1.45rem; font-weight: 700; margin-top: 4px; color: var(--accent); }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.8rem; text-transform: uppercase; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .bar-cell {{ width: 140px; }}
  .bar {{ height: 10px; background: linear-gradient(90deg, #f59e0b, #fbbf24); border-radius: 4px; }}
  .glyph {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 1.05rem; text-align: center; background: #10131a; border-radius: 4px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.84rem; color: #cbd5e1; }}
  .tag {{ font-size: 0.72rem; padding: 2px 7px; border-radius: 999px; font-weight: 600; }}
  .tag.ok {{ background: rgba(34,197,94,0.15); color: #4ade80; }}
  .tag.warn {{ background: rgba(239,68,68,0.18); color: #f87171; }}
  .controls {{ display: flex; gap: 10px; align-items: center; margin-bottom: 12px; flex-wrap: wrap; }}
  input[type=text] {{
    background: #10131a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 12px; width: 280px;
  }}
  button {{
    background: #232838; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 12px; cursor: pointer; font-size: 0.85rem;
  }}
  button:hover, button.active {{ background: var(--accent); color: #111; border-color: var(--accent); font-weight: 600; }}
  .scroll-table {{ max-height: 420px; overflow-y: auto; }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }}
  .sample-panel {{ display: none; }}
  .sample-panel.active {{ display: block; }}
  .sample-meta {{ margin-bottom: 8px; color: var(--muted); }}
  pre {{
    background: #0b0d12; border: 1px solid var(--border); border-radius: 8px;
    padding: 16px; white-space: pre-wrap; max-height: 460px; overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.88rem; line-height: 1.55;
  }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Rocinante LM — Auditoría del Corpus (Capa 1: Siglo de Oro)</h1>
  <div class="subtitle">Generado automáticamente desde <code>data/processed/siglo_de_oro.jsonl</code></div>

  <div class="cards">
    <div class="card"><div class="label">Documentos únicos</div><div class="val">{fmt_int(total_docs)}</div></div>
    <div class="card"><div class="label">Tamaño UTF-8</div><div class="val">{fmt_mb(total_bytes)}</div></div>
    <div class="card"><div class="label">Palabras</div><div class="val">{fmt_int(total_words)}</div></div>
    <div class="card"><div class="label">Tokens est. (~3.8 B/tok)</div><div class="val">~{est_tokens / 1e6:.1f}M</div></div>
    <div class="card"><div class="label">Caracteres únicos</div><div class="val">{len(char_counts)} <span style="font-size:0.85rem;color:var(--muted)">({len(unusual_chars)} raros)</span></div></div>
    <div class="card"><div class="label">Duplicados filtrados</div><div class="val">{fmt_int(len(dedup_log))}</div></div>
  </div>

  <h2>1. Distribución por género y fuente</h2>
  <div class="grid-2">
    <div class="panel">
      <h3 style="margin-top:0">Por género</h3>
      <table>
        <thead><tr><th>Género</th><th class="num">Obras</th><th class="num">Tamaño</th><th class="num">Palabras</th><th class="num">%</th><th></th></tr></thead>
        <tbody>{render_breakdown_rows(by_genre)}</tbody>
      </table>
    </div>
    <div class="panel">
      <h3 style="margin-top:0">Por fuente</h3>
      <table>
        <thead><tr><th>Fuente</th><th class="num">Obras</th><th class="num">Tamaño</th><th class="num">Palabras</th><th class="num">%</th><th></th></tr></thead>
        <tbody>{render_breakdown_rows(by_source)}</tbody>
      </table>
    </div>
  </div>

  <h2>2. Top 20 autores por volumen</h2>
  <div class="panel">
    <table>
      <thead><tr><th>Autor</th><th class="num">Obras</th><th class="num">Tamaño</th><th class="num">Palabras</th><th class="num">%</th><th></th></tr></thead>
      <tbody>{render_breakdown_rows(by_author, limit=20)}</tbody>
    </table>
  </div>

  <h2>3. Inventario Unicode ({len(char_counts)} caracteres únicos · {len(unusual_chars)} fuera del set estándar)</h2>
  <div class="panel">
    <div class="controls">
      <input type="text" id="charSearch" placeholder="Filtrar por carácter, U+XXXX o nombre..." oninput="filterChars()">
      <button id="btnAll" class="active" onclick="setMode('all')">Todos ({len(char_counts)})</button>
      <button id="btnUnusual" onclick="setMode('unusual')">Solo raros ({len(unusual_chars)})</button>
    </div>
    <div class="scroll-table">
      <table>
        <thead><tr><th>Glifo</th><th>Codepoint</th><th>Nombre Unicode</th><th>Cat.</th><th class="num">Frecuencia</th><th>Estado</th></tr></thead>
        <tbody id="charBody">{''.join(char_rows)}</tbody>
      </table>
    </div>
  </div>

  <h2>4. Salud del teatro: obras con líneas muy largas / posibles versos aplastados ({len(flattened_plays)})</h2>
  <div class="panel">
    {"<p style='color:var(--ok)'>No se detectaron obras de teatro aplastadas.</p>" if not flattened_plays else f'''
    <div class="scroll-table">
      <table>
        <thead><tr><th>ID</th><th>Autor</th><th>Título</th><th class="num">Mediana línea</th><th class="num">P90 línea</th><th class="num">Tamaño</th></tr></thead>
        <tbody>{flattened_rows}</tbody>
      </table>
    </div>'''}
  </div>

  <h2>5. Registro de deduplicación ({len(dedup_log)} descartados; mostrando primeros 80)</h2>
  <div class="panel">
    <div class="scroll-table">
      <table>
        <thead><tr><th>Descartado</th><th>Título</th><th>Coincide con (conservado)</th><th>Motivo</th><th class="num">Sim.</th></tr></thead>
        <tbody>{dedup_rows}</tbody>
      </table>
    </div>
  </div>

  <h2>6. Muestras reales por fuente y género</h2>
  <div class="panel">
    <div class="tabs">{''.join(sample_tabs)}</div>
    {''.join(sample_panels)}
  </div>
</div>

<script>
let charMode = 'all';
function setMode(m) {{
  charMode = m;
  document.getElementById('btnAll').classList.toggle('active', m === 'all');
  document.getElementById('btnUnusual').classList.toggle('active', m === 'unusual');
  filterChars();
}}
function filterChars() {{
  const q = document.getElementById('charSearch').value.toLowerCase().trim();
  for (const row of document.querySelectorAll('.char-row')) {{
    const modeOk = (charMode === 'all') || row.classList.contains('unusual');
    const qOk = !q || row.dataset.search.includes(q);
    row.style.display = (modeOk && qOk) ? '' : 'none';
  }}
}}
function showSample(idx) {{
  document.querySelectorAll('.sample-panel').forEach((p, i) => p.classList.toggle('active', i === idx));
  document.querySelectorAll('.tab-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
}}
</script>
</body>
</html>
"""

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(page, encoding="utf-8")
    print(f"Reporte HTML generado en: {OUT_HTML.relative_to(ROOT)}")
    print(
        f"  Docs: {total_docs} | Tamaño: {fmt_mb(total_bytes)} | Palabras: {total_words:,} | "
        f"Tokens est: ~{est_tokens/1e6:.1f}M"
    )
    print(
        f"  Unicode únicos: {len(char_counts)} ({len(unusual_chars)} raros) | "
        f"Teatro aplastado: {len(flattened_plays)} | Duplicados: {len(dedup_log)}"
    )
    if unusual_chars:
        top_rare = ", ".join(f"{c!r}({n})" for c, n in unusual_chars[:15])
        print(f"  Top caracteres raros: {top_rare}")


if __name__ == "__main__":
    build_report()
