"""Visor interactivo en HTML para el tokenizador BPE del laboratorio.

Entrena el Tokenizer de lab/01_tokenizer/tokenizer.py sobre
data/samples/siglo_de_oro_sample.txt (o carga un JSON existente) y genera
un reporte autocontenido en lab/01_tokenizer/out/tokens.html.

Uso:
    uv run python lab/01_tokenizer/visualize.py
    uv run python lab/01_tokenizer/visualize.py --vocab-size 1024
    uv run python lab/01_tokenizer/visualize.py --model lab/01_tokenizer/out/tokenizer.json
"""

from __future__ import annotations

import argparse
import html
import json
import time
from collections import Counter
from pathlib import Path

from rocinante_bpe import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_PATH = ROOT / "data" / "samples" / "siglo_de_oro_sample.txt"
OUT_DIR = Path(__file__).resolve().parent / "out"
OUT_HTML = OUT_DIR / "tokens.html"
OUT_MODEL = OUT_DIR / "tokenizer.json"

SPECIAL_TOKENS = ("<|endoftext|>",)

# Paleta de 8 colores suaves sobre fondo oscuro para alternar tokens adyacentes
TOKEN_COLORS = [
    ("rgba(59, 130, 246, 0.24)", "rgba(96, 165, 250, 0.45)"),  # azul
    ("rgba(16, 185, 129, 0.24)", "rgba(52, 211, 153, 0.45)"),  # verde
    ("rgba(245, 158, 11, 0.24)", "rgba(251, 191, 36, 0.45)"),  # ámbar
    ("rgba(168, 85, 247, 0.24)", "rgba(192, 132, 252, 0.45)"),  # violeta
    ("rgba(236, 72, 153, 0.24)", "rgba(244, 114, 182, 0.45)"),  # rosa
    ("rgba(6, 182, 212, 0.24)", "rgba(34, 211, 238, 0.45)"),  # cian
    ("rgba(239, 68, 68, 0.22)", "rgba(248, 113, 113, 0.45)"),  # coral
    ("rgba(132, 204, 22, 0.22)", "rgba(163, 230, 53, 0.45)"),  # lima
]


def fmt_int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def fmt_bytes_repr(b: bytes) -> str:
    return repr(b.decode("utf-8", errors="replace"))


def render_visible_ws(text: str) -> str:
    """Escapa HTML y marca espacios/saltos de línea con spans controlables por CSS."""
    parts: list[str] = []
    for ch in text:
        if ch == " ":
            parts.append("<span class='ws-space' data-ws='·'> </span>")
        elif ch == "\n":
            parts.append("<span class='ws-nl'>↵</span>\n")
        elif ch == "\t":
            parts.append("<span class='ws-space' data-ws='→'>\t</span>")
        else:
            parts.append(html.escape(ch))
    return "".join(parts)


def build_sample_texts(
    corpus: str, special_tokens: dict[str, int]
) -> list[tuple[str, str, str, set[str] | None]]:
    """Devuelve lista de (titulo, descripcion, texto, allowed_special)."""
    lines = corpus.splitlines()
    quijote_prosa = "\n".join(lines[:5]).strip()
    quijote_dialogo = "\n".join(lines[16:39]).strip()
    calderon_verso = "\n".join(lines[384:424]).strip()

    has_bos = "<|bos|>" in special_tokens
    eot = (
        "<|endoftext|>"
        if "<|endoftext|>" in special_tokens
        else next(iter(special_tokens), "")
    )
    bos = "<|bos|>" if has_bos else ""
    dos_obras = (
        f"{bos}En un lugar de la Mancha, de cuyo nombre no quiero acordarme, "
        f"no ha mucho tiempo que vivía un hidalgo.{eot}\n"
        f"{bos}¿Y teniendo yo más alma,\ntengo menos libertad?{eot}"
    )
    special_desc_tokens = (
        ", ".join(special_tokens.keys()) if special_tokens else "ninguno"
    )

    fuera_de_dominio = (
        "Prueba fuera de dominio (Byte-Level fallback sin <UNK>):\n"
        "def encode(text: str) -> list[int]:  # Python 3.12 · Año 1605\n"
        "    return [256, 1024, 999999]  # 🚀 café ñandú 日本語 — ¡hola!\n"
    )

    return [
        (
            "El Quijote (prosa)",
            "Primeros párrafos del sample — prosa narrativa del Siglo de Oro.",
            quijote_prosa,
            None,
        ),
        (
            "El Quijote (diálogo y signos)",
            "Rayas de diálogo (—), signos de apertura (¿¡), comillas latinas («») y tildes.",
            quijote_dialogo,
            None,
        ),
        (
            "La vida es sueño (verso)",
            "Monólogo de Segismundo — versos cortos con saltos de línea frecuentes.",
            calderon_verso,
            None,
        ),
        (
            "Tokens especiales",
            f"Dos fragmentos separados por {special_desc_tokens} (IDs reservados).",
            dos_obras,
            set(special_tokens.keys()) if special_tokens else None,
        ),
        (
            "Fuera de dominio (OOD)",
            "Código Python, números largos (split de hasta 3 dígitos), emojis y japonés.",
            fuera_de_dominio,
            None,
        ),
    ]


def build_html(
    tok,
    corpus: str,
    train_seconds: float | None,
    source_label: str,
) -> str:
    # Mapeo inverso de merges: idx -> (p0, p1)
    parents_by_idx: dict[int, tuple[int, int]] = {
        idx: pair for pair, idx in tok.merges.items()
    }

    corpus_bytes = len(corpus.encode("utf-8"))
    corpus_chars = len(corpus)
    corpus_ids = tok.encode(corpus)
    total_tokens_corpus = len(corpus_ids)
    bytes_per_tok = corpus_bytes / max(1, total_tokens_corpus)
    chars_per_tok = corpus_chars / max(1, total_tokens_corpus)
    pct_size = 100.0 * total_tokens_corpus / max(1, corpus_bytes)

    vocab_base = 256
    vocab_merges = len(tok.merges)
    vocab_special = len(tok.special_tokens)
    vocab_total = vocab_base + vocab_merges + vocab_special

    # 1. Renderizar muestras interactivas
    special_tokens = tok.special_tokens
    samples = build_sample_texts(corpus, special_tokens)
    sample_tabs: list[str] = []
    sample_panels: list[str] = []

    for s_idx, (title, desc, text, allowed_special) in enumerate(samples):
        active = "active" if s_idx == 0 else ""
        ids = tok.encode(text, allowed_special=allowed_special)
        n_bytes = len(text.encode("utf-8"))
        n_chars = len(text)
        n_toks = len(ids)
        bpt = n_bytes / max(1, n_toks)

        spans: list[str] = []
        for pos, tid in enumerate(ids):
            is_special = tid in tok.inverse_special_tokens
            if is_special:
                tok_str = tok.inverse_special_tokens[tid]
                raw_bytes = tok_str.encode("utf-8")
                tooltip = (
                    f"ID: {tid} (ESPECIAL) | texto: {tok_str!r} | {len(raw_bytes)} B"
                )
                spans.append(
                    f"<span class='tok tok-special' title='{html.escape(tooltip)}'>"
                    f"{html.escape(tok_str)}"
                    f"<sub class='tok-id'>{tid}</sub>"
                    f"</span>"
                )
            else:
                raw_bytes = tok.vocab[tid]
                tok_str = raw_bytes.decode("utf-8", errors="replace")
                bg, border = TOKEN_COLORS[pos % len(TOKEN_COLORS)]
                origin = ""
                if tid in parents_by_idx:
                    p0, p1 = parents_by_idx[tid]
                    origin = (
                        f" | merge: {fmt_bytes_repr(tok.vocab[p0])} + "
                        f"{fmt_bytes_repr(tok.vocab[p1])} ({p0}, {p1})"
                    )
                else:
                    origin = " | byte base UTF-8"
                tooltip = (
                    f"ID: {tid} | texto: {tok_str!r} | "
                    f"bytes ({len(raw_bytes)}): {list(raw_bytes)}{origin}"
                )
                spans.append(
                    f"<span class='tok' style='background:{bg};border-color:{border}' "
                    f"title='{html.escape(tooltip)}'>"
                    f"{render_visible_ws(tok_str)}"
                    f"<sub class='tok-id'>{tid}</sub>"
                    f"</span>"
                )

        sample_tabs.append(
            f"<button class='tab-btn {active}' onclick='showSample({s_idx})'>"
            f"{html.escape(title)}</button>"
        )
        sample_panels.append(
            f"<div class='sample-panel {active}' id='sample-{s_idx}'>"
            f"<div class='sample-meta'>"
            f"<span>{html.escape(desc)}</span>"
            f"<span class='sample-stats'>"
            f"<strong>{fmt_int(n_toks)}</strong> tokens · "
            f"{fmt_int(n_bytes)} B · {fmt_int(n_chars)} chars · "
            f"<strong>{bpt:.2f} B/tok</strong>"
            f"</span>"
            f"</div>"
            f"<div class='token-box'>{''.join(spans)}</div>"
            f"</div>"
        )

    # 2. Merges ordenados (se renderizan dinámicamente en JS para escalar a 16k+ sin pesar el DOM)
    merges_sorted = sorted(tok.merges.items(), key=lambda kv: kv[1])
    total_merges = len(merges_sorted)

    # 3. Distribución de largo de tokens aprendidos + Top 20 más largos
    len_dist: Counter[int] = Counter(
        len(b) for idx, b in tok.vocab.items() if idx >= 256
    )
    max_len_cnt = max(len_dist.values(), default=1)
    len_rows: list[str] = []
    for byte_len in sorted(len_dist):
        cnt = len_dist[byte_len]
        pct = 100.0 * cnt / max(1, vocab_merges)
        bar_w = 100.0 * cnt / max(1, max_len_cnt)
        len_rows.append(
            f"<tr>"
            f"<td><strong>{byte_len} bytes</strong></td>"
            f"<td class='num'>{fmt_int(cnt)}</td>"
            f"<td class='num'>{pct:.1f}%</td>"
            f"<td class='bar-cell'><div class='bar' style='width:{bar_w:.1f}%'></div></td>"
            f"</tr>"
        )

    longest_tokens = sorted(
        ((idx, b) for idx, b in tok.vocab.items() if idx >= 256),
        key=lambda kv: (len(kv[1]), kv[0]),
        reverse=True,
    )[:20]
    longest_rows = "\n".join(
        f"<tr>"
        f"<td class='num'><code>{idx}</code></td>"
        f"<td><code>{html.escape(fmt_bytes_repr(b))}</code></td>"
        f"<td class='num'>{len(b)} B</td>"
        f"</tr>"
        for idx, b in longest_tokens
    )

    train_time_val = (
        f"{train_seconds:.2f} s" if train_seconds is not None else "cargado JSON"
    )

    # Datos embebidos para el playground BPE interactivo 100% client-side en JS
    js_payload = json.dumps(
        {
            "pattern": tok.pattern,
            "special_tokens": tok.special_tokens,
            "merges": [[p0, p1, idx] for (p0, p1), idx in merges_sorted],
            "colors": TOKEN_COLORS,
            "presets": [
                {
                    "title": title,
                    "text": text,
                    "allowSpecial": allowed_special is not None,
                }
                for title, _, text, allowed_special in samples
            ],
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    preset_buttons = "".join(
        f"<button type='button' class='preset-btn' onclick='loadPreset({i})'>"
        f"{html.escape(title)}</button>"
        for i, (title, _, _, _) in enumerate(samples)
    )

    special_label_html = (
        ", ".join(f"<code>{html.escape(k)}</code>" for k in special_tokens)
        if special_tokens
        else "ninguno"
    )
    default_pg_text = "En un lugar de la Mancha, ¿cómo vivía un hidalgo? —dijo—" + (
        next(iter(special_tokens), "")
    )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<title>Rocinante LM — Visor de Tokens BPE</title>
<style>
  :root {{
    --bg: #0f1117; --card: #171a23; --border: #272c3a;
    --text: #e6e8ef; --muted: #9aa2b6; --accent: #f59e0b;
    --ok: #22c55e; --special-bg: rgba(245, 158, 11, 0.25);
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
  .card .label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .card .val {{ font-size: 1.4rem; font-weight: 700; margin-top: 4px; color: var(--accent); }}
  .card .sub {{ font-size: 0.8rem; color: var(--muted); font-weight: 400; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; overflow-x: auto; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.85rem; color: #cbd5e1; }}
  .controls {{ display: flex; gap: 10px; align-items: center; margin-bottom: 12px; flex-wrap: wrap; }}
  .tabs {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }}
  input[type=text] {{
    background: #10131a; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 12px; width: 300px;
  }}
  button {{
    background: #232838; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 12px; cursor: pointer; font-size: 0.85rem;
  }}
  button:hover, button.active {{ background: var(--accent); color: #111; border-color: var(--accent); font-weight: 600; }}
  .sample-panel {{ display: none; }}
  .sample-panel.active {{ display: block; }}
  .sample-meta {{
    display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    margin-bottom: 10px; color: var(--muted); font-size: 0.9rem;
  }}
  .sample-stats strong {{ color: var(--text); }}
  .token-box {{
    background: #0b0d12; border: 1px solid var(--border); border-radius: 8px;
    padding: 16px; white-space: pre-wrap; word-break: break-word;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.95rem; line-height: 2.05;
    max-height: 520px; overflow-y: auto;
  }}
  .tok {{
    display: inline; padding: 2px 3px; margin: 0 1px;
    border-radius: 4px; border: 1px solid transparent;
    cursor: default; transition: filter 0.12s;
  }}
  .tok:hover {{ filter: brightness(1.35); outline: 1px solid #fff; }}
  .tok-special {{
    background: var(--special-bg); border: 1px dashed var(--accent);
    color: #fde68a; font-weight: 600;
  }}
  .tok-id {{
    display: none; font-size: 0.68rem; color: #cbd5e1;
    margin-left: 3px; opacity: 0.85; user-select: none;
  }}
  body.show-ids .tok-id {{ display: inline; }}
  .ws-nl {{ display: none; color: var(--accent); opacity: 0.75; user-select: none; }}
  body.show-ws .ws-nl {{ display: inline; }}
  body.show-ws .ws-space {{
    position: relative; color: transparent;
  }}
  body.show-ws .ws-space::after {{
    content: attr(data-ws); position: absolute; left: 0; top: 0;
    color: rgba(245, 158, 11, 0.75);
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .bar-cell {{ width: 150px; }}
  .bar {{ height: 10px; background: linear-gradient(90deg, #f59e0b, #fbbf24); border-radius: 4px; }}
  .scroll-table {{ max-height: 440px; overflow-y: auto; }}
  .plus {{ color: var(--accent); font-weight: 700; margin: 0 4px; }}
  .muted {{ color: var(--muted); font-size: 0.8rem; }}
  .pattern-box {{
    background: #0b0d12; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 14px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.84rem; color: #cbd5e1; overflow-x: auto; margin-top: 8px;
  }}
  textarea.pg-input {{
    width: 100%; min-height: 110px; resize: vertical;
    background: #0b0d12; color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 12px 14px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 0.92rem; line-height: 1.5; margin-bottom: 10px;
  }}
  textarea.pg-input:focus {{ outline: none; border-color: var(--accent); }}
  .pg-meta {{
    display: flex; justify-content: space-between; align-items: center;
    gap: 12px; flex-wrap: wrap; margin-bottom: 10px; font-size: 0.88rem; color: var(--muted);
  }}
  .pg-meta strong {{ color: var(--text); }}
  .pg-badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 600;
  }}
  .pg-badge.ok {{ background: rgba(34, 197, 94, 0.16); color: #4ade80; }}
  .pg-badge.err {{ background: rgba(239, 68, 68, 0.18); color: #f87171; }}
  .pg-ids {{
    margin-top: 10px; background: #0b0d12; border: 1px solid var(--border);
    border-radius: 8px; padding: 10px 12px; max-height: 120px; overflow-y: auto;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.8rem;
    color: var(--muted); word-break: break-word;
  }}
  label.chk {{
    display: inline-flex; align-items: center; gap: 6px; font-size: 0.85rem;
    color: var(--text); cursor: pointer; user-select: none;
  }}
  .preset-btn {{ font-size: 0.8rem; padding: 5px 10px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Rocinante LM — Visor de Tokens BPE (Lab 01)</h1>
  <div class="subtitle">
    Fuente: <code>{html.escape(source_label)}</code> ·
    Pasá el mouse sobre cualquier token para ver su ID, bytes UTF-8 y qué par lo originó.
  </div>

  <div class="cards">
    <div class="card">
      <div class="label">Vocabulario total</div>
      <div class="val">{fmt_int(vocab_total)} <span class="sub">(256 + {fmt_int(vocab_merges)} + {vocab_special})</span></div>
    </div>
    <div class="card">
      <div class="label">Compresión (sample)</div>
      <div class="val">{bytes_per_tok:.2f}x <span class="sub">({pct_size:.1f}% del original)</span></div>
    </div>
    <div class="card">
      <div class="label">Chars / Token</div>
      <div class="val">{chars_per_tok:.2f}</div>
    </div>
    <div class="card">
      <div class="label">Sample tokenizado</div>
      <div class="val">{fmt_int(total_tokens_corpus)} <span class="sub">de {fmt_int(corpus_bytes)} B</span></div>
    </div>
    <div class="card">
      <div class="label">Tiempo de train</div>
      <div class="val">{train_time_val}</div>
    </div>
  </div>

  <h2>1. Playground en vivo (escribí o pegá cualquier texto)</h2>
  <div class="panel">
    <div class="controls">
      <span class="muted">Cargar ejemplo:</span>
      {preset_buttons}
      <button type="button" class="preset-btn" onclick="clearPlayground()">Limpiar</button>
      <div style="flex:1"></div>
      <label class="chk">
        <input type="checkbox" id="pgSpecial" checked onchange="runPlayground()">
        Tokens especiales ({special_label_html})
      </label>
      <button type="button" id="btnIds" onclick="toggleIds()">Mostrar IDs</button>
      <button type="button" id="btnWs" onclick="toggleWs()">Espacios visibles (· / ↵)</button>
    </div>
    <textarea
      id="pgInput"
      class="pg-input"
      placeholder="Escribí acá tu texto (ej: En un lugar de la Mancha, ¿cómo vivía? —dijo— <|endoftext|>)..."
      oninput="runPlayground()"
    >{html.escape(default_pg_text)}</textarea>
    <div class="pg-meta">
      <span id="pgStats"></span>
      <span id="pgRoundtrip"></span>
    </div>
    <div id="pgTokens" class="token-box"></div>
    <div id="pgIds" class="pg-ids"></div>
    <div class="pattern-box"><strong>Regex:</strong> {html.escape(tok.pattern)}</div>
  </div>

  <h2>2. Ejemplos pre-renderizados del corpus</h2>
  <div class="panel">
    <div class="controls">
      <div class="tabs" style="margin-bottom:0">{"".join(sample_tabs)}</div>
    </div>
    {"".join(sample_panels)}
  </div>

  <h2>3. Merges aprendidos ({fmt_int(total_merges)} fusiones)</h2>
  <div class="panel">
    <div class="controls">
      <input type="text" id="mergeSearch" placeholder="Buscar por token, ID o padre..." oninput="filterMerges()">
      <button id="mFirst" class="active" onclick="setMergeMode('first100')">Primeros 100</button>
      <button id="mLast" onclick="setMergeMode('last100')">Últimos 100</button>
      <button id="mNonAscii" onclick="setMergeMode('nonascii')">Tildes / UTF-8 multibyte</button>
      <span id="mergeCountInfo" class="muted" style="margin-left:auto"></span>
    </div>
    <div class="scroll-table">
      <table>
        <thead>
          <tr><th class="num">ID</th><th>Token</th><th>Fusión (p0 + p1)</th><th class="num">Largo</th><th>Bytes UTF-8</th></tr>
        </thead>
        <tbody id="mergeBody"></tbody>
      </table>
    </div>
  </div>

  <h2>4. Anatomía del vocabulario aprendido</h2>
  <div class="grid-2">
    <div class="panel">
      <h3 style="margin-top:0">Distribución por largo (en bytes)</h3>
      <table>
        <thead><tr><th>Largo</th><th class="num">Tokens</th><th class="num">%</th><th></th></tr></thead>
        <tbody>{"".join(len_rows)}</tbody>
      </table>
    </div>
    <div class="panel">
      <h3 style="margin-top:0">Top 20 tokens más largos</h3>
      <div class="scroll-table">
        <table>
          <thead><tr><th class="num">ID</th><th>Token</th><th class="num">Largo</th></tr></thead>
          <tbody>{longest_rows}</tbody>
        </table>
      </div>
    </div>
  </div>
</div>

<script>
const TOKENIZER_DATA = {js_payload};

// Reconstruir vocab (ID -> Uint8Array), mergesMap y parents en JS
const UTF8_ENC = new TextEncoder();
const UTF8_DEC = new TextDecoder('utf-8', {{ fatal: false }});

const VOCAB = new Map();
for (let i = 0; i < 256; i++) {{
  VOCAB.set(i, new Uint8Array([i]));
}}
const MERGES = new Map();
const PARENTS = new Map();
for (const [p0, p1, idx] of TOKENIZER_DATA.merges) {{
  MERGES.set(`${{p0}},${{p1}}`, idx);
  PARENTS.set(idx, [p0, p1]);
  const b0 = VOCAB.get(p0);
  const b1 = VOCAB.get(p1);
  const merged = new Uint8Array(b0.length + b1.length);
  merged.set(b0, 0);
  merged.set(b1, b0.length);
  VOCAB.set(idx, merged);
}}

const SPECIAL_TOKENS = TOKENIZER_DATA.special_tokens;
const INV_SPECIAL = new Map();
for (const [tokStr, tid] of Object.entries(SPECIAL_TOKENS)) {{
  INV_SPECIAL.set(tid, tokStr);
}}

let PRE_REGEX;
try {{
  PRE_REGEX = new RegExp(TOKENIZER_DATA.pattern, 'gu');
}} catch (e) {{
  PRE_REGEX = /[\\s\\S]+/gu;
}}

function escapeRegex(s) {{
  return s.replace(/[.*+?^${{}}()|[\\]\\\\]/g, '\\\\$&');
}}

function mergePair(ids, a, b, newIdx) {{
  const out = [];
  const last = ids.length - 1;
  let i = 0;
  while (i < last) {{
    if (ids[i] === a && ids[i + 1] === b) {{
      out.push(newIdx);
      i += 2;
    }} else {{
      out.push(ids[i]);
      i += 1;
    }}
  }}
  if (i === last) out.push(ids[i]);
  return out;
}}

function encodeChunk(chunk) {{
  let ids = Array.from(UTF8_ENC.encode(chunk));
  while (ids.length >= 2) {{
    let bestRank = Infinity;
    let bestA = -1;
    let bestB = -1;
    for (let i = 0; i < ids.length - 1; i++) {{
      const a = ids[i];
      const b = ids[i + 1];
      const rank = MERGES.get(`${{a}},${{b}}`);
      if (rank !== undefined && rank < bestRank) {{
        bestRank = rank;
        bestA = a;
        bestB = b;
      }}
    }}
    if (bestRank === Infinity) break;
    ids = mergePair(ids, bestA, bestB, bestRank);
  }}
  return ids;
}}

function encodeOrdinary(text) {{
  if (!text) return [];
  const chunks = text.match(PRE_REGEX) || [];
  const out = [];
  for (const ch of chunks) {{
    const partIds = encodeChunk(ch);
    for (const id of partIds) out.push(id);
  }}
  return out;
}}

function encodeText(text, allowSpecial) {{
  const specialKeys = allowSpecial ? Object.keys(SPECIAL_TOKENS) : [];
  if (specialKeys.length === 0) return encodeOrdinary(text);
  const splitRe = new RegExp('(' + specialKeys.map(escapeRegex).join('|') + ')', 'g');
  const parts = text.split(splitRe);
  const out = [];
  for (const part of parts) {{
    if (!part) continue;
    if (Object.prototype.hasOwnProperty.call(SPECIAL_TOKENS, part)) {{
      out.push(SPECIAL_TOKENS[part]);
    }} else {{
      const partIds = encodeOrdinary(part);
      for (const id of partIds) out.push(id);
    }}
  }}
  return out;
}}

function decodeIds(ids) {{
  const chunks = [];
  let totalLen = 0;
  for (const tid of ids) {{
    const b = VOCAB.has(tid) ? VOCAB.get(tid) : UTF8_ENC.encode(INV_SPECIAL.get(tid) || '');
    chunks.push(b);
    totalLen += b.length;
  }}
  const all = new Uint8Array(totalLen);
  let offset = 0;
  for (const b of chunks) {{
    all.set(b, offset);
    offset += b.length;
  }}
  return UTF8_DEC.decode(all);
}}

function escHtml(s) {{
  return s
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}}

function renderVisibleWsJs(s) {{
  let out = '';
  for (const ch of s) {{
    if (ch === ' ') out += "<span class='ws-space' data-ws='·'> </span>";
    else if (ch === '\\n') out += "<span class='ws-nl'>↵</span>\\n";
    else if (ch === '\\t') out += "<span class='ws-space' data-ws='→'>\\t</span>";
    else out += escHtml(ch);
  }}
  return out;
}}

function bytesToRepr(u8) {{
  return JSON.stringify(UTF8_DEC.decode(u8));
}}

function runPlayground() {{
  const text = document.getElementById('pgInput').value;
  const allowSpecial = document.getElementById('pgSpecial').checked;
  const ids = encodeText(text, allowSpecial);
  const decoded = decodeIds(ids);
  const nBytes = UTF8_ENC.encode(text).length;
  const nChars = Array.from(text).length;
  const nToks = ids.length;
  const bpt = nToks > 0 ? (nBytes / nToks).toFixed(2) : '0.00';

  document.getElementById('pgStats').innerHTML =
    `<strong>${{nToks}}</strong> tokens · ${{nBytes}} B · ${{nChars}} chars · <strong>${{bpt}} B/tok</strong>`;

  const ok = decoded === text;
  document.getElementById('pgRoundtrip').innerHTML = ok
    ? `<span class="pg-badge ok">Round-trip ✓</span>`
    : `<span class="pg-badge err">Round-trip ✗</span>`;

  const colors = TOKENIZER_DATA.colors;
  const spans = [];
  for (let pos = 0; pos < ids.length; pos++) {{
    const tid = ids[pos];
    if (INV_SPECIAL.has(tid)) {{
      const tokStr = INV_SPECIAL.get(tid);
      const tip = `ID: ${{tid}} (ESPECIAL) | texto: ${{JSON.stringify(tokStr)}}`;
      spans.push(
        `<span class="tok tok-special" title="${{escHtml(tip)}}">${{escHtml(tokStr)}}<sub class="tok-id">${{tid}}</sub></span>`
      );
    }} else {{
      const raw = VOCAB.get(tid);
      const tokStr = UTF8_DEC.decode(raw);
      const [bg, border] = colors[pos % colors.length];
      let origin = ' | byte base UTF-8';
      if (PARENTS.has(tid)) {{
        const [p0, p1] = PARENTS.get(tid);
        origin = ` | merge: ${{bytesToRepr(VOCAB.get(p0))}} + ${{bytesToRepr(VOCAB.get(p1))}} (${{p0}}, ${{p1}})`;
      }}
      const tip = `ID: ${{tid}} | texto: ${{JSON.stringify(tokStr)}} | bytes (${{raw.length}}): [${{Array.from(raw).join(', ')}}]${{origin}}`;
      spans.push(
        `<span class="tok" style="background:${{bg}};border-color:${{border}}" title="${{escHtml(tip)}}">${{renderVisibleWsJs(tokStr)}}<sub class="tok-id">${{tid}}</sub></span>`
      );
    }}
  }}

  document.getElementById('pgTokens').innerHTML =
    spans.length > 0 ? spans.join('') : '<span class="muted">Escribí algo arriba para ver los tokens en vivo…</span>';
  document.getElementById('pgIds').textContent = `IDs [${{ids.length}}]: [` + ids.join(', ') + ']';
}}

function loadPreset(idx) {{
  const p = TOKENIZER_DATA.presets[idx];
  document.getElementById('pgInput').value = p.text;
  document.getElementById('pgSpecial').checked = p.allowSpecial;
  runPlayground();
}}

function clearPlayground() {{
  document.getElementById('pgInput').value = '';
  runPlayground();
}}

function showSample(idx) {{
  document.querySelectorAll('.sample-panel').forEach((p, i) => p.classList.toggle('active', i === idx));
  document.querySelectorAll('.tab-btn').forEach((b, i) => b.classList.toggle('active', i === idx));
}}
function toggleIds() {{
  const on = document.body.classList.toggle('show-ids');
  document.getElementById('btnIds').classList.toggle('active', on);
}}
function toggleWs() {{
  const on = document.body.classList.toggle('show-ws');
  document.getElementById('btnWs').classList.toggle('active', on);
}}

let mergeMode = 'first100';
const modeBtns = {{ first100: 'mFirst', last100: 'mLast', nonascii: 'mNonAscii' }};
const MAX_MERGE_ROWS = 200;

function setMergeMode(mode) {{
  mergeMode = mode;
  for (const [m, id] of Object.entries(modeBtns)) {{
    document.getElementById(id).classList.toggle('active', m === mode);
  }}
  filterMerges();
}}

function filterMerges() {{
  const q = document.getElementById('mergeSearch').value.toLowerCase().trim();
  const merges = TOKENIZER_DATA.merges;
  const total = merges.length;
  const matched = [];

  for (let order = 0; order < total; order++) {{
    const [p0, p1, idx] = merges[order];
    const res = VOCAB.get(idx);
    if (!q) {{
      if (mergeMode === 'first100' && order >= 100) continue;
      if (mergeMode === 'last100' && order < Math.max(0, total - 100)) continue;
      if (mergeMode === 'nonascii' && !res.some(b => b >= 128)) continue;
    }} else {{
      const s0 = UTF8_DEC.decode(VOCAB.get(p0));
      const s1 = UTF8_DEC.decode(VOCAB.get(p1));
      const sr = UTF8_DEC.decode(res);
      const hay = `${{idx}} ${{sr}} ${{s0}} ${{s1}}`.toLowerCase();
      if (!hay.includes(q)) continue;
    }}
    matched.push([p0, p1, idx]);
  }}

  const shown = matched.slice(0, MAX_MERGE_ROWS);
  const rows = [];
  for (const [p0, p1, idx] of shown) {{
    const b0 = VOCAB.get(p0);
    const b1 = VOCAB.get(p1);
    const res = VOCAB.get(idx);
    rows.push(
      `<tr>` +
      `<td class="num"><code>${{idx}}</code></td>` +
      `<td class="tok-cell"><code>${{escHtml(bytesToRepr(res))}}</code></td>` +
      `<td class="formula"><code>${{escHtml(bytesToRepr(b0))}}</code> <span class="plus">+</span> ` +
      `<code>${{escHtml(bytesToRepr(b1))}}</code> <span class="muted">(${{p0}}, ${{p1}})</span></td>` +
      `<td class="num">${{res.length}} B</td>` +
      `<td><code>[${{Array.from(res).join(', ')}}]</code></td>` +
      `</tr>`
    );
  }}
  document.getElementById('mergeBody').innerHTML = rows.join('');
  document.getElementById('mergeCountInfo').textContent =
    matched.length > MAX_MERGE_ROWS
      ? `Mostrando ${{MAX_MERGE_ROWS}} de ${{matched.length}} coincidencias (refiná tu búsqueda)`
      : `${{matched.length}} fusiones`;
}}
runPlayground();
filterMerges();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera el visor HTML de tokens del Tokenizer BPE del lab."
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=1024,
        help="Tamaño de vocabulario base+merges para entrenar (default: 1024).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Ruta a un tokenizer.json guardado para visualizar sin reentrenar.",
    )
    parser.add_argument(
        "--save-model",
        action="store_true",
        help=f"Guardar también el modelo entrenado en {OUT_MODEL.relative_to(ROOT)}.",
    )
    args = parser.parse_args()

    corpus = SAMPLE_PATH.read_text(encoding="utf-8")

    if args.model is not None:
        tok = Tokenizer.load(args.model)
        train_seconds = None
        source_label = str(args.model)
    else:
        t0 = time.perf_counter()
        tok = Tokenizer()
        tok.train(corpus, vocab_size=args.vocab_size)
        base_special_id = len(tok.vocab)
        tok.register_special_tokens(
            {name: base_special_id + i for i, name in enumerate(SPECIAL_TOKENS)}
        )
        train_seconds = time.perf_counter() - t0
        source_label = f"{SAMPLE_PATH.relative_to(ROOT)} (vocab_size={args.vocab_size})"
        if args.save_model:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            tok.save(OUT_MODEL)
            print(f"Modelo guardado en: {OUT_MODEL.relative_to(ROOT)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    html_doc = build_html(tok, corpus, train_seconds, source_label)
    OUT_HTML.write_text(html_doc, encoding="utf-8")

    print(f"Visor HTML generado en: {OUT_HTML.relative_to(ROOT)}")
    if train_seconds is not None:
        print(
            f"  Vocab: {len(tok.vocab)} + {len(tok.special_tokens)} especiales | "
            f"Tiempo train: {train_seconds:.2f}s | "
            f"Compresión: {1 / max(tok.compression_ratio, 1e-9):.2f}x "
            f"({tok.compression_ratio * 100:.1f}%)"
        )


if __name__ == "__main__":
    main()
