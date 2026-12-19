"""Limpieza, estandarización, deduplicación y exportación del corpus Capa 1 (Siglo de Oro).

Lee las fuentes crudas de data/raw/ según data/sources.toml y genera:
  - data/processed/siglo_de_oro.jsonl      (corpus limpio, 1 obra por línea)
  - data/processed/dedup_log.json          (registro transparente de duplicados descartados)
  - data/samples/siglo_de_oro_sample.txt   (muestra chica ~100 KB para lab y tests)

Uso:
    uv run python -m rocinante.data.clean
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import statistics
import tomllib
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "sources.toml"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
SAMPLES_DIR = ROOT / "data" / "samples"

TEI_NS = {"tei": "http://www.tei-c.org/ns/1.0"}


@dataclass
class Document:
    id: str
    source: str
    genre: str
    author: str
    title: str
    priority: int
    text: str


# ---------------------------------------------------------------------------
# Normalización base ("justo lo necesario, sin sobre-normalizar el lenguaje")
# ---------------------------------------------------------------------------

_INVISIBLE_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u00ad\u2060]")
_EXOTIC_SPACE_RE = re.compile(r"[\u00a0\u2000-\u200a\u202f\u205f\u3000\t]+")
_MULTI_SPACE_RE = re.compile(r" {2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
# Lagunas editoriales (texto perdido en la fuente): "[...]", "[…]", "[······-er.]",
# "[..........illa.]". No son texto del autor: se eliminan.
_LACUNA = r"\[(?:[.·]{3,}[^\]\n]{0,15}|…)\]"
_LACUNA_LINE_RE = re.compile(
    rf"^[ \t]*«?{_LACUNA}[.,;:!?»]*[ \t]*(?:\n|$)", re.MULTILINE
)
# Con el espacio previo: "a [...], pues" -> "a, pues"
_LACUNA_RE = re.compile(rf" ?{_LACUNA}")


def normalize_text(text: str) -> str:
    """Normalización estructural mínima: Unicode NFC, saltos y espacios limpios."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE_RE.sub("", text)
    text = _EXOTIC_SPACE_RE.sub(" ", text)
    # Primero las líneas que son solo una laguna (se borran enteras, sin dejar una línea
    # vacía que parecería un corte de estrofa); después las lagunas dentro de una línea.
    text = _LACUNA_LINE_RE.sub("", text)
    text = _LACUNA_RE.sub("", text)

    lines = [_MULTI_SPACE_RE.sub(" ", line.strip()) for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def collapse_inline(text: str) -> str:
    """Colapsa saltos de línea internos en un único espacio (útil para acotaciones/títulos)."""
    text = unicodedata.normalize("NFC", text)
    text = _INVISIBLE_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def unwrap_gutenberg_prose(text: str) -> str:
    """Deshace el hard-wrap de ~72 columnas en párrafos de prosa, respetando versos."""
    blocks = text.split("\n\n")
    out: list[str] = []
    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln]
        if len(lines) <= 1:
            out.append(block)
            continue
        # Si la mayoría de las líneas (salvo la última) son largas (>= 48 chars),
        # es prosa con hard-wrap de 72 columnas; si son cortas, puede ser verso/índice.
        body_lens = [len(ln) for ln in lines[:-1]]
        med = statistics.median(body_lens)
        if med >= 48:
            # Unir palabras cortadas con guión al final de renglón solo si no es diálogo
            joined = lines[0]
            for nxt in lines[1:]:
                if (
                    joined.endswith("-")
                    and not joined.endswith("--")
                    and nxt
                    and nxt[0].islower()
                ):
                    joined = joined[:-1] + nxt
                else:
                    joined = joined + " " + nxt
            out.append(joined)
        else:
            out.append("\n".join(lines))
    return "\n\n".join(out)


def strip_gutenberg_boilerplate(text: str) -> str:
    """Recorta estrictamente encabezados y licencias de Project Gutenberg."""
    start_re = re.compile(
        r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*",
        re.IGNORECASE | re.DOTALL,
    )
    end_re = re.compile(
        r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*",
        re.IGNORECASE | re.DOTALL,
    )
    m_start = start_re.search(text)
    if m_start:
        text = text[m_start.end() :]
    else:
        alt_start = re.search(r"\*END\*THE SMALL PRINT.*?\n", text, re.IGNORECASE)
        if alt_start:
            text = text[alt_start.end() :]

    # Etexts viejos (pre-2000): la licencia "SMALL PRINT!" va DENTRO del cuerpo, después
    # del marcador START moderno, y termina en "...ETEXTS*END*".
    old_small_print = re.search(
        r"\*SMALL PRINT!.*?\*END\*[^\n]*\n", text, re.IGNORECASE
    )
    if old_small_print:
        text = text[old_small_print.end() :]

    m_end = end_re.search(text)
    if m_end:
        text = text[: m_end.start()]
    # Siempre (no solo como fallback): muchos libros traen "End of Project Gutenberg's X"
    # unas líneas ANTES del marcador "*** END OF ...", y ese corte no lo alcanza.
    alt_end = re.search(
        r"^End of (?:this is COPYRIGHTED |the )?Project Gutenberg.*",
        text,
        re.IGNORECASE | re.DOTALL | re.MULTILINE,
    )
    if alt_end:
        text = text[: alt_end.start()]

    # Restos de cabecera de etexts viejos
    text = re.sub(
        r"^(?:\*\*\* x-header \*\*\*|\**This is a COPYRIGHTED Project Gutenberg.*"
        r"|The Project Gutenberg Etext of .*)$",
        "",
        text,
        flags=re.IGNORECASE | re.MULTILINE,
    )

    # Limpiar línea inicial "Produced by ..." o "E-text prepared by ..." típica
    text = text.lstrip()
    text = re.sub(
        r"^(?:Produced by|E-text prepared by|Transcribed from)[^\n]*(?:\n[^\n]+){0,3}\n\n",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Quitar marcado de cursivas de Gutenberg (_texto_) sin tocar guiones bajos aislados
    text = re.sub(r"(?<!\w)_([^_\n]{1,160})_(?!\w)", r"\1", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Estandarización de teatro (.txt y TEI-XML) -> estilo PERSONAJE: + [acotación]
# ---------------------------------------------------------------------------


def _local_tag(elem: ET.Element) -> str:
    return elem.tag.split("}", 1)[-1]


def _format_stage(raw: str) -> str:
    s = collapse_inline(raw)
    if not s:
        return ""
    if (s.startswith("[") and s.endswith("]")) or (
        s.startswith("(") and s.endswith(")")
    ):
        return f"[{s[1:-1].strip()}]"
    return f"[{s}]"


def _extract_tei_line(elem: ET.Element) -> str:
    """Extrae texto limpio de un verso <l> (evitando <w> con sílabas '|')."""
    # 1. Preferir <span type="raw"> (ADSO lírica moderno)
    for child in elem:
        if (
            isinstance(child.tag, str)
            and _local_tag(child) == "span"
            and child.attrib.get("type") == "raw"
        ):
            return collapse_inline("".join(child.itertext()))

    # 2. En algunos archivos de ADSO lírica, el verso crudo está en un comentario XML <!--verso-->
    #    acompañado de etiquetas <w> silabeadas con '|'.
    has_w = any(isinstance(c.tag, str) and _local_tag(c) == "w" for c in elem)
    if has_w:
        for child in elem:
            if child.tag is ET.Comment and child.text and child.text.strip():
                return collapse_inline(child.text)
        # Fallback si no hay comentario: unir <w> quitando '|' de silabeo
        w_tokens = [
            collapse_inline("".join(c.itertext())).replace("|", "")
            for c in elem
            if isinstance(c.tag, str) and _local_tag(c) == "w"
        ]
        return collapse_inline(" ".join(w_tokens))

    parts: list[str] = []
    if elem.text:
        parts.append(elem.text)
    for child in elem:
        if not isinstance(child.tag, str):
            continue
        tag = _local_tag(child)
        if tag == "stage":
            st = _format_stage("".join(child.itertext()))
            if st:
                parts.append(f" {st} ")
        elif tag == "note":
            pass  # Omitir notas editoriales incrustadas
        else:
            parts.append("".join(child.itertext()))
        if child.tail:
            parts.append(child.tail)
    return collapse_inline("".join(parts))


def parse_caldracor_xml(path: Path, priority: int) -> Document | None:
    tree = ET.parse(path)
    root = tree.getroot()

    title_el = root.find(".//tei:teiHeader//tei:titleStmt/tei:title", TEI_NS)
    author_el = root.find(".//tei:teiHeader//tei:titleStmt/tei:author", TEI_NS)
    title = (
        collapse_inline("".join(title_el.itertext()))
        if title_el is not None
        else path.stem
    )
    author = (
        collapse_inline("".join(author_el.itertext()))
        if author_el is not None
        else "Pedro Calderón de la Barca"
    )
    if not author:
        author = "Pedro Calderón de la Barca"

    body = root.find(".//tei:text/tei:body", TEI_NS)
    if body is None:
        return None

    blocks: list[str] = []

    def walk(node: ET.Element) -> None:
        for child in node:
            tag = _local_tag(child)
            if tag in ("div", "lg"):
                walk(child)
            elif tag == "head":
                h = collapse_inline("".join(child.itertext()))
                if h:
                    blocks.append(h)
            elif tag == "stage":
                st = _format_stage("".join(child.itertext()))
                if st:
                    blocks.append(st)
            elif tag == "sp":
                sp_lines: list[str] = []
                speaker_el = None
                for sc in child:
                    if _local_tag(sc) == "speaker":
                        speaker_el = sc
                        break
                if speaker_el is not None:
                    sp_name = collapse_inline("".join(speaker_el.itertext())).rstrip(
                        ".:"
                    )
                    if sp_name:
                        sp_lines.append(f"{sp_name.upper()}:")

                for sc in child:
                    stag = _local_tag(sc)
                    if stag == "speaker":
                        continue
                    elif stag == "l":
                        ln = _extract_tei_line(sc)
                        if ln:
                            sp_lines.append(ln)
                    elif stag == "lg":
                        for l_el in sc:
                            if _local_tag(l_el) == "l":
                                ln = _extract_tei_line(l_el)
                                if ln:
                                    sp_lines.append(ln)
                            elif _local_tag(l_el) == "stage":
                                st = _format_stage("".join(l_el.itertext()))
                                if st:
                                    sp_lines.append(st)
                    elif stag == "p":
                        p_txt = _extract_tei_line(sc)
                        if p_txt:
                            sp_lines.append(p_txt)
                    elif stag == "stage":
                        st = _format_stage("".join(sc.itertext()))
                        if st:
                            sp_lines.append(st)

                if sp_lines:
                    blocks.append("\n".join(sp_lines))
            elif tag == "l":
                ln = _extract_tei_line(child)
                if ln:
                    blocks.append(ln)
            elif tag == "p":
                p_txt = _extract_tei_line(child)
                if p_txt:
                    blocks.append(p_txt)

    walk(body)
    text = normalize_text("\n\n".join(blocks))
    if len(text) < 200:
        return None

    return Document(
        id=f"caldracor:{path.stem}",
        source="caldracor",
        genre="teatro",
        author=author,
        title=title,
        priority=priority,
        text=text,
    )


_SPEAKER_LINE_RE = re.compile(r"^[A-ZÁÉÍÓÚÜÑ][A-ZÁÉÍÓÚÜÑ0-9 ,.-]{1,32}\.?$")
_NON_SPEAKER_HEADERS = {
    "ACTO PRIMERO",
    "ACTO SEGUNDO",
    "ACTO TERCERO",
    "JORNADA PRIMERA",
    "JORNADA SEGUNDA",
    "JORNADA TERCERA",
    "FIN",
    "FIN DE LA COMEDIA",
    "PERSONAS",
    "PERSONAJES",
    "INTERLOCUTORES",
    "SON INTERLOCUTORES LOS SIGUIENTES",
    "HABLAN EN ELLA LAS PERSONAS SIGUIENTES",
    "PRÓLOGO",
    "LOA",
}


def standardize_txt_drama(text: str) -> str:
    """Estandariza obras de teatro en .txt (ej. Jero2760) al formato PERSONAJE:\\nverso."""
    text = normalize_text(text)
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        ln = lines[i]
        # Detectar línea aislada de personaje en MAYÚSCULAS (como CLARINDA / DON PEDRO)
        prev_blank = (i == 0) or (lines[i - 1] == "")
        if (
            prev_blank
            and _SPEAKER_LINE_RE.match(ln)
            and ln.rstrip(".") not in _NON_SPEAKER_HEADERS
            and not ln.startswith("ESCENA ")
            and not ln.startswith("ACTO ")
            and not ln.startswith("JORNADA ")
            and len(ln.split()) <= 4
        ):
            # Confirmar que después (saltando 0 o 1 línea vacía) viene un parlamento no en mayúsculas
            j = i + 1
            if j < n and lines[j] == "":
                j += 1
            if j < n and lines[j] and not _SPEAKER_LINE_RE.match(lines[j]):
                speaker = ln.rstrip(".:").strip()
                if out and out[-1] != "":
                    out.append("")
                out.append(f"{speaker}:")
                i = j
                continue

        out.append(ln)
        i += 1

    return normalize_text("\n".join(out))


# ---------------------------------------------------------------------------
# Poesía XML-TEI (ADSO sonetos, ADSO lírica, DISCO 15th-17th)
# ---------------------------------------------------------------------------


def _split_camel(name: str) -> str:
    return (
        re.sub(r"(?<=[a-záéíóúñ])(?=[A-ZÁÉÍÓÚÑ])", " ", name).replace("_", " ").strip()
    )


def parse_tei_poetry(path: Path, source: str, priority: int) -> Document | None:
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        tree = ET.parse(path, parser=parser)
    except ET.ParseError:
        return None
    root = tree.getroot()

    # Autor
    author = ""
    for xp in (
        ".//tei:teiHeader//tei:titleStmt/tei:author",
        ".//tei:teiHeader//tei:sourceDesc//tei:author",
    ):
        el = root.find(xp, TEI_NS)
        if el is not None:
            cand = collapse_inline("".join(el.itertext()))
            if cand:
                author = cand
                break
    if not author:
        author = _split_camel(path.parent.name)

    # Título
    title = ""
    for xp in (
        ".//tei:text/tei:front/tei:head",
        ".//tei:text/tei:body/tei:head/tei:title",
        ".//tei:text/tei:body/tei:head",
        ".//tei:teiHeader//tei:sourceDesc//tei:title",
    ):
        el = root.find(xp, TEI_NS)
        if el is not None:
            cand = collapse_inline("".join(el.itertext()))
            if cand and "Spanish Metrical Patterns" not in cand:
                title = cand
                break
    if not title:
        title = path.stem

    body = root.find(".//tei:text/tei:body", TEI_NS)
    if body is None:
        return None

    stanzas: list[str] = []
    lgs = body.findall(".//tei:lg", TEI_NS)
    if lgs:
        # Evitar doble lectura cuando hay <lg> anidados: tomar solo <lg> hoja que contengan <l> directos
        for lg in lgs:
            direct_ls = [
                c for c in lg if isinstance(c.tag, str) and _local_tag(c) == "l"
            ]
            if not direct_ls:
                continue
            verses = [_extract_tei_line(l_el) for l_el in direct_ls]
            verses = [v for v in verses if v]
            if verses:
                stanzas.append("\n".join(verses))
    else:
        verses = [_extract_tei_line(l_el) for l_el in body.findall(".//tei:l", TEI_NS)]
        verses = [v for v in verses if v]
        if verses:
            stanzas.append("\n".join(verses))

    text = normalize_text("\n\n".join(stanzas))
    if len(text) < 40:
        return None

    return Document(
        id=f"{source}:{path.stem}",
        source=source,
        genre="poesia",
        author=author,
        title=title,
        priority=priority,
        text=text,
    )


# ---------------------------------------------------------------------------
# Lectores de repos .txt (estilometria, gutenberg)
# ---------------------------------------------------------------------------


def _read_text_auto(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _parse_author_title_filename(stem: str, sep: str = "_") -> tuple[str, str]:
    if sep in stem:
        a, t = stem.split(sep, 1)
        return a.replace("_", " ").strip(), t.replace("_", " ").replace(
            "-", " "
        ).strip()
    return "Anónimo", stem.replace("_", " ").strip()


# Aparato editorial de las ediciones digitales de estilometria:
#   "verso N\n X Nota del editor ...\n      (continuación indentada)\n\n ,"
# La marca " N" cierra el verso, la nota puede ocupar varias líneas indentadas, y la
# puntuación final del verso queda desplazada a una línea propia tras la nota.
_EDITOR_NOTE_RE = re.compile(
    r"[ \t]+N[ \t]*\n[ \t]*X Nota del editor[^\n]*"  # marca + primera línea de la nota
    r"(?:\n[ \t]{8,}\S[^\n]*)*"  # continuaciones indentadas
    r"(?:(?:\n[ \t]*)*?\n[ \t]*([^\w\s]+)[ \t]*(?=\n|$))?"  # puntuación desplazada
)
# Notas sueltas en el reparto: "Nota del editor digital: ..." hasta la próxima línea en blanco
_EDITOR_NOTE_BLOCK_RE = re.compile(
    r"^[ \t]*Nota del editor digital:.*(?:\n[ \t]*\S.*)*", re.MULTILINE
)


def strip_editorial_apparatus(text: str) -> str:
    """Quita las notas del editor digital del texto crudo de estilometria."""
    text = _EDITOR_NOTE_RE.sub(lambda m: m.group(1) or "", text)
    return _EDITOR_NOTE_BLOCK_RE.sub("", text)


def load_estilometria(repo_dir: Path, priority: int) -> list[Document]:
    docs: list[Document] = []
    sdo_dir = repo_dir / "Siglo_de_Oro"
    if not sdo_dir.exists():
        return docs

    sub_map = [
        ("Comedias", "teatro"),
        ("Entremeses", "teatro"),
        ("Novelas", "prosa"),
    ]
    for sub, genre in sub_map:
        d = sdo_dir / sub
        if not d.exists():
            continue
        for p in sorted(d.glob("*.txt")):
            # Todo Calderón lo tomamos del TEI curado de caldracor (en estilometria hay copias aplastadas/duplicadas)
            if sub == "Comedias" and p.stem.lower().startswith("calderon_"):
                continue
            raw = strip_editorial_apparatus(_read_text_auto(p))
            text = (
                standardize_txt_drama(raw) if genre == "teatro" else normalize_text(raw)
            )
            if len(text) < 200:
                continue
            author, title = _parse_author_title_filename(p.stem, "_")
            docs.append(
                Document(
                    id=f"estilometria:{sub.lower()}/{p.stem}",
                    source="estilometria",
                    genre=genre,
                    author=author,
                    title=title,
                    priority=priority,
                    text=text,
                )
            )

    gongora = sdo_dir / "Romances_autor" / "Gongora_poemas"
    if gongora.is_file():
        text = normalize_text(strip_editorial_apparatus(_read_text_auto(gongora)))
        if len(text) >= 200:
            docs.append(
                Document(
                    id="estilometria:romances/Gongora_poemas",
                    source="estilometria",
                    genre="poesia",
                    author="Luis de Góngora",
                    title="Poemas",
                    priority=priority,
                    text=text,
                )
            )
    return docs


def load_gutenberg(manifest: dict, priority: int = 9) -> list[Document]:
    docs: list[Document] = []
    gb_dir = RAW_DIR / "gutenberg"
    for entry in manifest.get("gutenberg", []):
        bid = int(entry["id"])
        p = gb_dir / f"pg{bid}.txt"
        if not p.exists():
            continue
        raw = _read_text_auto(p)
        body = strip_gutenberg_boilerplate(raw)
        text = normalize_text(body)
        genre = entry.get("genre", "prosa")
        if genre == "prosa":
            text = unwrap_gutenberg_prose(text)
        elif genre == "teatro":
            text = standardize_txt_drama(text)
        if len(text) < 200:
            continue
        docs.append(
            Document(
                id=f"gutenberg:pg{bid}",
                source="gutenberg",
                genre=genre,
                author=entry["author"],
                title=entry["title"],
                priority=priority,
                text=text,
            )
        )
    return docs


# ---------------------------------------------------------------------------
# Wikisource (wikitext crudo descargado por fetch.py)
# ---------------------------------------------------------------------------


# Plantillas de formato cuyo contenido es texto de la obra (se conserva el último
# argumento posicional). El resto (encabezados, licencias, numeración de versos,
# referencias...) se elimina entera.
_CONTENT_TEMPLATES = frozenset(
    ("c", "bc", "centrar", "center", "t1", "t2", "t3", "t4", "poema")
    + ("may", "sc", "versalitas", "smallcaps")
)


def _matching_braces(text: str, start: int) -> int:
    """Índice justo después del `}}` que cierra el `{{` en `start`."""
    depth, i = 0, start
    while i < len(text):
        if text.startswith("{{", i):
            depth += 1
            i += 2
        elif text.startswith("}}", i):
            depth -= 1
            i += 2
            if depth == 0:
                return i
        else:
            i += 1
    return len(text)


def _split_template_args(inner: str) -> list[str]:
    """Separa por `|` de primer nivel (ignora los de plantillas y enlaces anidados)."""
    args, depth, buf, i = [], 0, [], 0
    while i < len(inner):
        two = inner[i : i + 2]
        if two in ("{{", "[["):
            depth += 1
            buf.append(two)
            i += 2
        elif two in ("}}", "]]"):
            depth -= 1
            buf.append(two)
            i += 2
        elif inner[i] == "|" and depth == 0:
            args.append("".join(buf))
            buf = []
            i += 1
        else:
            buf.append(inner[i])
            i += 1
    args.append("".join(buf))
    return args


def _expand_template(inner: str) -> str:
    name, *args = _split_template_args(inner)
    name = name.strip().lower()
    positional = [a for a in args if not re.match(r"^\s*[\w -]+\s*=", a)]
    if name == "pt":  # parlamento de teatro: {{Pt|PERSONAJE:|texto}}
        parts = (_render_templates(a).strip() for a in positional)
        return "\n".join(p for p in parts if p)
    if name in _CONTENT_TEMPLATES and positional:
        content = _render_templates(positional[-1])
        return content if re.search(r"\w", content) else ""  # "{{c|*****}}" -> ""
    return ""


def _render_templates(text: str) -> str:
    """Expande las plantillas de formato y elimina las demás (anidadas incluidas)."""
    out: list[str] = []
    i = 0
    while i < len(text):
        if text.startswith("{{", i):
            j = _matching_braces(text, i)
            out.append(_expand_template(text[i + 2 : j - 2]))
            i = j
        else:
            k = text.find("{{", i)
            k = len(text) if k == -1 else k
            out.append(text[i:k])
            i = k
    return "".join(out)


def wikitext_to_text(wikitext: str) -> str:
    """Convierte el wikitext de una página de Wikisource a texto plano."""
    text = _render_templates(wikitext)
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)
    text = re.sub(r"<br\s*/?>", "", text)  # en esta fuente <br> solo cierra líneas
    text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)  # div, pre, center, etc.
    # Enlaces: categorías/imágenes fuera; [[destino|texto]] -> texto; [[texto]] -> texto
    text = re.sub(
        r"\[\[(?:Categoría|Category|Imagen|Image|Archivo|File):[^\]]*\]\]", "", text
    )
    text = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", text)
    text = re.sub(r"'{2,}", "", text)  # cursivas/negritas
    text = re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1", text, flags=re.MULTILINE)  # títulos
    text = re.sub(r"^[:;]+", "", text, flags=re.MULTILINE)  # sangrías
    return normalize_text(text)


def _cut_at_heading(wikitexts: list[str], heading: str, work_id: str) -> list[str]:
    """Descarta todo desde el título `== heading ==` (aparato editorial al final de la obra)."""
    pattern = re.compile(rf"^=+\s*{re.escape(heading)}\s*=+\s*$", re.MULTILINE)
    for n, wikitext in enumerate(wikitexts):
        if m := pattern.search(wikitext):
            return [*wikitexts[:n], wikitext[: m.start()]]
    raise ValueError(
        f"{work_id}: no se encontró el título {heading!r} (stop_at_heading)"
    )


def load_wikisource(manifest: dict, priority: int = 9) -> list[Document]:
    docs: list[Document] = []
    for entry in manifest.get("wikisource", []):
        p = RAW_DIR / "wikisource" / f"{entry['id']}.json"
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        wikitexts = [ch["wikitext"] for ch in data["chapters"]]
        if stop := entry.get("stop_at_heading"):
            wikitexts = _cut_at_heading(wikitexts, stop, entry["id"])
        text = "\n\n".join(wikitext_to_text(w) for w in wikitexts)
        text = normalize_text(text)
        if len(text) < 200:
            continue
        docs.append(
            Document(
                id=f"wikisource:{entry['id']}",
                source="wikisource",
                genre=entry.get("genre", "prosa"),
                author=entry["author"],
                title=entry["title"],
                priority=int(entry.get("priority", priority)),
                text=text,
            )
        )
    return docs


class _HTMLText(HTMLParser):
    """Texto de un HTML renderizado de Wikisource, sin cabeceras, notas ni números de página."""

    _SKIP_CLASSES = frozenset(
        ("noprint", "ws-noexport", "reference", "references", "mw-references-wrap")
        + ("pagenum", "mw-editsection", "ws-pagenum")
    )
    _SKIP_IDS = frozenset(("headertemplate", "ws-data", "conv-idiomas"))
    _BLOCK = frozenset(
        ("p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "dd", "dt", "tr")
    )
    _VOID = frozenset(
        ("br", "img", "hr", "meta", "link", "input", "wbr", "col", "source")
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._VOID:
            if tag == "br" and not self._skip_depth:
                self.parts.append("\n")
            return
        if self._skip_depth:
            self._skip_depth += 1
            return
        a = dict(attrs)
        classes = set((a.get("class") or "").split())
        style = (a.get("style") or "").replace(" ", "")
        if (
            tag in ("style", "script", "sup")
            or classes & self._SKIP_CLASSES
            or a.get("id") in self._SKIP_IDS
            or "display:none" in style
        ):
            self._skip_depth = 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._VOID:
            return
        if self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            # En HTML los saltos de línea literales son espacio: los versos los marca <br>
            self.parts.append(re.sub(r"\s+", " ", data))


def html_to_text(page_html: str) -> str:
    parser = _HTMLText()
    parser.feed(page_html)
    text = html.unescape("".join(parser.parts))
    text = re.sub(r"[ \t]*\n[ \t]*", "\n", text)  # sin espacios alrededor de saltos
    return normalize_text(text)


_AUTHOR_FIELD_RE = re.compile(
    r"\|\s*(?:autor|traductor)\s*=\s*([^\n|}]+)", re.IGNORECASE
)
_EDITIONS_RE = re.compile(r"\{\{\s*(?:Ediciones|desambiguaci)", re.IGNORECASE)


def _page_author(page: dict) -> str | None:
    """Autor (y traductor) declarados por la página: encabezado del wikitext o HTML.

    Se incluye el traductor porque una traducción en verso castellano de un poeta del
    Siglo de Oro (p. ej. Fray Luis traduciendo a Virgilio) es texto suyo.
    """
    found = _AUTHOR_FIELD_RE.findall(page["wikitext"])
    found += re.findall(
        r'class="ws-(?:author|translator)">([^<]+)<', page.get("html", "")
    )
    return " / ".join(found) if found else None


def load_wikisource_poets(manifest: dict) -> tuple[list[Document], list[str]]:
    """Un documento por poema. Devuelve también las páginas descartadas por autoría."""
    docs: list[Document] = []
    rejected: list[str] = []
    for entry in manifest.get("wikisource_poet", []):
        p = RAW_DIR / "wikisource" / f"{entry['id']}.json"
        if not p.exists():
            continue
        pages = json.loads(p.read_text(encoding="utf-8"))["pages"]
        key = entry["author_key"].lower()
        for page in pages:
            if ":" in page["title"]:  # Portal:, Autor:, etc.: no son obras
                continue
            wikitext = page["wikitext"]
            # Índices de obras y páginas de ediciones: su contenido ya vino como partes
            if "índice auxiliar" in wikitext.lower() or _EDITIONS_RE.search(wikitext):
                continue
            author = _page_author(page)
            if author is not None and key not in author.lower():
                rejected.append(
                    f"{entry['id']}: {page['title']} (autor: {author.strip()})"
                )
                continue
            text = (
                html_to_text(page["html"])
                if "html" in page
                else wikitext_to_text(wikitext)
            )
            if len(text) < 80:
                continue
            docs.append(
                Document(
                    id=f"wikisource:{entry['id']}/{page['title']}",
                    source="wikisource",
                    genre=entry.get("genre", "poesia"),
                    author=entry["author"],
                    title=page["title"],
                    priority=int(entry.get("priority", 10)),
                    text=text,
                )
            )
    return docs, rejected


# ---------------------------------------------------------------------------
# Internet Archive (OCR de libros de dominio público)
# ---------------------------------------------------------------------------

_PAGE_HEADER_RE = re.compile(r"^(?:[IVXLC]+|\d+)$", re.IGNORECASE)


def ocr_to_text(
    raw: str,
    start: str,
    end: str,
    speakers: dict[str, str],
    page_headers: list[str],
) -> str:
    """Extrae y limpia un texto dialogado del OCR de un libro escaneado.

    - Recorta entre los marcadores `start` y `end` (comparando con espacios colapsados).
    - Descarta cabeceras de página: números arábigos/romanos y las regex `page_headers`.
    - Normaliza los nombres de los interlocutores (regex -> nombre canónico) y une cada
      parlamento en un párrafo, deshaciendo los cortes de palabra con guion.
    """
    flat = re.sub(r"[ \t]+", " ", raw)
    i = flat.index(start) + len(start)
    j = flat.index(end, i)
    headers = [re.compile(h, re.IGNORECASE) for h in page_headers]
    speaker_res = {name: re.compile(rx) for name, rx in speakers.items()}

    turns: list[str] = []
    current: list[str] = []
    for line in (ln.strip() for ln in flat[i:j].split("\n")):
        if (
            not line
            or _PAGE_HEADER_RE.match(line)
            or any(h.match(line) for h in headers)
        ):
            continue
        speaker = next((n for n, rx in speaker_res.items() if rx.match(line)), None)
        if speaker:
            if current:
                turns.append(" ".join(current))
            current = [speaker]
        elif current and current[-1].endswith("-") and line[:1].islower():
            current[-1] = current[-1][:-1] + line
        elif current:
            current.append(line)
    if current:
        turns.append(" ".join(current))

    text = "\n\n".join(turns)
    text = re.sub(r" ([,;:.?!)»])", r"\1", text)  # "palabra ," -> "palabra,"
    text = re.sub(r"([¡¿(«]) ", r"\1", text)
    return normalize_text(text)


def load_archive(manifest: dict) -> list[Document]:
    docs: list[Document] = []
    for entry in manifest.get("archive", []):
        p = RAW_DIR / "archive" / f"{entry['identifier']}_djvu.txt"
        if not p.exists():
            continue
        text = ocr_to_text(
            p.read_text(encoding="utf-8"),
            entry["start_marker"],
            entry["end_marker"],
            entry["speakers"],
            entry.get("page_headers", []),
        )
        docs.append(
            Document(
                id=f"archive:{entry['id']}",
                source="archive",
                genre=entry.get("genre", "prosa"),
                author=entry["author"],
                title=entry["title"],
                priority=int(entry.get("priority", 8)),
                text=text,
            )
        )
    return docs


# ---------------------------------------------------------------------------
# Deduplicación transparente (exacta + near-duplicate por shingles)
# ---------------------------------------------------------------------------

_ALNUM_RE = re.compile(r"[a-záéíóúüñ0-9]+")


def _norm_words(text: str) -> list[str]:
    return _ALNUM_RE.findall(text.lower())


def _exact_hash(words: list[str]) -> str:
    return hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()


_SHINGLE_MOD = 16  # se conserva ~1 de cada 16 shingles


def _sample_shingles(words: list[str], k: int = 7) -> set[int]:
    """Muestra de shingles de `k` palabras elegida por CONTENIDO, no por posición.

    Se conservan los shingles cuyo hash es múltiplo de `_SHINGLE_MOD`. Dos copias del
    mismo texto eligen así los mismos shingles aunque estén desplazadas (un título o un
    prólogo extra al principio), cosa que el muestreo por posición no garantizaba.
    El hash es estable entre ejecuciones (blake2b), a diferencia de `hash()`.
    """
    shingles: set[int] = set()
    for i in range(len(words) - k + 1):
        digest = hashlib.blake2b(
            " ".join(words[i : i + k]).encode("utf-8"), digest_size=8
        ).digest()
        h = int.from_bytes(digest, "little")
        if h % _SHINGLE_MOD == 0:
            shingles.add(h)
    return shingles


def deduplicate(docs: list[Document]) -> tuple[list[Document], list[dict]]:
    # Ordenar por prioridad descendente, y a igual prioridad preferir texto más largo
    ordered = sorted(docs, key=lambda d: (d.priority, len(d.text)), reverse=True)

    kept: list[Document] = []
    dedup_log: list[dict] = []

    seen_hashes: dict[str, str] = {}
    # Índice invertido de shingles para obras medianas/largas (>= 300 palabras)
    shingle_index: dict[int, list[int]] = {}
    kept_shingles: list[set[int]] = []

    for doc in ordered:
        words = _norm_words(doc.text)
        h = _exact_hash(words)

        if h in seen_hashes:
            dedup_log.append(
                {
                    "dropped_id": doc.id,
                    "dropped_source": doc.source,
                    "dropped_title": doc.title,
                    "matched_id": seen_hashes[h],
                    "reason": "exact_match",
                    "similarity": 1.0,
                }
            )
            continue

        # Near-duplicate para obras largas (evita repetir comedias de Calderón o novelas entre fuentes)
        matched_idx: int | None = None
        best_sim = 0.0
        shingles: set[int] = set()

        if len(words) >= 300:
            shingles = _sample_shingles(words)
            cand_counts: dict[int, int] = {}
            for sh in shingles:
                for ki in shingle_index.get(sh, ()):
                    cand_counts[ki] = cand_counts.get(ki, 0) + 1
            for ki, overlap in cand_counts.items():
                if overlap < 10:
                    continue
                # Contención del documento ENTRANTE en uno ya conservado: se descarta solo
                # si su texto ya está mayormente cubierto. Una obra más grande que contiene
                # a otra ya conservada (p. ej. un libro con varias novelas) no se pierde.
                containment = overlap / len(shingles)
                if containment >= 0.5 and containment > best_sim:
                    best_sim = containment
                    matched_idx = ki

        if matched_idx is not None:
            dedup_log.append(
                {
                    "dropped_id": doc.id,
                    "dropped_source": doc.source,
                    "dropped_title": doc.title,
                    "matched_id": kept[matched_idx].id,
                    "reason": "near_duplicate",
                    "similarity": round(best_sim, 3),
                }
            )
            continue

        seen_hashes[h] = doc.id
        idx = len(kept)
        kept.append(doc)
        kept_shingles.append(shingles)
        for sh in shingles:
            shingle_index.setdefault(sh, []).append(idx)

    return kept, dedup_log


# ---------------------------------------------------------------------------
# Exportar muestra chica versionada para lab/01_tokenizer y tests
# ---------------------------------------------------------------------------


def export_sample(
    docs: list[Document], dest: Path, target_bytes: int = 120_000
) -> None:
    """Construye una muestra representativa (~120 KB) mezclando prosa, teatro y poesía."""
    by_id = {d.id: d for d in docs}
    parts: list[str] = []

    # 1. ~45 KB de Don Quijote (prosa)
    quijote = by_id.get("gutenberg:pg2000")
    if quijote:
        idx = quijote.text.find("En un lugar de la Mancha")
        if idx == -1:
            idx = 0
        parts.append(quijote.text[idx : idx + 45_000].rsplit("\n\n", 1)[0])

    # 2. ~45 KB de La vida es sueño o primera obra de caldracor (teatro)
    play = by_id.get("caldracor:la-vida-es-sueno")
    if play is None:
        play = next((d for d in docs if d.source == "caldracor"), None)
    if play:
        parts.append(play.text[:45_000].rsplit("\n\n", 1)[0])

    # 3. ~30 KB de sonetos y poesía variada
    poems: list[str] = []
    poems_bytes = 0
    for d in docs:
        if d.genre == "poesia" and d.source == "wikisource":
            size = len(d.text.encode("utf-8"))
            if (
                size > 3_000
            ):  # solo poemas breves (sonetos, canciones), no églogas ni cantos
                continue
            if poems_bytes + size > 30_000:
                break
            poems.append(d.text)
            poems_bytes += size
    if poems:
        parts.append("\n\n".join(poems))

    sample = "\n\n<|endoftext|>\n\n".join(parts)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(sample + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Orquestador principal
# ---------------------------------------------------------------------------


def main() -> None:
    manifest = tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    all_docs: list[Document] = []

    print("Extrayendo y limpiando fuentes...")

    # 1. caldracor
    cal_dir = RAW_DIR / "github" / "caldracor" / "tei"
    if cal_dir.exists():
        cal_docs = [
            d
            for p in sorted(cal_dir.glob("*.xml"))
            if (d := parse_caldracor_xml(p, 10)) is not None
        ]
        print(f"  caldracor:       {len(cal_docs):5d} obras")
        all_docs.extend(cal_docs)

    # 2. estilometria
    est_dir = RAW_DIR / "github" / "estilometria"
    if est_dir.exists():
        est_docs = load_estilometria(est_dir, 5)
        print(f"  estilometria:    {len(est_docs):5d} obras")
        all_docs.extend(est_docs)

    # 6. disco (solo 15th-17th/per-sonnet)
    disco_dir = RAW_DIR / "github" / "disco" / "tei" / "15th-17th" / "per-sonnet"
    if disco_dir.exists():
        disco_docs = [
            d
            for p in sorted(disco_dir.glob("*.xml"))
            if (d := parse_tei_poetry(p, "disco", 7)) is not None
        ]
        print(f"  disco (XV-XVII): {len(disco_docs):5d} sonetos")
        all_docs.extend(disco_docs)

    # 7. gutenberg
    gb_docs = load_gutenberg(manifest, 9)
    print(f"  gutenberg:       {len(gb_docs):5d} libros")
    all_docs.extend(gb_docs)

    # 8. wikisource (obras en prosa + poesía por autor)
    ws_docs = load_wikisource(manifest)
    print(f"  wikisource:      {len(ws_docs):5d} obras")
    all_docs.extend(ws_docs)
    poet_docs, rejected = load_wikisource_poets(manifest)
    print(
        f"  wikisource poes: {len(poet_docs):5d} poemas ({len(rejected)} páginas ajenas descartadas)"
    )
    all_docs.extend(poet_docs)

    # 9. archive.org (OCR)
    ia_docs = load_archive(manifest)
    print(f"  archive.org:     {len(ia_docs):5d} obras")
    all_docs.extend(ia_docs)

    print(f"\nTotal bruto extraído: {len(all_docs)} documentos. Deduplicando...")
    kept, dedup_log = deduplicate(all_docs)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = PROCESSED_DIR / "siglo_de_oro.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for doc in kept:
            rec = asdict(doc)
            rec.pop("priority", None)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    dedup_path = PROCESSED_DIR / "dedup_log.json"
    dedup_path.write_text(
        json.dumps(dedup_log, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sample_path = SAMPLES_DIR / "siglo_de_oro_sample.txt"
    export_sample(kept, sample_path)

    total_bytes = sum(len(d.text.encode("utf-8")) for d in kept)
    total_words = sum(len(d.text.split()) for d in kept)
    print(
        f"Listo: {len(kept)} documentos únicos ({len(dedup_log)} duplicados descartados)\n"
        f"  Volumen texto limpio: {total_bytes / (1024 * 1024):.2f} MB | {total_words:,} palabras\n"
        f"  Salida JSONL:         {out_jsonl.relative_to(ROOT)}\n"
        f"  Log deduplicación:    {dedup_path.relative_to(ROOT)}\n"
        f"  Muestra lab/tests:    {sample_path.relative_to(ROOT)} ({sample_path.stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()
