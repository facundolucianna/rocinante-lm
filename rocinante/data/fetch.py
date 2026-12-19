"""Descarga reproducible y cacheada del corpus Capa 1 (Siglo de Oro) a data/raw/.

Uso:
    uv run python -m rocinante.data.fetch
    uv run python -m rocinante.data.fetch --force
    uv run python -m rocinante.data.fetch --only github
    uv run python -m rocinante.data.fetch --only gutenberg
    uv run python -m rocinante.data.fetch --only wikisource
    uv run python -m rocinante.data.fetch --only archive
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "data" / "sources.toml"
RAW_DIR = ROOT / "data" / "raw"

USER_AGENT = "rocinante-lm/0.1 (research corpus builder)"


def fetch_github_repo(entry: dict, force: bool = False) -> None:
    repo_id = entry["id"]
    url = entry["url"]
    dest = RAW_DIR / "github" / repo_id

    if dest.exists() and not force:
        print(f"  [skip] github/{repo_id} ya existe")
        return

    if dest.exists() and force:
        shutil.rmtree(dest)

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [clone] {repo_id} <- {url}")
    subprocess.run(
        ["git", "clone", "--depth", "1", "--quiet", url, str(dest)],
        check=True,
    )


def download_gutenberg_text(book_id: int) -> bytes:
    urls = [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
    ]
    last_err: Exception | None = None
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code == 404:
                continue
            time.sleep(1.0)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last_err = e
            time.sleep(1.0)
    raise RuntimeError(f"No se pudo descargar Gutenberg #{book_id}: {last_err}")


def fetch_gutenberg_book(entry: dict, force: bool = False) -> bool:
    book_id = int(entry["id"])
    dest = RAW_DIR / "gutenberg" / f"pg{book_id}.txt"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    data = download_gutenberg_text(book_id)
    dest.write_bytes(data)
    kb = len(data) / 1024
    print(f"  [ok] pg{book_id}.txt ({kb:.0f} KB) — {entry['author']}: {entry['title']}")
    return True


def _wikisource_api(lang: str, params: dict, retries: int = 5) -> dict:
    """GET a la API de MediaWiki con reintentos (respeta `Retry-After` en HTTP 429)."""
    query = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    url = f"https://{lang}.wikisource.org/w/api.php?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.load(resp)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == retries - 1:
                raise
            wait = float(e.headers.get("Retry-After") or 2 ** (attempt + 1))
            print(f"  [429] Wikisource pide esperar {wait:.0f}s...")
            time.sleep(wait)
    if "error" in data:
        raise RuntimeError(f"Wikisource: {data['error'].get('info')}")
    return data


def _wikisource_pages(
    lang: str, titles: list[str], missing_ok: bool = False
) -> list[dict]:
    """Wikitext + revid de varias páginas, en el orden pedido (lotes de 50 por pedido).

    Sigue redirecciones. Con `missing_ok`, las páginas inexistentes se omiten (los
    índices de autor a veces enlazan poemas todavía sin crear).
    """
    by_title: dict[str, dict] = {}
    alias: dict[str, str] = {}
    for i in range(0, len(titles), 50):
        batch = titles[i : i + 50]
        data = _wikisource_api(
            lang,
            {
                "action": "query",
                "prop": "revisions",
                "rvprop": "ids|content",
                "rvslots": "main",
                "titles": "|".join(batch),
                "redirects": 1,
            },
        )
        q = data["query"]
        for r in q.get("normalized", []) + q.get("redirects", []):
            alias[r["from"]] = r["to"]
        for page in q["pages"]:
            if page.get("missing") or page.get("invalid"):
                if missing_ok:
                    continue
                raise RuntimeError(f"Wikisource: no existe la página {page['title']!r}")
            rev = page["revisions"][0]
            by_title[page["title"]] = {
                "title": page["title"],
                "revid": rev["revid"],
                "wikitext": rev["slots"]["main"]["content"],
            }
        time.sleep(1.0)

    def resolve(t: str) -> str:
        seen = set()
        while t in alias and t not in seen:
            seen.add(t)
            t = alias[t]
        return t

    ordered = [by_title.get(resolve(t)) for t in titles]
    return list({p["title"]: p for p in ordered if p is not None}.values())


def fetch_wikisource_work(entry: dict, force: bool = False) -> bool:
    """Descarga una obra de Wikisource: la página índice y sus subpáginas en orden.

    Guarda el wikitext crudo (con `revid` de cada página, para reproducibilidad) en
    `data/raw/wikisource/<id>.json`; la limpieza del marcado se hace en `clean.py`.
    """
    dest = RAW_DIR / "wikisource" / f"{entry['id']}.json"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return False

    lang = entry.get("lang", "es")
    (index,) = _wikisource_pages(lang, [entry["page"]])
    # Subpáginas enlazadas desde el índice, en orden de aparición y sin repetir
    prefix = re.escape(index["title"]) + "/"
    subpages = list(
        dict.fromkeys(re.findall(rf"\[\[({prefix}[^|\]#]+)", index["wikitext"]))
    )
    if not subpages:
        raise RuntimeError(
            f"Wikisource {entry['page']!r}: el índice no enlaza subpáginas"
        )
    chapters = _wikisource_pages(lang, subpages)

    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {"page": index["title"], "revid": index["revid"], "chapters": chapters}
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    kb = dest.stat().st_size / 1024
    print(
        f"  [ok] {dest.name} ({len(chapters)} capítulos, {kb:.0f} KB) — "
        f"{entry['author']}: {entry['title']}"
    )
    return True


_HEADING_RE = re.compile(r"^(=+)\s*(.*?)\s*=+\s*$")
_LINK_RE = re.compile(r"\[\[([^|\]#]+)")


def _section_links(wikitext: str, sections: list[str] | None) -> list[str]:
    """Enlaces a páginas del espacio principal que aparecen bajo los títulos pedidos.

    Un enlace cuenta si su título de sección o cualquiera de sus ancestros está en
    `sections` (comparación exacta). Sin `sections`, se toman todos los enlaces.
    """
    stack: list[tuple[int, str]] = []
    wanted = set(sections or [])
    links: list[str] = []
    for line in wikitext.splitlines():
        if m := _HEADING_RE.match(line.strip()):
            level = len(m.group(1))
            stack = [(lv, t) for lv, t in stack if lv < level] + [(level, m.group(2))]
            continue
        if sections is not None and not any(t in wanted for _, t in stack):
            continue
        for target in _LINK_RE.findall(line):
            target = target.strip()
            if ":" in target or not target:  # Autor:, Portal:, Archivo:, interwikis...
                continue
            links.append(target[0].upper() + target[1:])
    return list(dict.fromkeys(links))


def _template_body(wikitext: str, name: str) -> str:
    """Texto de la primera plantilla `{{name ...}}` (con llaves anidadas), o ""."""
    m = re.search(r"\{\{\s*" + re.escape(name), wikitext, re.IGNORECASE)
    if not m:
        return ""
    depth, i = 0, m.start()
    while i < len(wikitext):
        if wikitext.startswith("{{", i):
            depth += 1
            i += 2
        elif wikitext.startswith("}}", i):
            depth -= 1
            i += 2
            if depth == 0:
                return wikitext[m.start() : i]
        else:
            i += 1
    return wikitext[m.start() :]


def _child_links(page: dict) -> list[str]:
    """Partes de una obra: subpáginas (`Título/...`) y enlaces de su `{{Índice auxiliar}}`."""
    prefix = re.escape(page["title"]) + "/"
    links = re.findall(rf"\[\[({prefix}[^|\]#]+)", page["wikitext"])
    index = _template_body(page["wikitext"], "Índice auxiliar")
    for target in _LINK_RE.findall(index):
        target = target.strip()
        if target.startswith(
            "/"
        ):  # enlace relativo: [[/I|I]] = subpágina de esta página
            target = page["title"] + target.rstrip("/")
        if ":" not in target:
            links.append(target)
    return list(dict.fromkeys(links))


def _render_html(lang: str, title: str) -> str:
    """HTML renderizado de una página (resuelve la transclusión desde `Página:`)."""
    data = _wikisource_api(
        lang,
        {
            "action": "parse",
            "page": title,
            "prop": "text",
            "disablelimitreport": 1,
            "disableeditsection": 1,
        },
    )
    time.sleep(1.0)
    return data["parse"]["text"]


def _prefix_pages(lang: str, prefix: str) -> list[str]:
    titles: list[str] = []
    cont: dict = {}
    while True:
        data = _wikisource_api(
            lang,
            {
                "action": "query",
                "list": "allpages",
                "apprefix": prefix,
                "apnamespace": 0,
                "aplimit": 500,
                **cont,
            },
        )
        titles += [p["title"] for p in data["query"]["allpages"]]
        if "continue" not in data:
            return titles
        cont = {"apcontinue": data["continue"]["apcontinue"]}


def fetch_wikisource_poet(entry: dict, force: bool = False) -> bool:
    """Descarga la poesía de un autor de Wikisource.

    Junta: los enlaces de su página `Autor:` bajo las secciones listadas en `sections`,
    las obras de `works` y las páginas cuyo título empieza con algún `prefixes`.
    Las obras con subpáginas (p. ej. "Rimas (Lope de Vega)") se expanden un nivel.
    Guarda el wikitext crudo con `revid` en `data/raw/wikisource/<id>.json`.
    """
    dest = RAW_DIR / "wikisource" / f"{entry['id']}.json"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return False

    lang = entry.get("lang", "es")
    titles: list[str] = []
    if author_page := entry.get("author_page"):
        (author,) = _wikisource_pages(lang, [author_page])
        titles += _section_links(author["wikitext"], entry.get("sections"))
    titles += entry.get("works", [])
    for prefix in entry.get("prefixes", []):
        titles += _prefix_pages(lang, prefix)
    titles = list(dict.fromkeys(titles))

    pages = _wikisource_pages(lang, titles, missing_ok=True)
    # Obras divididas en partes: expandir hasta 3 niveles (obra -> parte -> canto)
    seen = {p["title"] for p in pages}
    frontier = pages
    for _ in range(3):
        children = [t for p in frontier for t in _child_links(p) if t not in seen]
        if not children:
            break
        frontier = _wikisource_pages(
            lang, list(dict.fromkeys(children)), missing_ok=True
        )
        seen |= {p["title"] for p in frontier} | set(children)
        pages += frontier
    # El texto de las páginas que transcluyen desde el espacio Página: solo existe renderizado
    for page in pages:
        if "<pages" in page["wikitext"]:
            page["html"] = _render_html(lang, page["title"])

    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {"author_page": author_page, "pages": pages}
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  [ok] {dest.name} ({len(pages)} páginas) — {entry['author']}")
    return True


def fetch_archive_text(entry: dict, force: bool = False) -> bool:
    """Descarga el texto OCR (`_djvu.txt`) de un ítem de Internet Archive."""
    ident = entry["identifier"]
    dest = RAW_DIR / "archive" / f"{ident}_djvu.txt"
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return False
    url = f"https://archive.org/download/{ident}/{ident}_djvu.txt"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    # archive.org redirige a un nodo de datos distinto en cada pedido; alguno puede
    # estar caído, así que se reintenta
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            break
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
            time.sleep(3.0 * (attempt + 1))
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(
        f"  [ok] {dest.name} ({len(data) / 1024:.0f} KB) — {entry['author']}: {entry['title']}"
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Descarga las fuentes crudas de Capa 1."
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-descarga aunque ya exista."
    )
    parser.add_argument(
        "--only",
        choices=["all", "github", "gutenberg", "wikisource", "archive"],
        default="all",
        help="Filtra qué tipo de fuente descargar.",
    )
    args = parser.parse_args()

    manifest = tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    if args.only in ("all", "github"):
        repos = manifest.get("github", [])
        print(f"=== GitHub ({len(repos)} repos) ===")
        for entry in repos:
            fetch_github_repo(entry, force=args.force)

    if args.only in ("all", "gutenberg"):
        books = manifest.get("gutenberg", [])
        print(f"\n=== Project Gutenberg ({len(books)} obras) ===")
        downloaded = 0
        skipped = 0
        failed: list[tuple[int, str]] = []
        for entry in books:
            try:
                did_dl = fetch_gutenberg_book(entry, force=args.force)
                if did_dl:
                    downloaded += 1
                    time.sleep(0.35)
                else:
                    skipped += 1
            except (RuntimeError, OSError) as e:
                print(f"  [ERROR] #{entry['id']} ({entry['title']}): {e}")
                failed.append((int(entry["id"]), str(e)))
        print(
            f"Resumen Gutenberg: {downloaded} descargados, {skipped} ya cacheados, {len(failed)} errores."
        )
        if failed:
            raise SystemExit(1)

    if args.only in ("all", "wikisource"):
        works = manifest.get("wikisource", [])
        print(f"\n=== Wikisource ({len(works)} obras) ===")
        for entry in works:
            if not fetch_wikisource_work(entry, force=args.force):
                print(f"  [skip] wikisource/{entry['id']} ya existe")
        poets = manifest.get("wikisource_poet", [])
        print(f"\n=== Wikisource: poesía ({len(poets)} autores) ===")
        for entry in poets:
            if not fetch_wikisource_poet(entry, force=args.force):
                print(f"  [skip] wikisource/{entry['id']} ya existe")

    if args.only in ("all", "archive"):
        items = manifest.get("archive", [])
        print(f"\n=== Internet Archive ({len(items)} obras) ===")
        for entry in items:
            if not fetch_archive_text(entry, force=args.force):
                print(f"  [skip] archive/{entry['identifier']} ya existe")

    print("\nDescarga completada.")


if __name__ == "__main__":
    main()
