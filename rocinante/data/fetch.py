"""Descarga reproducible y cacheada del corpus Capa 1 (Siglo de Oro) a data/raw/.

Uso:
    uv run python -m rocinante.data.fetch
    uv run python -m rocinante.data.fetch --force
    uv run python -m rocinante.data.fetch --only github
    uv run python -m rocinante.data.fetch --only gutenberg
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import time
import tomllib
import urllib.error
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga las fuentes crudas de Capa 1.")
    parser.add_argument("--force", action="store_true", help="Re-descarga aunque ya exista.")
    parser.add_argument(
        "--only",
        choices=["all", "github", "gutenberg"],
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
        print(f"Resumen Gutenberg: {downloaded} descargados, {skipped} ya cacheados, {len(failed)} errores.")
        if failed:
            raise SystemExit(1)

    print("\nDescarga completada.")


if __name__ == "__main__":
    main()
