"""Tokeniza el corpus limpio y exporta splits binarios `uint16` (memmap-ready).

Lee `data/processed/siglo_de_oro.jsonl` y `data/processed/tokenizer.json`,
hace un split reproducible por obra completa estratificado por género y
balanceado por bytes (por defecto 90% train / 5% val / 5% test), inserta
`<|endoftext|>` al final de cada obra y escribe:

  - data/processed/train.bin
  - data/processed/val.bin
  - data/processed/test.bin
  - data/processed/dataset_meta.json   (stats exactos de bytes/tokens para BPB)

Los archivos `.bin` son arreglos crudos little-endian `uint16`, listos para
abrirse con `np.memmap(path, dtype=np.uint16, mode="r")`.

Uso:
    uv run python -m rocinante.data.prepare
    uv run python -m rocinante.data.prepare --val-ratio 0.05 --test-ratio 0.05 --seed 42
"""

from __future__ import annotations

import argparse
import array
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rocinante_bpe import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "data" / "processed" / "siglo_de_oro.jsonl"
DEFAULT_TOKENIZER = ROOT / "data" / "processed" / "tokenizer.json"
DEFAULT_OUT_DIR = ROOT / "data" / "processed"

EOT_TOKEN = "<|endoftext|>"
UINT16_MAX = 65_535
ENCODE_BATCH_SIZE = 256


@dataclass(frozen=True)
class CorpusDoc:
    id: str
    genre: str
    author: str
    title: str
    text: str
    n_bytes: int


def load_corpus_jsonl(path: Path) -> list[CorpusDoc]:
    """Carga documentos desde un JSONL limpio (1 obra por línea)."""
    docs: list[CorpusDoc] = []
    with open(path, encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text")
            if not isinstance(text, str):
                raise TypeError(
                    f"Línea {line_no} de {path} sin campo 'text' de tipo str"
                )
            docs.append(
                CorpusDoc(
                    id=str(row.get("id", f"doc:{line_no}")),
                    genre=str(row.get("genre", "unknown")),
                    author=str(row.get("author", "")),
                    title=str(row.get("title", "")),
                    text=text,
                    n_bytes=len(text.encode("utf-8")),
                )
            )
    return docs


def stratified_split_docs(
    docs: list[CorpusDoc],
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, list[CorpusDoc]]:
    """Split reproducible por obra completa, estratificado por género y balanceado en bytes.

    Cada obra queda íntegramente en un único split (`train`, `val` o `test`) para
    evitar fuga de texto entre splits. Los géneros con menos de 3 obras van completos
    a `train`. Al final se mezclan las obras dentro de cada split para intercalar
    géneros y autores.
    """
    if not (0.0 <= val_ratio < 1.0 and 0.0 <= test_ratio < 1.0):
        raise ValueError("val_ratio y test_ratio deben estar en [0, 1)")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio debe ser < 1.0")

    by_genre: dict[str, list[CorpusDoc]] = defaultdict(list)
    for doc in docs:
        by_genre[doc.genre].append(doc)

    rng = random.Random(seed)
    splits: dict[str, list[CorpusDoc]] = {"train": [], "val": [], "test": []}

    for genre in sorted(by_genre):
        g_docs = sorted(by_genre[genre], key=lambda d: d.id)
        rng.shuffle(g_docs)

        # Si hay muy pocas obras en el género, van todas a train
        if len(g_docs) < 3 or (val_ratio == 0.0 and test_ratio == 0.0):
            splits["train"].extend(g_docs)
            continue

        total_bytes = sum(d.n_bytes for d in g_docs)
        target_val = total_bytes * val_ratio
        target_test = total_bytes * test_ratio

        val_docs: list[CorpusDoc] = []
        test_docs: list[CorpusDoc] = []
        train_docs: list[CorpusDoc] = []
        val_bytes = 0
        test_bytes = 0

        for doc in g_docs:
            # Evitar que un único documento gigante (ej. Quijote 2.2 MB) desbalancee val/test
            if (
                val_ratio > 0.0
                and val_bytes < target_val
                and doc.n_bytes <= target_val * 1.15
                and val_bytes + doc.n_bytes <= target_val * 1.35
            ):
                val_docs.append(doc)
                val_bytes += doc.n_bytes
            elif (
                test_ratio > 0.0
                and test_bytes < target_test
                and doc.n_bytes <= target_test * 1.15
                and test_bytes + doc.n_bytes <= target_test * 1.35
            ):
                test_docs.append(doc)
                test_bytes += doc.n_bytes
            else:
                train_docs.append(doc)

        # Garantizar al menos 1 obra en val/test si se pidió > 0 y hay suficientes obras
        if val_ratio > 0.0 and not val_docs and len(train_docs) >= 2:
            smallest = min(range(len(train_docs)), key=lambda i: train_docs[i].n_bytes)
            val_docs.append(train_docs.pop(smallest))
        if test_ratio > 0.0 and not test_docs and len(train_docs) >= 2:
            smallest = min(range(len(train_docs)), key=lambda i: train_docs[i].n_bytes)
            test_docs.append(train_docs.pop(smallest))

        splits["train"].extend(train_docs)
        splits["val"].extend(val_docs)
        splits["test"].extend(test_docs)

    # Mezclar el orden de las obras dentro de cada split (intercala géneros/autores)
    for split_docs in splits.values():
        rng.shuffle(split_docs)

    return splits


def _write_uint16_split(
    docs: list[CorpusDoc],
    tok: Tokenizer,
    eot_id: int,
    out_path: Path,
) -> dict[str, Any]:
    """Tokeniza las obras en paralelo con `encode_batch` y escribe un `.bin` uint16 LE."""
    total_tokens = 0
    total_bytes = 0
    by_genre: dict[str, dict[str, int | float]] = defaultdict(
        lambda: {"docs": 0, "bytes": 0, "tokens": 0}
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for start in range(0, len(docs), ENCODE_BATCH_SIZE):
            batch_docs = docs[start : start + ENCODE_BATCH_SIZE]
            # allowed_special=None para que texto crudo nunca dispare especiales por accidente
            encoded_batch = tok.encode_batch(
                [d.text for d in batch_docs],
                allowed_special=None,
            )

            buf = array.array("H")
            for doc, ids in zip(batch_docs, encoded_batch, strict=True):
                buf.extend(ids)
                buf.append(eot_id)

                n_toks = len(ids) + 1
                total_tokens += n_toks
                total_bytes += doc.n_bytes

                g = by_genre[doc.genre]
                g["docs"] = int(g["docs"]) + 1
                g["bytes"] = int(g["bytes"]) + doc.n_bytes
                g["tokens"] = int(g["tokens"]) + n_toks

            if sys.byteorder != "little":
                buf.byteswap()
            buf.tofile(f)

    genre_summary: dict[str, dict[str, int | float]] = {}
    for genre, stats in sorted(by_genre.items()):
        g_bytes = int(stats["bytes"])
        g_toks = int(stats["tokens"])
        genre_summary[genre] = {
            "docs": int(stats["docs"]),
            "bytes": g_bytes,
            "tokens": g_toks,
            "bytes_per_token": round(g_bytes / max(1, g_toks), 4),
        }

    return {
        "file": out_path.name,
        "docs": len(docs),
        "bytes": total_bytes,
        "tokens": total_tokens,
        "bytes_per_token": round(total_bytes / max(1, total_tokens), 4),
        "by_genre": genre_summary,
    }


def prepare_dataset(
    corpus_path: Path = DEFAULT_CORPUS,
    tokenizer_path: Path = DEFAULT_TOKENIZER,
    out_dir: Path = DEFAULT_OUT_DIR,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    if not corpus_path.exists():
        raise SystemExit(
            f"No existe {corpus_path}. Ejecutá primero: uv run python -m rocinante.data.clean"
        )
    if not tokenizer_path.exists():
        raise SystemExit(
            f"No existe {tokenizer_path}. Ejecutá primero: uv run python -m rocinante.data.train_tokenizer"
        )

    t0 = time.perf_counter()
    tok = Tokenizer.load(tokenizer_path)

    if tok.vocab_size > UINT16_MAX + 1:
        raise ValueError(
            f"vocab_size={tok.vocab_size} excede uint16 (máx {UINT16_MAX + 1})"
        )
    if EOT_TOKEN not in tok.special_tokens:
        raise ValueError(
            f"El tokenizador en {tokenizer_path} no registra {EOT_TOKEN!r}"
        )
    eot_id = tok.special_tokens[EOT_TOKEN]

    docs = load_corpus_jsonl(corpus_path)
    splits = stratified_split_docs(
        docs, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    split_meta: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "val", "test"):
        out_bin = out_dir / f"{split_name}.bin"
        split_meta[split_name] = _write_uint16_split(
            splits[split_name], tok, eot_id, out_bin
        )

    elapsed = time.perf_counter() - t0
    total_bytes = sum(s["bytes"] for s in split_meta.values())
    total_tokens = sum(s["tokens"] for s in split_meta.values())

    meta: dict[str, Any] = {
        "dtype": "uint16",
        "byteorder": "little",
        "vocab_size": tok.vocab_size,
        "eot_token": EOT_TOKEN,
        "eot_id": eot_id,
        "seed": seed,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "total_docs": len(docs),
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "bytes_per_token": round(total_bytes / max(1, total_tokens), 4),
        "splits": split_meta,
        "val_doc_ids": [d.id for d in splits["val"]],
        "test_doc_ids": [d.id for d in splits["test"]],
    }

    meta_path = out_dir / "dataset_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Dataset binario generado en: {out_dir} ({elapsed:.2f}s)")
    print(
        f"  Total: {len(docs):,} obras | {total_bytes / 1e6:.2f} MB | "
        f"{total_tokens:,} tokens ({meta['bytes_per_token']:.2f} B/tok)"
    )
    for split_name in ("train", "val", "test"):
        s = split_meta[split_name]
        pct_tok = 100.0 * s["tokens"] / max(1, total_tokens)
        size_mb = (s["tokens"] * 2) / (1024 * 1024)
        print(
            f"  {split_name:5s}: {s['docs']:4d} obras | {s['tokens']:10,d} tokens "
            f"({pct_tok:5.2f}%) | {size_mb:5.2f} MB uint16 | {s['bytes_per_token']:.2f} B/tok"
        )

    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera train.bin, val.bin y test.bin (uint16) desde el corpus JSONL."
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_dataset(
        corpus_path=args.corpus,
        tokenizer_path=args.tokenizer,
        out_dir=args.out_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
