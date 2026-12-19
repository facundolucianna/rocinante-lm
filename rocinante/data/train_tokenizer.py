"""Entrena el tokenizador oficial BPE de Rocinante sobre el corpus limpio.

Usa el motor Rust `rocinante_bpe` sobre `data/processed/siglo_de_oro.jsonl` y
guarda el artefacto en `data/processed/tokenizer.json`.

Por defecto entrena un vocabulario total de 16.384 tokens:
  - 256 bytes base UTF-8 (IDs 0..255)
  - 16.127 merges BPE     (IDs 256..16382)
  - 1 token especial      (`<|endoftext|>` -> ID 16383)

Uso:
    uv run python -m rocinante.data.train_tokenizer
    uv run python -m rocinante.data.train_tokenizer --vocab-size 16384
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from rocinante_bpe import DEFAULT_PATTERN, Tokenizer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "data" / "processed" / "siglo_de_oro.jsonl"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "tokenizer.json"

EOT_TOKEN = "<|endoftext|>"
SPECIAL_TOKENS = (EOT_TOKEN,)


def train_official_tokenizer(
    corpus_path: Path = DEFAULT_CORPUS,
    output_path: Path = DEFAULT_OUTPUT,
    vocab_size: int = 16_384,
    pattern: str = DEFAULT_PATTERN,
) -> Tokenizer:
    if not corpus_path.exists():
        raise SystemExit(
            f"No existe {corpus_path}. Ejecutá primero: uv run python -m rocinante.data.clean"
        )

    bpe_vocab_size = vocab_size - len(SPECIAL_TOKENS)
    if bpe_vocab_size < 256:
        raise ValueError(
            f"vocab_size ({vocab_size}) debe ser >= {256 + len(SPECIAL_TOKENS)}"
        )

    t0 = time.perf_counter()
    tok = Tokenizer(pattern=pattern)
    tok.train_from_jsonl(corpus_path, vocab_size=bpe_vocab_size)
    tok.register_special_tokens(
        {name: bpe_vocab_size + i for i, name in enumerate(SPECIAL_TOKENS)}
    )
    elapsed = time.perf_counter() - t0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(output_path)

    print(f"Tokenizador guardado en: {output_path.relative_to(ROOT)}")
    print(
        f"  Vocabulario total: {tok.vocab_size:,} "
        f"(256 bytes + {len(tok.merges):,} merges + {len(tok.special_tokens)} especial)"
    )
    print(f"  Tokens especiales: {tok.special_tokens}")
    print(
        f"  Compresión corpus: {1 / max(tok.compression_ratio, 1e-9):.2f}x "
        f"({tok.compression_ratio * 100:.2f}% del tamaño en bytes)"
    )
    print(f"  Tiempo de entrenamiento: {elapsed:.2f}s")

    return tok


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrena el tokenizador oficial BPE de Rocinante en Rust."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=DEFAULT_CORPUS,
        help=f"Ruta al corpus JSONL (default: {DEFAULT_CORPUS.relative_to(ROOT)}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Ruta de salida del JSON (default: {DEFAULT_OUTPUT.relative_to(ROOT)}).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=16_384,
        help="Tamaño total del vocabulario incluyendo tokens especiales (default: 16384).",
    )
    args = parser.parse_args()

    train_official_tokenizer(
        corpus_path=args.corpus,
        output_path=args.output,
        vocab_size=args.vocab_size,
    )


if __name__ == "__main__":
    main()
