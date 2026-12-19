"""Tests unitarios y de equivalencia entre el lab Python y el motor Rust `rocinante_bpe`."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from rocinante_bpe import DEFAULT_PATTERN as RUST_DEFAULT_PATTERN
from rocinante_bpe import Tokenizer as RustTokenizer

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "samples" / "siglo_de_oro_sample.txt"


def _load_lab_tokenizer_module():
    module_path = ROOT / "lab" / "01_tokenizer" / "tokenizer.py"
    spec = importlib.util.spec_from_file_location("lab_tokenizer_eq", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_LAB_MOD = _load_lab_tokenizer_module()
LabTokenizer = _LAB_MOD.Tokenizer
LAB_DEFAULT_PATTERN = _LAB_MOD.DEFAULT_PATTERN


def test_default_pattern_matches_lab() -> None:
    assert RUST_DEFAULT_PATTERN == LAB_DEFAULT_PATTERN


def test_cross_load_python_to_rust_bit_exact_equivalence(tmp_path: Path) -> None:
    """Un modelo entrenado en Python y cargado en Rust debe encodear/decodear bit a bit igual."""
    corpus = SAMPLE_PATH.read_text(encoding="utf-8")[:25_000]
    py_tok = LabTokenizer()
    py_tok.train(corpus, vocab_size=400)
    py_tok.register_special_tokens({"<|endoftext|>": 400, "<|bos|>": 401})

    model_path = tmp_path / "from_python.json"
    py_tok.save(model_path)
    rs_tok = RustTokenizer.load(model_path)

    assert rs_tok.pattern == py_tok.pattern
    assert rs_tok.merges == py_tok.merges
    assert rs_tok.vocab == py_tok.vocab
    assert rs_tok.special_tokens == py_tok.special_tokens
    assert rs_tok.inverse_special_tokens == py_tok.inverse_special_tokens

    probes = [
        "",
        "a",
        "En un lugar de la Mancha, ¿cómo vivía un hidalgo? —dijo—",
        "¿y teniendo yo más alma,\ntengo menos libertad?\n\nCapítulo II.",
        "Python 3.12 🚀 ¡hola! 1605 1234567 café 日本語",
        "<|bos|>Mancha,<|endoftext|><|bos|>hidalgo?<|endoftext|>",
        "   \n\n  espacios   múltiples\t\n",
    ]
    allowed = {"<|endoftext|>", "<|bos|>"}

    for text in probes:
        py_ord = py_tok.encode(text)
        rs_ord = rs_tok.encode(text)
        assert rs_ord == py_ord, f"Diferencia en encode ordinary para {text!r}"
        assert rs_tok.decode(rs_ord) == py_tok.decode(py_ord) == text

        py_sp = py_tok.encode(text, allowed_special=allowed)
        rs_sp = rs_tok.encode(text, allowed_special=allowed)
        assert rs_sp == py_sp, f"Diferencia en encode special para {text!r}"
        assert rs_tok.decode(rs_sp) == py_tok.decode(py_sp) == text

    # encode_batch paralelo coincide con encode individual
    assert rs_tok.encode_batch(probes, allowed_special=allowed) == [
        rs_tok.encode(t, allowed_special=allowed) for t in probes
    ]


def test_cross_load_rust_to_python_bit_exact_equivalence(tmp_path: Path) -> None:
    """Un modelo entrenado en Rust y cargado en Python debe encodear/decodear bit a bit igual."""
    corpus = SAMPLE_PATH.read_text(encoding="utf-8")
    rs_tok = RustTokenizer()
    rs_tok.train(corpus, vocab_size=600)
    rs_tok.register_special_tokens({"<|endoftext|>": 600, "<|bos|>": 601})

    model_path = tmp_path / "from_rust.json"
    rs_tok.save(model_path)
    py_tok = LabTokenizer.load(model_path)

    assert py_tok.pattern == rs_tok.pattern
    assert py_tok.merges == rs_tok.merges
    assert py_tok.vocab == rs_tok.vocab
    assert py_tok.special_tokens == rs_tok.special_tokens

    sample = (
        "<|bos|>En un lugar de la Mancha, de cuyo nombre no quiero acordarme, "
        "¿cómo vivía un hidalgo? —dijo— 1605 🚀<|endoftext|>"
    )
    allowed = {"<|bos|>", "<|endoftext|>"}
    assert rs_tok.encode(sample, allowed_special=allowed) == py_tok.encode(
        sample, allowed_special=allowed
    )
    assert rs_tok.decode(rs_tok.encode(sample, allowed_special=allowed)) == sample


def test_rust_train_from_texts_and_jsonl(tmp_path: Path) -> None:
    docs = [
        "En un lugar de la Mancha, de cuyo nombre no quiero acordarme.",
        "¿Y teniendo yo más alma, tengo menos libertad?",
        "En un lugar de la Mancha vivía un hidalgo de los de lanza en astillero.",
    ]
    jsonl_path = tmp_path / "mini.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        f.writelines(
            json.dumps({"id": i, "text": d}, ensure_ascii=False) + "\n"
            for i, d in enumerate(docs)
        )

    t_texts = RustTokenizer()
    t_texts.train_from_texts(docs, vocab_size=290)

    t_jsonl = RustTokenizer()
    t_jsonl.train_from_jsonl(jsonl_path, vocab_size=290)

    assert t_texts.merges == t_jsonl.merges
    assert t_texts.vocab == t_jsonl.vocab
    assert t_texts.vocab_size == 290
    assert 0.0 < t_texts.compression_ratio < 1.0


def test_rust_error_cases() -> None:
    tok = RustTokenizer()
    with pytest.raises(ValueError, match="vocab_size"):
        tok.train("hola", vocab_size=100)

    with pytest.raises(ValueError, match="invalid token id"):
        tok.decode([9999])

    assert tok.decode([195]) == "\ufffd"

    with pytest.raises(ValueError, match="regex"):
        RustTokenizer(pattern="[unclosed")


@pytest.mark.parametrize(("n_chars", "vocab_size"), [(20_000, 600), (None, 1000)])
def test_train_python_and_rust_learn_identical_merges(
    n_chars: int | None, vocab_size: int
) -> None:
    """Ambos motores deben desempatar igual (par lexicográficamente menor)."""
    corpus = SAMPLE_PATH.read_text(encoding="utf-8")[:n_chars]
    py_tok = LabTokenizer()
    py_tok.train(corpus, vocab_size=vocab_size)
    rs_tok = RustTokenizer()
    rs_tok.train(corpus, vocab_size=vocab_size)

    assert list(py_tok.merges.items()) == list(rs_tok.merges.items())
    assert py_tok.vocab == rs_tok.vocab
    assert py_tok.compression_ratio == pytest.approx(rs_tok.compression_ratio)


@pytest.mark.parametrize("impl", [LabTokenizer, RustTokenizer], ids=["python", "rust"])
def test_special_tokens_longest_match_wins(impl) -> None:
    tok = impl()
    tok.register_special_tokens({"<|end|>": 300, "<|end|>x": 301})
    allowed = {"<|end|>", "<|end|>x"}

    assert tok.encode("<|end|>x", allowed_special=allowed) == [301]
    assert tok.encode("<|end|>y", allowed_special=allowed) == [300, ord("y")]


@pytest.mark.parametrize("impl", [LabTokenizer, RustTokenizer], ids=["python", "rust"])
def test_special_token_id_validation(impl) -> None:
    tok = impl()
    tok.train("En un lugar de la Mancha " * 50, vocab_size=270)

    with pytest.raises(ValueError, match="vocabulario BPE"):
        tok.register_special_tokens({"<|endoftext|>": 260})
    with pytest.raises(ValueError, match="comparten el ID"):
        tok.register_special_tokens({"<|a|>": 300, "<|b|>": 300})
    with pytest.raises(ValueError, match="vacío"):
        tok.register_special_tokens({"": 300})
    assert tok.special_tokens == {}  # un fallo no deja estado a medias

    tok.register_special_tokens({"<|endoftext|>": 270})
    with pytest.raises(ValueError, match="vocabulario BPE"):
        tok.train("hola", vocab_size=300)


@pytest.mark.parametrize("impl", [LabTokenizer, RustTokenizer], ids=["python", "rust"])
def test_vocab_size_covers_gap_when_training_stops_early(impl) -> None:
    tok = impl()
    tok.train("ab", vocab_size=300)  # solo 1 merge posible
    assert len(tok.vocab) == 257
    tok.register_special_tokens({"<|endoftext|>": 299})
    assert tok.vocab_size == 300


def test_load_rejects_colliding_special_token(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "pattern": RUST_DEFAULT_PATTERN,
                "special_tokens": {"<|endoftext|>": 256},
                "merges": [[97, 98, 256]],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="vocabulario BPE"):
        RustTokenizer.load(path)
    with pytest.raises(ValueError, match="vocabulario BPE"):
        LabTokenizer.load(path)


@pytest.mark.parametrize(
    ("bad_line", "match"),
    [
        ('{"id": 1, "titulo": "sin texto"}', r"línea 2: falta el campo de texto"),
        ('{"id": 1, "text": null}', r"línea 2: falta el campo de texto"),
        ('{"id": 1, "text": "roto"', r"línea 2"),
    ],
)
def test_train_from_jsonl_fails_loudly_on_bad_lines(
    tmp_path: Path, bad_line: str, match: str
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(
        '{"id": 0, "text": "En un lugar de la Mancha"}\n' + bad_line + "\n\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=match):
        RustTokenizer().train_from_jsonl(path, vocab_size=300)
