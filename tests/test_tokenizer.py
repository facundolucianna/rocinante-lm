"""Tests unitarios para el tokenizador BPE del laboratorio (lab/01_tokenizer/tokenizer.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "samples" / "siglo_de_oro_sample.txt"


def _load_tokenizer_module():
    module_path = ROOT / "lab" / "01_tokenizer" / "tokenizer.py"
    spec = importlib.util.spec_from_file_location("lab_tokenizer", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MOD = _load_tokenizer_module()
Tokenizer = _MOD.Tokenizer
DEFAULT_PATTERN = _MOD.DEFAULT_PATTERN


@pytest.fixture(scope="module")
def quixote_tokenizer():
    """Tokenizador entrenado sobre un fragmento del Quijote con tokens especiales."""
    text = SAMPLE_PATH.read_text(encoding="utf-8")[:20_000]
    tok = Tokenizer()
    tok.train(text, vocab_size=320)
    tok.register_special_tokens({"<|endoftext|>": 320, "<|bos|>": 321})
    return tok


class TestBaseBytesAndDecode:
    def test_empty_string_roundtrip(self) -> None:
        tok = Tokenizer()
        assert tok.encode("") == []
        assert tok.decode([]) == ""

    @pytest.mark.parametrize(
        "text",
        [
            "a",
            "En un lugar de la Mancha",
            "¿Cómo vivía un hidalgo? —dijo— ¡ñandú, pingüino!",
            "«Apenas había el rubicundo Apolo…»\n\nCapítulo II.",
            "Python 3.12 🚀 café 日本語",
        ],
    )
    def test_untrained_utf8_roundtrip(self, text: str) -> None:
        tok = Tokenizer()
        ids = tok.encode(text)
        assert ids == list(text.encode("utf-8"))
        assert tok.decode(ids) == text

    def test_decode_invalid_utf8_bytes_replaces_without_crashing(self) -> None:
        tok = Tokenizer()
        # Primer byte de un carácter UTF-8 de 2 bytes sin su continuación
        assert tok.decode([195]) == "\ufffd"

    def test_decode_unknown_token_id_raises(self) -> None:
        tok = Tokenizer()
        with pytest.raises(ValueError, match="invalid token id"):
            tok.decode([9999])


class TestMergePrimitive:
    def test_merge_banana(self) -> None:
        tok = Tokenizer()
        assert tok._merge([98, 97, 110, 97, 110, 97], (97, 110), 256) == [
            98,
            256,
            256,
            97,
        ]

    def test_merge_overlapping_runs(self) -> None:
        tok = Tokenizer()
        assert tok._merge([1, 1, 1], (1, 1), 256) == [256, 1]
        assert tok._merge([1, 1, 1, 1], (1, 1), 256) == [256, 256]

    def test_merge_edge_cases(self) -> None:
        tok = Tokenizer()
        assert tok._merge([], (1, 2), 256) == []
        assert tok._merge([42], (42, 42), 256) == [42]
        assert tok._merge([1, 2, 3], (4, 5), 256) == [1, 2, 3]


class TestTrainingAndPreTokenization:
    def test_vocab_size_below_256_raises(self) -> None:
        tok = Tokenizer()
        with pytest.raises(AssertionError):
            tok.train("hola mundo", vocab_size=200)

    def test_train_empty_text_does_not_crash(self) -> None:
        tok = Tokenizer()
        tok.train("", vocab_size=300)
        assert tok.merges == {}
        assert tok.compression_ratio == 0.0
        assert len(tok.vocab) == 256

    def test_train_learns_merges_and_compresses(self, quixote_tokenizer) -> None:
        assert len(quixote_tokenizer.merges) == 320 - 256
        assert len(quixote_tokenizer.vocab) == 320
        assert 0.0 < quixote_tokenizer.compression_ratio < 0.7

        # Cada token aprendido debe coincidir con la concatenación de sus padres
        for (p0, p1), idx in quixote_tokenizer.merges.items():
            assert quixote_tokenizer.vocab[idx] == (
                quixote_tokenizer.vocab[p0] + quixote_tokenizer.vocab[p1]
            )

    @pytest.mark.parametrize(
        "text",
        [
            "En un lugar de la Mancha, ¿cómo vivía un hidalgo? —dijo—",
            "¿y teniendo yo más alma,\ntengo menos libertad?",
            "Python 3.12 🚀 ¡hola! 1605",
            "   \n\n  espacios   múltiples\n",
        ],
    )
    def test_trained_roundtrip(self, quixote_tokenizer, text: str) -> None:
        ids = quixote_tokenizer.encode(text)
        assert quixote_tokenizer.decode(ids) == text

    def test_regex_never_merges_letters_with_punctuation(
        self, quixote_tokenizer
    ) -> None:
        for idx, token_bytes in quixote_tokenizer.vocab.items():
            if idx < 256:
                continue
            token_str = token_bytes.decode("utf-8", errors="ignore")
            has_letter = any(ch.isalpha() for ch in token_str)
            has_punct = any(ch in ",.;:?!¿¡—«»" for ch in token_str)
            assert not (has_letter and has_punct), (
                f"Token {idx} ({token_str!r}) mezcló letras con puntuación"
            )

    def test_numbers_split_up_to_three_digits(self) -> None:
        tok = Tokenizer()
        chunks = tok._compiled_pattern.findall("Año 1605 y 1234567")
        assert chunks == ["Año", " 160", "5", " y", " 123", "456", "7"]


class TestSpecialTokens:
    def test_encode_with_allowed_special_emits_reserved_ids(
        self, quixote_tokenizer
    ) -> None:
        text = "<|bos|>En un lugar de la Mancha.<|endoftext|><|bos|>La vida es sueño.<|endoftext|>"
        ids = quixote_tokenizer.encode(
            text, allowed_special={"<|bos|>", "<|endoftext|>"}
        )

        assert ids[0] == 321
        assert ids[-1] == 320
        assert ids.count(320) == 2
        assert ids.count(321) == 2
        assert quixote_tokenizer.decode(ids) == text

    def test_encode_without_allowed_special_treats_as_ordinary_text(
        self, quixote_tokenizer
    ) -> None:
        text = "<|bos|>Hola<|endoftext|>"
        ids_ordinary = quixote_tokenizer.encode(text)
        ids_special = quixote_tokenizer.encode(
            text, allowed_special={"<|bos|>", "<|endoftext|>"}
        )

        assert 320 not in ids_ordinary
        assert 321 not in ids_ordinary
        assert len(ids_ordinary) > len(ids_special)
        assert quixote_tokenizer.decode(ids_ordinary) == text

    def test_encode_with_unregistered_allowed_special_falls_back_cleanly(
        self, quixote_tokenizer
    ) -> None:
        text = "En un lugar de la Mancha."
        assert quixote_tokenizer.encode(
            text, allowed_special={"<|no_registrado|>"}
        ) == quixote_tokenizer.encode(text)

    def test_pretokenization_preserved_between_special_tokens(
        self, quixote_tokenizer
    ) -> None:
        # El texto normal junto a un token especial debe pasar igual por _encode_ordinary
        assert quixote_tokenizer.encode(
            "Mancha,<|endoftext|>hidalgo?",
            allowed_special={"<|endoftext|>"},
        ) == (
            quixote_tokenizer.encode("Mancha,")
            + [320]
            + quixote_tokenizer.encode("hidalgo?")
        )


class TestSaveAndLoad:
    def test_save_and_load_roundtrip(self, quixote_tokenizer, tmp_path: Path) -> None:
        model_path = tmp_path / "rocinante_tok.json"
        quixote_tokenizer.save(model_path)

        reloaded = Tokenizer.load(model_path)
        assert reloaded.pattern == quixote_tokenizer.pattern
        assert reloaded.merges == quixote_tokenizer.merges
        assert reloaded.vocab == quixote_tokenizer.vocab
        assert reloaded.special_tokens == quixote_tokenizer.special_tokens
        assert (
            reloaded.inverse_special_tokens == quixote_tokenizer.inverse_special_tokens
        )

        sample = "<|bos|>En un lugar de la Mancha, ¿cómo vivía? —dijo— 🚀<|endoftext|>"
        allowed = {"<|bos|>", "<|endoftext|>"}
        assert reloaded.encode(sample, allowed_special=allowed) == (
            quixote_tokenizer.encode(sample, allowed_special=allowed)
        )
        assert (
            reloaded.decode(reloaded.encode(sample, allowed_special=allowed)) == sample
        )

    def test_custom_pattern_persists(self, tmp_path: Path) -> None:
        custom_pattern = r"\p{L}+|\P{L}+"
        tok = Tokenizer(pattern=custom_pattern)
        tok.train("hola mundo hola mundo", vocab_size=262)

        model_path = tmp_path / "custom.json"
        tok.save(model_path)
        reloaded = Tokenizer.load(model_path)

        assert reloaded.pattern == custom_pattern
        assert reloaded.encode("hola mundo!") == tok.encode("hola mundo!")
