"""Tests unitarios para el pipeline de dataset binario uint16 (`rocinante/data/prepare.py`)."""

from __future__ import annotations

import array
import json
import sys
from pathlib import Path

import pytest
from rocinante_bpe import Tokenizer

from rocinante.data.prepare import (
    EOT_TOKEN,
    CorpusDoc,
    prepare_dataset,
    stratified_split_docs,
)


def _read_uint16_bin(path: Path) -> list[int]:
    arr = array.array("H")
    arr.frombytes(path.read_bytes())
    if sys.byteorder != "little":
        arr.byteswap()
    return list(arr)


def _make_doc(doc_id: str, genre: str, text: str) -> CorpusDoc:
    return CorpusDoc(
        id=doc_id,
        genre=genre,
        author="Autor",
        title=doc_id,
        text=text,
        n_bytes=len(text.encode("utf-8")),
    )


class TestStratifiedSplit:
    def test_disjoint_complete_and_reproducible(self) -> None:
        docs = (
            [
                _make_doc(f"prosa:{i}", "prosa", f"En un lugar de la Mancha {i}. " * 20)
                for i in range(20)
            ]
            + [
                _make_doc(f"teatro:{i}", "teatro", f"Jornada I escena {i}\n" * 20)
                for i in range(20)
            ]
            + [_make_doc("mixed:0", "mixed", "Obra única mezclada " * 10)]
        )

        s1 = stratified_split_docs(docs, val_ratio=0.10, test_ratio=0.10, seed=42)
        s2 = stratified_split_docs(docs, val_ratio=0.10, test_ratio=0.10, seed=42)

        assert [d.id for d in s1["train"]] == [d.id for d in s2["train"]]
        assert [d.id for d in s1["val"]] == [d.id for d in s2["val"]]
        assert [d.id for d in s1["test"]] == [d.id for d in s2["test"]]

        train_ids = {d.id for d in s1["train"]}
        val_ids = {d.id for d in s1["val"]}
        test_ids = {d.id for d in s1["test"]}

        # Splits disjuntos y completos
        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)
        assert train_ids | val_ids | test_ids == {d.id for d in docs}

        # Género con <3 obras va completo a train
        assert "mixed:0" in train_ids

        # Prosa y teatro están presentes en los 3 splits
        for split_name in ("train", "val", "test"):
            genres = {d.genre for d in s1[split_name]}
            assert "prosa" in genres
            assert "teatro" in genres

    def test_giant_outlier_stays_in_train(self) -> None:
        docs = [
            _make_doc("prosa:giant", "prosa", "x" * 50_000),
            *[_make_doc(f"prosa:{i}", "prosa", "y" * 2_000) for i in range(20)],
        ]
        splits = stratified_split_docs(docs, val_ratio=0.05, test_ratio=0.05, seed=7)
        train_ids = {d.id for d in splits["train"]}
        assert "prosa:giant" in train_ids
        assert splits["val"]
        assert splits["test"]

    def test_invalid_ratios_raise(self) -> None:
        docs = [_make_doc("a", "prosa", "hola")]
        with pytest.raises(ValueError):
            stratified_split_docs(docs, val_ratio=-0.1, test_ratio=0.1)
        with pytest.raises(ValueError):
            stratified_split_docs(docs, val_ratio=0.6, test_ratio=0.5)


class TestPrepareDatasetEndToEnd:
    def test_binary_roundtrip_and_metadata(self, tmp_path: Path) -> None:
        raw_docs = [
            {
                "id": f"prosa:{i}",
                "genre": "prosa",
                "author": "Cervantes",
                "title": f"Capítulo {i}",
                "text": (
                    f"En un lugar de la Mancha, capítulo {i}, "
                    "¿cómo vivía un hidalgo? —dijo— "
                    + (f"literal {EOT_TOKEN} en texto" if i == 0 else "")
                ),
            }
            for i in range(12)
        ] + [
            {
                "id": f"verso:{i}",
                "genre": "poesia",
                "author": "Calderón",
                "title": f"Soneto {i}",
                "text": f"¿Y teniendo yo más alma ({i}),\ntengo menos libertad?",
            }
            for i in range(12)
        ]

        corpus_path = tmp_path / "corpus.jsonl"
        with open(corpus_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in raw_docs)

        tok = Tokenizer()
        tok.train_from_jsonl(corpus_path, vocab_size=300)
        eot_id = 300
        tok.register_special_tokens({EOT_TOKEN: eot_id})
        tok_path = tmp_path / "tokenizer.json"
        tok.save(tok_path)

        out_dir = tmp_path / "out"
        meta = prepare_dataset(
            corpus_path=corpus_path,
            tokenizer_path=tok_path,
            out_dir=out_dir,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
        )

        assert (out_dir / "dataset_meta.json").exists()
        assert meta["dtype"] == "uint16"
        assert meta["eot_id"] == eot_id
        assert meta["total_docs"] == len(raw_docs)

        recovered_texts: list[str] = []
        for split_name in ("train", "val", "test"):
            bin_path = out_dir / f"{split_name}.bin"
            assert bin_path.exists()
            s_meta = meta["splits"][split_name]
            assert bin_path.stat().st_size == s_meta["tokens"] * 2

            ids = _read_uint16_bin(bin_path)
            assert len(ids) == s_meta["tokens"]
            assert ids.count(eot_id) == s_meta["docs"]

            # Separar por eot_id y decodificar cada obra: debe recuperar el texto exacto
            current: list[int] = []
            for tid in ids:
                if tid == eot_id:
                    recovered_texts.append(tok.decode(current))
                    current = []
                else:
                    current.append(tid)
            assert current == []

        assert sorted(recovered_texts) == sorted(d["text"] for d in raw_docs)
