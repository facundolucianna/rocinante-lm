import collections
import itertools
import json
import pathlib

import regex

DEFAULT_PATTERN = (
    r" ?\p{L}+"  # espacio opcional + letras (ej: "En", " lugar", " vivía")
    r"| ?\p{N}{1,3}"  # números en bloques de 1 a 3 dígitos
    r"| ?[^\s\p{L}\p{N}]+"  # puntuación/símbolos separados de las letras (ej: ",", " ¿", " —")
    r"|\s*[\r\n]+|\s+"  # saltos de línea y espacios sueltos
)


class Tokenizer:
    def __init__(self, pattern: str = DEFAULT_PATTERN):
        self.pattern: str = pattern
        self._compiled_pattern = regex.compile(pattern)
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_tokens: dict[str, int] = {}
        self.inverse_special_tokens: dict[int, str] = {}

        self.compression_ratio = 0.0

    @property
    def vocab_size(self) -> int:
        """Tamaño de la tabla de embeddings: `max_id + 1` entre vocab BPE y especiales."""
        max_special = max((idx + 1 for idx in self.special_tokens.values()), default=0)
        return max(len(self.vocab), max_special)

    def _get_stats(
        self,
        ids: list[int],
        counts: collections.Counter[tuple[int, int]] | None = None,
        weight: int = 1,
    ) -> collections.Counter[tuple[int, int]]:
        if counts is None:
            counts = collections.Counter()

        for pair in itertools.pairwise(ids):
            counts[pair] += weight

        return counts

    def _merge(self, ids: list[int], pair: tuple[int, int], idx: int) -> list[int]:
        new_list = []
        a, b = pair

        last_index = len(ids) - 1
        append = new_list.append

        index = 0
        while index < last_index:
            x = ids[index]
            if x == a and ids[index + 1] == b:
                append(idx)
                index += 2
            else:
                append(x)
                index += 1

        if index == last_index:
            append(ids[index])

        return new_list

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))

        while len(ids) >= 2:
            all_pairs = itertools.pairwise(ids)
            pair_selected = min(
                all_pairs, key=lambda p: self.merges.get(p, float("inf"))
            )

            if pair_selected not in self.merges:
                break

            ids = self._merge(ids, pair_selected, self.merges[pair_selected])

        return ids

    def train(self, text: str, vocab_size: int) -> None:

        assert vocab_size >= 256, "vocab_size debe ser >= 256"
        for tok, idx in self.special_tokens.items():
            if idx < vocab_size:
                raise ValueError(
                    f"token especial inválido: {tok!r} (ID {idx}) quedaría dentro "
                    f"del vocabulario BPE de tamaño {vocab_size}"
                )
        chunks = collections.Counter(self._compiled_pattern.findall(text))
        chunks_ids = [(list(c.encode("utf-8")), freq) for c, freq in chunks.items()]

        orig_len = sum(len(ids) * freq for ids, freq in chunks_ids)
        num_merges = vocab_size - 256

        merges: dict[tuple[int, int], int] = {}
        vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

        for i in range(num_merges):
            stats: collections.Counter[tuple[int, int]] = collections.Counter()

            for ids, freq in chunks_ids:
                self._get_stats(ids, stats, weight=freq)

            if not stats:
                break

            # Desempate determinista idéntico al motor Rust: a igual frecuencia
            # gana el par lexicográficamente menor.
            pair_selected = max(stats, key=lambda p: (stats[p], -p[0], -p[1]))
            new_idx = 256 + i
            chunks_ids = [
                (self._merge(ids, pair_selected, new_idx), freq)
                for ids, freq in chunks_ids
            ]
            merges[pair_selected] = new_idx
            vocab[new_idx] = vocab[pair_selected[0]] + vocab[pair_selected[1]]

        final_len = sum(len(ids) * freq for ids, freq in chunks_ids)

        self.compression_ratio = 0.0
        if orig_len:
            self.compression_ratio = final_len / orig_len

        self.merges = merges
        self.vocab = vocab

    def register_special_tokens(self, special_tokens: dict[str, int]) -> None:
        """Registra tokens especiales con IDs únicos que no pisen el vocabulario BPE."""
        inverse: dict[int, str] = {}
        for tok, idx in special_tokens.items():
            if not tok:
                raise ValueError(
                    "token especial inválido: el texto del token no puede ser vacío"
                )
            if idx < len(self.vocab):
                raise ValueError(
                    f"token especial inválido: {tok!r} usa el ID {idx}, que ya "
                    f"pertenece al vocabulario BPE (0..{len(self.vocab)})"
                )
            if idx in inverse:
                raise ValueError(
                    f"token especial inválido: {inverse[idx]!r} y {tok!r} "
                    f"comparten el ID {idx}"
                )
            inverse[idx] = tok

        self.special_tokens = dict(special_tokens)
        self.inverse_special_tokens = inverse

    def _encode_ordinary(self, text: str) -> list[int]:
        chunks = self._compiled_pattern.findall(text)

        output = []
        for chunk in chunks:
            output += self._encode_chunk(chunk)

        return output

    def encode(self, text: str, allowed_special: set[str] | None = None) -> list[int]:

        if not allowed_special:
            return self._encode_ordinary(text)

        special = {
            k: v
            for k, v in self.special_tokens.items()
            if allowed_special and k in allowed_special
        }

        if not special:
            return self._encode_ordinary(text)

        # Más largos primero: si no, un prefijo (`<|end|>`) opacaría a `<|end|>x`.
        ordered = sorted(special, key=lambda k: (-len(k), k))
        special_pattern = "(" + "|".join(regex.escape(k) for k in ordered) + ")"
        special_chunks = regex.split(special_pattern, text)

        output = []
        for chunk in special_chunks:
            if chunk in special:
                output.append(special[chunk])
            else:
                output += self._encode_ordinary(chunk)

        return output

    def decode(self, ids: list[int]) -> str:

        part_bytes: list[bytes] = []

        for token_id in ids:
            if token_id in self.vocab:
                part_bytes.append(self.vocab[token_id])
            elif token_id in self.inverse_special_tokens:
                part_bytes.append(self.inverse_special_tokens[token_id].encode("utf-8"))
            else:
                raise ValueError(f"invalid token id: {token_id}")

        return b"".join(part_bytes).decode("utf-8", errors="replace")

    def save(self, path: str | pathlib.Path) -> None:

        output = {
            "pattern": self.pattern,
            "special_tokens": self.special_tokens,
            "merges": [[p0, p1, idx] for (p0, p1), idx in self.merges.items()],
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "Tokenizer":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        tok = cls(pattern=data["pattern"])
        tok.merges = {(p0, p1): idx for p0, p1, idx in data["merges"]}

        vocab = {i: bytes([i]) for i in range(256)}
        for (p0, p1), idx in tok.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]

        tok.vocab = vocab
        tok.register_special_tokens(data["special_tokens"])
        return tok
