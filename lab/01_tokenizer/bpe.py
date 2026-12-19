import collections
import itertools
import pathlib

import regex

PATTERN = regex.compile(
    r" ?\p{L}+"  # espacio opcional + letras (ej: "En", " lugar", " vivía")
    r"| ?\p{N}{1,3}"  # números en bloques de 1 a 3 dígitos
    r"| ?[^\s\p{L}\p{N}]+"  # puntuación/símbolos separados de las letras (ej: ",", " ¿", " —")
    r"|\s*[\r\n]+|\s+"  # saltos de línea y espacios sueltos
)


def get_stats(
    ids: list[int],
    counts: collections.Counter[tuple[int, int]] | None = None,
    weight: int = 1,
) -> collections.Counter[tuple[int, int]]:
    if counts is None:
        counts = collections.Counter()

    for pair in itertools.pairwise(ids):
        counts[pair] += weight

    return counts


def merge(ids: list[int], pair: tuple[int, int], idx: int) -> list[int]:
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


def train(
    text: str, vocab_size: int
) -> tuple[dict[tuple[int, int], int], dict[int, bytes]]:
    assert vocab_size >= 256, "vocab_size debe ser >= 256"

    chunks = collections.Counter(PATTERN.findall(text))
    chunks_ids = [(list(c.encode("utf-8")), freq) for c, freq in chunks.items()]

    orig_len = sum(len(ids) * freq for ids, freq in chunks_ids)
    num_merges = vocab_size - 256

    merges: dict[tuple[int, int], int] = {}
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    for i in range(num_merges):
        stats: collections.Counter[tuple[int, int]] = collections.Counter()

        for ids, freq in chunks_ids:
            get_stats(ids, stats, weight=freq)

        if not stats:
            break

        pair_selected = max(stats, key=lambda p: stats[p])
        new_idx = 256 + i
        chunks_ids = [
            (merge(ids, pair_selected, new_idx), freq) for ids, freq in chunks_ids
        ]
        merges[pair_selected] = new_idx
        vocab[new_idx] = vocab[pair_selected[0]] + vocab[pair_selected[1]]

    final_len = sum(len(ids) * freq for ids, freq in chunks_ids)
    if orig_len:
        print(f"Compress percent {final_len * 100 / orig_len:.2f}%")
    return merges, vocab


def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    output = b"".join(vocab[token_id] for token_id in ids)
    return output.decode("utf-8", errors="replace")


def _encode_chunk(text: str, merges: dict[tuple[int, int], int]) -> list[int]:

    ids = list(text.encode("utf-8"))

    while len(ids) >= 2:
        all_pairs = itertools.pairwise(ids)
        pair_selected = min(all_pairs, key=lambda p: merges.get(p, float("inf")))

        if pair_selected not in merges:
            break

        ids = merge(ids, pair_selected, merges[pair_selected])

    return ids


def encode(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    chunks = PATTERN.findall(text)

    output = []
    for chunk in chunks:
        output += _encode_chunk(chunk, merges)

    return output


if __name__ == "__main__":
    text = "En un lugar de la Mancha, ¿cómo vivía un hidalgo? —dijo—"

    text_list = list(text.encode("utf-8"))

    print("Texto a encodear en UTF-8")
    print(text)
    print("Bytes UTF-8")
    print(text_list)

    print("-----")
    print(f"Largo del string: {len(text)}")
    print(f"Largo de IDs: {len(text_list)}")

    # Los bytes de utf-8 son mas porque es variante en tamaño dependiendo del caracter.

    print("Vemos los caracteres que son mas de 1 byte")
    for c in text:
        if len(c.encode("utf-8")) > 1:
            print(c)

    print("Creamos pares de ejemplo")
    pairs = get_stats(text_list)
    print(pairs)

    print("Creamos merges de ejemplo")
    test_merge = merge(text_list, (110, 32), 999)
    print(text_list)
    print(test_merge)

    print("Probamos ahora training")
    sample_path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "data/samples/siglo_de_oro_sample.txt"
    )
    with open(sample_path, encoding="utf-8") as f:
        text_quixote = f.read()[:20_000]

    merges_quixote, vocab_quixote = train(text_quixote, 306)

    for idx in range(256, 276):
        print(idx, repr(vocab_quixote[idx].decode("utf-8", errors="replace")))

    print("Probamos decode")
    print(decode(encode(text, merges_quixote), vocab_quixote))

    print("Probamos encode")
    print(encode("Python 3.12 🚀 ¡hola!", merges_quixote))

    print(
        [
            vocab_quixote[i].decode("utf-8", errors="replace")
            for i in encode(text, merges_quixote)
        ]
    )
