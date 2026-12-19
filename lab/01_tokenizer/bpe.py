import collections
import itertools
import pathlib


def get_stats(ids: list[int]) -> dict[tuple[int, int], int]:
    cnt = collections.Counter(itertools.pairwise(ids))

    return dict(cnt)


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
    ids = list(text.encode("utf-8"))
    orig_len = len(ids)
    num_merges = vocab_size - 256

    merges: dict[tuple[int, int], int] = {}
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    for i in range(num_merges):
        stats = get_stats(ids)

        if not stats:
            break

        pair_selected = max(stats, key=lambda p: stats[p])
        new_idx = 256 + i
        ids = merge(ids, pair_selected, new_idx)
        merges[pair_selected] = new_idx
        vocab[new_idx] = vocab[pair_selected[0]] + vocab[pair_selected[1]]

    print(f"Compress percent {len(ids) * 100 / orig_len}%")
    return merges, vocab


def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    output = b"".join(vocab[token_id] for token_id in ids)
    return output.decode("utf-8", errors="replace")


def encode(text: str, merges: dict[tuple[int, int], int]) -> list[int]:

    ids = list(text.encode("utf-8"))

    while len(ids) >= 2:
        all_pairs = itertools.pairwise(ids)
        pair_selected = min(all_pairs, key=lambda p: merges.get(p, float("inf")))

        if pair_selected not in merges:
            break

        ids = merge(ids, pair_selected, merges[pair_selected])

    return ids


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
with open(
    pathlib.Path(__file__).resolve().parents[2] / "data/samples/siglo_de_oro_sample.txt"
) as f:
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
