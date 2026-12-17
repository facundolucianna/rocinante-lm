import collections
import itertools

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


def get_stats(ids: list[int]) -> dict[tuple[int, int], int]:
    cnt = collections.Counter(itertools.pairwise(ids))

    return dict(cnt)


print(get_stats(text_list))
