"""
Przygotowanie embeddingów: pobiera polski fastText (cc.pl.300),
filtruje do sensownych polskich słów i zapisuje przycięty model.

Uruchom RAZ przed startem serwera:
    python prep_embeddings.py

Wymaga ~5 GB wolnego dysku na czas pobierania (plik .gz można potem usunąć).
Wynikowy model (~250 MB) ląduje w ./data/pl_trimmed.kv
"""

import gzip
import os
import re
import shutil
import urllib.request

import numpy as np
from gensim.models import KeyedVectors

URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.pl.300.vec.gz"
RAW_GZ = "data/cc.pl.300.vec.gz"
RAW_VEC = "data/cc.pl.300.vec"
OUT = "data/pl_trimmed.kv"

LOAD_LIMIT = 500_000   # ile najczęstszych słów wczytać z surowego pliku
KEEP_LIMIT = 120_000   # ile słów zostawić po filtrowaniu

# tylko małe litery polskiego alfabetu, 3-15 znaków
WORD_RE = re.compile(r"^[a-ząćęłńóśźż]{3,15}$")


def download():
    os.makedirs("data", exist_ok=True)
    if os.path.exists(RAW_VEC):
        print("Surowy plik już jest, pomijam pobieranie.")
        return
    if not os.path.exists(RAW_GZ):
        print(f"Pobieram {URL} (~1.3 GB)...")
        urllib.request.urlretrieve(URL, RAW_GZ)
    print("Rozpakowuję...")
    with gzip.open(RAW_GZ, "rb") as f_in, open(RAW_VEC, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def trim():
    print(f"Wczytuję top {LOAD_LIMIT} słów (chwilę to trwa, ~2-3 min)...")
    kv = KeyedVectors.load_word2vec_format(RAW_VEC, limit=LOAD_LIMIT)

    print("Filtruję słownik...")
    kept_words = []
    for w in kv.index_to_key:          # index_to_key jest w kolejności częstości
        if WORD_RE.match(w):
            kept_words.append(w)
            if len(kept_words) >= KEEP_LIMIT:
                break

    print(f"Zostaje {len(kept_words)} słów. Buduję przycięty model...")
    vectors = np.stack([kv[w] for w in kept_words]).astype(np.float32)
    trimmed = KeyedVectors(vector_size=vectors.shape[1])
    trimmed.add_vectors(kept_words, vectors)

    trimmed.save(OUT)
    print(f"Zapisano {OUT}")
    print("Możesz teraz usunąć pliki cc.pl.300.* z katalogu data/, "
          "serwer korzysta tylko z pl_trimmed.kv")


if __name__ == "__main__":
    download()
    trim()
