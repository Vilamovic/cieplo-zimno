# Ciepło–Zimno

Polski, nielimitowany klon Contexto / Clueless. Zgadujesz tajne słowo — każde zgadnięcie dostaje rangę na podstawie podobieństwa semantycznego (embeddingi fastText).

## Instalacja

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# jednorazowo: pobiera i przycina polskie embeddingi (~1.3 GB download, wynik ~250 MB)
python prep_embeddings.py

# start
uvicorn main:app --host 0.0.0.0 --port 8000
```

Gra dostępna pod `http://localhost:8000`.

## Jak to działa

1. `prep_embeddings.py` pobiera `cc.pl.300.vec` (fastText, polski Common Crawl), filtruje do 120 tys. najczęstszych słów pisanych małymi literami i zapisuje przycięty model (`data/pl_trimmed.kv`).
2. Przy każdej nowej grze backend losuje hasło z 6 tys. najczęstszych słów, liczy cosine similarity hasła do całego słownika (jedno mnożenie macierz × wektor) i buduje tablicę rang.
3. Każde zgadnięcie to lookup O(1). Ranga 1 = wygrana.

RAM: model ~150 MB + ~0,7 MB na aktywną grę (LRU do 500 gier). Działa na małym VPS.

## Znane ograniczenia prototypu

- **Brak lematyzacji** — gracz musi wpisywać formy podstawowe („pies", nie „psami"). Fix: Morfeusz2 albo spaCy `pl_core_news_sm` w funkcji `normalize()`.
- **Pula haseł to po prostu częste słowa** — trafią się przymiotniki i czasowniki, czasem dziwne hasła. Fix: przefiltrować `SECRET_CANDIDATES` przez listę rzeczowników (PoliMorf / SJP).
- **fastText bywa "morfologiczny"** — czasem wysoko rankuje słowa podobne literowo, nie znaczeniowo. Alternatywa do przetestowania: word2vec z KGR10 (IPI PAN) albo embeddingi z HerBERT-a.
- **Stan gier w RAM** — restart serwera kasuje gry. Fix: Redis albo SQLite, jeśli ma być produkcyjnie.
- Brak rate-limitingu na API.

## Deploy na VPS

Standardowo: uvicorn za nginx/caddy, systemd unit. Pierwsze ładowanie modelu trwa kilka sekund.
