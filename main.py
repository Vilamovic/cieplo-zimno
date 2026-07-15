"""
Ciepło-Zimno — polski klon Contexto/Clueless, nielimitowany.

Start:
    uvicorn main:app --host 0.0.0.0 --port 8000

Wymaga wcześniejszego uruchomienia prep_embeddings.py (patrz README).
"""

import random
import secrets
from collections import OrderedDict

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from gensim.models import KeyedVectors

MODEL_PATH = "data/pl_trimmed.kv"
SECRET_POOL_TOP = 6000    # hasła losujemy tylko z najczęstszych słów
SECRET_MIN_LEN = 4        # odpada "ale", "czy" itp.
MAX_ACTIVE_GAMES = 500    # LRU — każda gra to ~0.5 MB rankingu w RAM

app = FastAPI(title="Ciepło-Zimno")

# ---------------------------------------------------------------- model

print("Ładuję embeddingi...")
kv = KeyedVectors.load(MODEL_PATH)
kv.fill_norms()
UNIT_VECTORS = kv.get_normed_vectors()            # (N, 300), znormalizowane
WORD_TO_IDX = kv.key_to_index
VOCAB_SIZE = len(kv.index_to_key)

SECRET_CANDIDATES = [
    w for w in kv.index_to_key[:SECRET_POOL_TOP] if len(w) >= SECRET_MIN_LEN
]
print(f"Słownik: {VOCAB_SIZE} słów, pula haseł: {len(SECRET_CANDIDATES)}")

# ---------------------------------------------------------------- stan gier

games: "OrderedDict[str, dict]" = OrderedDict()   # LRU


def new_game() -> str:
    secret = random.choice(SECRET_CANDIDATES)
    secret_idx = WORD_TO_IDX[secret]

    sims = UNIT_VECTORS @ UNIT_VECTORS[secret_idx]        # (N,)
    order = np.argsort(-sims)
    ranks = np.empty(VOCAB_SIZE, dtype=np.int32)
    ranks[order] = np.arange(1, VOCAB_SIZE + 1)           # ranga 1 = hasło

    game_id = secrets.token_urlsafe(12)
    games[game_id] = {
        "secret": secret,
        "ranks": ranks,
        "sims": sims.astype(np.float16),
        "guesses": 0,
        "won": False,
    }
    games.move_to_end(game_id)
    while len(games) > MAX_ACTIVE_GAMES:
        games.popitem(last=False)
    return game_id


def get_game(game_id: str) -> dict:
    game = games.get(game_id)
    if game is None:
        raise HTTPException(404, "Gra nie istnieje albo wygasła — zacznij nową.")
    games.move_to_end(game_id)
    return game


def normalize(word: str) -> str:
    return word.strip().lower().replace(" ", "")


# ---------------------------------------------------------------- API

class GuessBody(BaseModel):
    game_id: str
    word: str


class GameBody(BaseModel):
    game_id: str


@app.post("/api/new")
def api_new():
    return {"game_id": new_game(), "vocab_size": VOCAB_SIZE}


@app.post("/api/guess")
def api_guess(body: GuessBody):
    game = get_game(body.game_id)
    if game["won"]:
        raise HTTPException(400, "Ta gra jest już wygrana — zacznij nową.")

    word = normalize(body.word)
    idx = WORD_TO_IDX.get(word)
    if idx is None:
        return {"ok": False, "error": f"Nie znam słowa „{word}”. "
                                      f"Spróbuj formy podstawowej (mianownik)."}

    rank = int(game["ranks"][idx])
    similarity = float(game["sims"][idx])
    game["guesses"] += 1
    won = rank == 1
    if won:
        game["won"] = True

    return {
        "ok": True,
        "word": word,
        "rank": rank,
        "similarity": round(similarity, 4),
        "won": won,
        "guesses": game["guesses"],
    }


@app.post("/api/giveup")
def api_giveup(body: GameBody):
    game = get_game(body.game_id)
    game["won"] = True
    return {"secret": game["secret"], "guesses": game["guesses"]}


@app.post("/api/hint")
def api_hint(body: GameBody):
    """Podpowiedź: zwraca losowe słowo z top 100 (ale nie hasło)."""
    game = get_game(body.game_id)
    order = np.argsort(game["ranks"])          # indeksy wg rangi rosnąco
    candidate_indices = order[1:100]           # pomijamy samo hasło
    idx = int(random.choice(candidate_indices))
    word = kv.index_to_key[idx]
    return {
        "word": word,
        "rank": int(game["ranks"][idx]),
        "similarity": round(float(game["sims"][idx]), 4),
    }


# frontend — musi być na końcu, żeby nie przykryć /api/*
app.mount("/", StaticFiles(directory="static", html=True), name="static")
