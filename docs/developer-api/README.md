# Matilda Developer API (self-hosted)

Run the real Matilda model behind a small HTTP API — human-like move
prediction, whole-game analysis, and an Elo-conditioned eval bar — on your own
machine. It's a thin FastAPI surface over
[`MatildaModel`](../../src/matilda_uci/matilda/inference.py); the endpoints
follow the same contract as the hosted Garry Chess API (design in
[`DESIGN.md`](DESIGN.md)).

Unlike Stockfish, Matilda's output is a **probability distribution over legal
moves** — "how likely is a human at this Elo to play each move" — not a single
best line.

## Install & run

```bash
pip install "matilda-uci[api]"     # adds fastapi + uvicorn
matilda-api                        # serves on http://127.0.0.1:8000
```

The re-ranker checkpoint and Maia-3 weights download automatically on the first
request (a few seconds, cached after). For the eval bar and engine-informed
moves you also need a UCI engine on your PATH (Stockfish by default).

Interactive docs (OpenAPI): open `http://127.0.0.1:8000/docs`.

### Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `MATILDA_API_KEYS` | *(unset)* | Comma-separated keys. If set, every endpoint requires `X-Api-Key`. Unset = open (dev). |
| `MATILDA_CHECKPOINT` | `base_3k.pt` | Re-ranker checkpoint (auto-resolved/downloaded). |
| `MATILDA_DEVICE` | `cpu` | `cpu` / `mps` / `cuda`. |
| `MATILDA_ENGINE_CMD` | `stockfish` | Search-controller command; `""` disables engine features + eval bar. |
| `MATILDA_ENGINE_DEPTH` | `12` | Engine depth for the eval bar / engine features. |
| `MATILDA_API_HOST` / `MATILDA_API_PORT` | `127.0.0.1` / `8000` | Bind address. |

## Endpoints

All Elos are on the model's scale (1000–3200 in-distribution). Positions are
given as a `fen` and/or a `move_history` (UCI moves from the start position;
supplying history lets the model condition on how the game was reached).

### `POST /matilda` — human-like move

```bash
curl -s localhost:8000/matilda -H 'Content-Type: application/json' -d '{
  "move_history": ["e2e4","e7e5","g1f3","b8c6","f1c4"],
  "elo": 1500, "top_k": 5
}'
```
```json
{
  "fen": "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
  "move": "g8f6", "san": "Nf6", "win_prob": 0.483,
  "top_moves": [["g8f6", 0.384], ["f8c5", 0.289], ["h7h6", 0.12]],
  "engine_used": false
}
```
Set `"use_engine": true` to fold in engine features (needs a UCI engine).

### `POST /prob` — probability of a specific move

```bash
curl -s localhost:8000/prob -H 'Content-Type: application/json' \
  -d '{"fen":"<FEN>","move":"g8f6","elo":1500}'
# -> {"move":"g8f6","prob":0.384,"rank":1,"legal_move_count":30}
```

### `POST /batchmoves` — a move per FEN

```bash
curl -s localhost:8000/batchmoves -H 'Content-Type: application/json' \
  -d '{"fens":["<FEN1>","<FEN2>"],"elo":1800,"top_k":3}'
```

### `POST /analysis` — Matilda over a whole game

Give a PGN; get, per position, the top-k human distribution plus the move the
player actually made and Matilda's probability/rank for it.

```bash
curl -s localhost:8000/analysis -H 'Content-Type: application/json' \
  -d '{"pgn":"1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 *","elo":1600,"top_k":5}'
```
Each position: `{ply, fen, played_move, played_prob, played_rank, top_moves, win_prob}`.

### `GET /evalposition` — Elo-conditioned eval bar

Stockfish's judgment of each candidate **weighted by how likely a human at this
Elo is to play it** (mixed in win-probability space). The same position
evaluates differently at 1200 than at 2400 — a tactic only strong players find
leaves the low-Elo bar flat.

```bash
curl -s "localhost:8000/evalposition?fen=<urlencoded-FEN>&elo=1200"
```
```json
{
  "eval": {"cp_white": 61, "cp_stm": -61, "win_prob_stm": 0.444},
  "moves": [{"uci":"b8c6","san":"Nc6","prob":0.38,"cp":-35}],
  "coverage": 0.86
}
```
`cp_white` drives the bar; `coverage` is how much of the human distribution the
scored candidates cover (low = a wild position where humans scatter).

### `GET /healthz`

Liveness plus whether the model is loaded, an engine is available, and auth is on.

## Auth

With `MATILDA_API_KEYS` set, send `-H "X-Api-Key: <key>"` on every request; a
missing/unknown key returns `401`. This is the local equivalent of the hosted
API's `X-Api-Key`; the hosted version adds scopes, tiers, and rate limiting
(see [`DESIGN.md`](DESIGN.md)).

## Notes

- `MatildaModel.predict` is not thread-safe; the server serializes model calls
  behind a lock. For real throughput, run several worker processes.
- This server is the **self-hosted reference**. The production Garry Chess API
  is the AWS design in [`DESIGN.md`](DESIGN.md) (managed keys, usage plans,
  DynamoDB) — same public contract.
