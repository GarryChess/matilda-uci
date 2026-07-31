"""Self-hosted Matilda developer API.

A thin, self-contained HTTP surface over :class:`~matilda_uci.matilda.MatildaModel`
— the real human-like Matilda model served over HTTP. The endpoints mirror the
hosted Garry Chess developer-API contract (``docs/developer-api/DESIGN.md``): a
move endpoint, per-move probability, batch moves, whole-game analysis, and an
Elo-conditioned eval bar.

This is the reference / self-hostable implementation. The hosted (AWS) version
adds managed API keys, usage plans, and DynamoDB — see the design doc.

Run
---
    matilda-api                                   # console script (this module)
    uvicorn matilda_uci.devapi.server:app         # or directly

Auth
----
Set ``MATILDA_API_KEYS="key1,key2"`` to require an ``X-Api-Key`` header. If the
variable is unset or empty, the server is open (development mode).

Environment
-----------
    MATILDA_API_KEYS      comma-separated accepted keys (unset = open)
    MATILDA_CHECKPOINT    re-ranker checkpoint (default: auto-resolved base_3k.pt)
    MATILDA_DEVICE        cpu | mps | cuda (default cpu)
    MATILDA_ENGINE_CMD    search-controller command (default "stockfish"); ""=off
    MATILDA_ENGINE_DEPTH  engine depth for evalposition / engine features (default 12)
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from io import StringIO

import chess
import chess.pgn
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from matilda_uci.matilda import MatildaModel
from matilda_uci.matilda_policy import board_history_fens
from matilda_uci.policy import cp_to_winprob, winprob_to_cp

logger = logging.getLogger("matilda_uci.devapi")

ELO_MIN, ELO_MAX = 1000, 3200
_SF_SENTINEL = -32001  # search.py: unscored candidate cp

app = FastAPI(
    title="Matilda Developer API",
    version="0.1.0",
    summary="Human-like chess move prediction over HTTP, served by the Matilda re-ranker.",
)

# --- shared model + engine (lazy; predict is not thread-safe, so serialize) ------
_model: MatildaModel | None = None
_engine = None
_engine_tried = False
_lock = threading.Lock()


def _get_model() -> MatildaModel:
    global _model
    if _model is None:
        try:
            _model = MatildaModel(
                os.environ.get("MATILDA_CHECKPOINT", "base_3k.pt"),
                device=os.environ.get("MATILDA_DEVICE", "cpu"),
            )
        except Exception as exc:  # noqa: BLE001 — surface a clean 503 to callers
            logger.exception("model load failed")
            raise HTTPException(503, f"model unavailable: {exc}") from exc
    return _model


def _get_engine():
    """The search controller (Stockfish by default), or None if unavailable/off."""
    global _engine, _engine_tried
    if _engine_tried:
        return _engine
    _engine_tried = True
    cmd = os.environ.get("MATILDA_ENGINE_CMD", "stockfish")
    if not cmd.strip():
        return None
    exe = cmd.split()[0]
    if shutil.which(exe) is None:
        logger.warning("engine %r not on PATH; engine features / eval bar disabled", exe)
        return None
    from matilda_uci.matilda import UciSearchController

    _engine = UciSearchController(cmd, depth=int(os.environ.get("MATILDA_ENGINE_DEPTH", "12")))
    return _engine


# --- auth ------------------------------------------------------------------------
def _accepted_keys() -> set[str]:
    return {k.strip() for k in os.environ.get("MATILDA_API_KEYS", "").split(",") if k.strip()}


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    keys = _accepted_keys()
    if not keys:
        return  # open (dev mode)
    if x_api_key not in keys:
        raise HTTPException(401, "missing or invalid X-Api-Key")


# --- helpers ---------------------------------------------------------------------
def _build_board(fen: str | None, move_history: list[str] | None) -> tuple[chess.Board, list[str]]:
    """Board + trailing board-FEN history from a FEN and/or a UCI move list."""
    try:
        if move_history:
            board = chess.Board()
            for uci in move_history:
                board.push_uci(uci)
            if fen and board.fen().split()[:4] != fen.split()[:4]:
                raise HTTPException(400, "move_history does not lead to the given fen")
            return board, board_history_fens(board)
        if fen:
            return chess.Board(fen), []
        return chess.Board(), []
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(400, f"invalid fen/move: {exc}") from exc


def _top_moves(probs: dict[str, float], k: int) -> list[list]:
    ordered = sorted(probs.items(), key=lambda kv: -kv[1])
    if k is not None and k >= 0:
        ordered = ordered[:k]
    return [[uci, round(p, 6)] for uci, p in ordered]


def _predict(board, history, elo, opp_elo, tc_base, tc_inc, controller=None):
    with _lock:
        return _get_model().predict(
            board,
            board_history=history,
            elo_self=elo,
            elo_oppo=opp_elo if opp_elo is not None else elo,
            tc_base=tc_base,
            tc_inc=tc_inc,
            controller=controller,
        )


def _san(board: chess.Board, uci: str) -> str | None:
    try:
        return board.san(chess.Move.from_uci(uci))
    except ValueError:
        return None


# --- schemas ---------------------------------------------------------------------
class MoveRequest(BaseModel):
    fen: str | None = None
    move_history: list[str] | None = Field(default=None, description="UCI moves from the start position")
    elo: int = Field(default=1500, ge=ELO_MIN, le=ELO_MAX)
    opponent_elo: int | None = Field(default=None, ge=ELO_MIN, le=ELO_MAX)
    tc_base: float = 180.0
    tc_inc: float = 0.0
    top_k: int = 5  # -1 = all legal moves
    use_engine: bool = False


class ProbRequest(BaseModel):
    move: str = Field(description="the UCI move to score")
    fen: str | None = None
    move_history: list[str] | None = None
    elo: int = Field(default=1500, ge=ELO_MIN, le=ELO_MAX)
    opponent_elo: int | None = Field(default=None, ge=ELO_MIN, le=ELO_MAX)
    tc_base: float = 180.0
    tc_inc: float = 0.0


class BatchMovesRequest(BaseModel):
    fens: list[str]
    elo: int = Field(default=1500, ge=ELO_MIN, le=ELO_MAX)
    opponent_elo: int | None = Field(default=None, ge=ELO_MIN, le=ELO_MAX)
    tc_base: float = 180.0
    tc_inc: float = 0.0
    top_k: int = 3


class AnalysisRequest(BaseModel):
    pgn: str
    elo: int = Field(default=1500, ge=ELO_MIN, le=ELO_MAX)
    opponent_elo: int | None = Field(default=None, ge=ELO_MIN, le=ELO_MAX)
    tc_base: float = 180.0
    tc_inc: float = 0.0
    top_k: int = 5
    max_plies: int = Field(default=200, le=600)


# --- endpoints -------------------------------------------------------------------
@app.get("/healthz")
def healthz() -> dict:
    return {
        "ok": True,
        "service": "matilda-devapi",
        "model_loaded": _model is not None,
        "engine": bool(_get_engine()),
        "auth_required": bool(_accepted_keys()),
    }


@app.post("/matilda", dependencies=[Depends(require_key)])
def matilda_move(req: MoveRequest) -> dict:
    """Human-like move: the most-likely move plus the top-k move distribution."""
    board, history = _build_board(req.fen, req.move_history)
    controller = _get_engine() if req.use_engine else None
    pred = _predict(board, history, req.elo, req.opponent_elo, req.tc_base, req.tc_inc, controller)
    if pred is None:
        return {"ok": True, "terminal": True, "move": None, "top_moves": [], "fen": board.fen()}
    best = max(pred.move_probs.items(), key=lambda kv: kv[1])[0]
    return {
        "ok": True,
        "fen": board.fen(),
        "move": best,
        "san": _san(board, best),
        "elo": req.elo,
        "win_prob": round(pred.win_prob, 6),
        "top_moves": _top_moves(pred.move_probs, req.top_k),
        "engine_used": pred.engine_used,
    }


@app.post("/prob", dependencies=[Depends(require_key)])
def move_prob(req: ProbRequest) -> dict:
    """Probability a human at the given Elo plays a specific move."""
    board, history = _build_board(req.fen, req.move_history)
    if chess.Move.from_uci(req.move) not in board.legal_moves:
        raise HTTPException(400, f"{req.move} is not legal in this position")
    pred = _predict(board, history, req.elo, req.opponent_elo, req.tc_base, req.tc_inc)
    if pred is None:
        raise HTTPException(400, "no legal moves in this position")
    ordered = sorted(pred.move_probs, key=lambda u: -pred.move_probs[u])
    return {
        "ok": True,
        "fen": board.fen(),
        "move": req.move,
        "prob": round(pred.move_probs.get(req.move, 0.0), 6),
        "rank": ordered.index(req.move) + 1 if req.move in pred.move_probs else None,
        "legal_move_count": len(pred.move_probs),
    }


@app.post("/batchmoves", dependencies=[Depends(require_key)])
def batch_moves(req: BatchMovesRequest) -> dict:
    """A move (and top-k) for each FEN. Positions are independent (no history)."""
    results = []
    for fen in req.fens:
        board, _ = _build_board(fen, None)
        pred = _predict(board, [], req.elo, req.opponent_elo, req.tc_base, req.tc_inc)
        if pred is None:
            results.append({"fen": fen, "terminal": True, "move": None, "top_moves": []})
            continue
        best = max(pred.move_probs.items(), key=lambda kv: kv[1])[0]
        results.append(
            {"fen": fen, "move": best, "win_prob": round(pred.win_prob, 6),
             "top_moves": _top_moves(pred.move_probs, req.top_k)}
        )
    return {"ok": True, "count": len(results), "results": results}


@app.post("/analysis", dependencies=[Depends(require_key)])
def analysis(req: AnalysisRequest) -> dict:
    """Run Matilda over every position of a PGN game.

    For each position returns the top-k human move distribution and the move the
    player actually made (with Matilda's probability for it) — the per-move
    "how human was this?" signal.
    """
    game = chess.pgn.read_game(StringIO(req.pgn))
    if game is None:
        raise HTTPException(400, "could not parse a game from the pgn")
    board = game.board()
    positions = []
    for ply, move in enumerate(game.mainline_moves()):
        if ply >= req.max_plies:
            break
        history = board_history_fens(board)
        pred = _predict(board, history, req.elo, req.opponent_elo, req.tc_base, req.tc_inc)
        played = move.uci()
        entry = {"ply": ply, "fen": board.fen(), "played_move": played, "san": board.san(move)}
        if pred is not None:
            ordered = sorted(pred.move_probs, key=lambda u: -pred.move_probs[u])
            entry["played_prob"] = round(pred.move_probs.get(played, 0.0), 6)
            entry["played_rank"] = ordered.index(played) + 1 if played in pred.move_probs else None
            entry["top_moves"] = _top_moves(pred.move_probs, req.top_k)
            entry["win_prob"] = round(pred.win_prob, 6)
        positions.append(entry)
        board.push(move)
    return {"ok": True, "elo": req.elo, "ply_count": len(positions), "positions": positions}


@app.get("/evalposition", dependencies=[Depends(require_key)])
def evalposition(fen: str, elo: int = 1500, top_k: int = 5) -> dict:
    """Elo-conditioned eval bar: Stockfish scores weighted by how likely a human
    at this Elo is to play each move (mixed in win-probability space)."""
    if not (ELO_MIN <= elo <= ELO_MAX):
        raise HTTPException(400, f"elo must be in [{ELO_MIN}, {ELO_MAX}]")
    engine = _get_engine()
    if engine is None:
        raise HTTPException(503, "eval bar needs a search engine; set MATILDA_ENGINE_CMD (e.g. stockfish)")
    board, _ = _build_board(fen, None)
    pred = _predict(board, [], elo, elo, 180.0, 0.0)
    if pred is None:
        return {"ok": True, "terminal": True, "fen": board.fen()}
    with _lock:
        scores = {s.uci: s.cp for s in engine.score(board, list(pred.candidates)) if s.cp != _SF_SENTINEL}
    # Weight each scored candidate's expected score by its human probability.
    weighted = [(pred.move_probs[u], cp_to_winprob(cp)) for u, cp in scores.items() if u in pred.move_probs]
    coverage = sum(w for w, _ in weighted)
    moves = sorted(
        ({"uci": u, "san": _san(board, u), "prob": round(pred.move_probs.get(u, 0.0), 6),
          "cp": cp} for u, cp in scores.items() if u in pred.move_probs),
        key=lambda m: -m["prob"],
    )[:top_k]
    if coverage <= 0:
        raise HTTPException(502, "no scored candidates overlapped the human distribution")
    e_stm = sum(w * s for w, s in weighted) / coverage  # renormalized expected score, side to move
    cp_stm = winprob_to_cp(e_stm)
    cp_white = cp_stm if board.turn == chess.WHITE else -cp_stm
    return {
        "ok": True,
        "fen": board.fen(),
        "elo": elo,
        "eval": {"cp_white": cp_white, "cp_stm": cp_stm, "win_prob_stm": round(e_stm, 6)},
        "moves": moves,
        "coverage": round(coverage, 4),
    }


def main() -> None:
    """Console-script entry point (``matilda-api``)."""
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("MATILDA_API_HOST", "127.0.0.1"),
        port=int(os.environ.get("MATILDA_API_PORT", "8000")),
        log_level=os.environ.get("MATILDA_API_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
