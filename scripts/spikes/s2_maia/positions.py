"""Throwaway spike S2: positions with real move history from one player's games,
turned into Maia-3 model inputs.

Fetches the player's most recent Lichess blitz games once (raw response kept in
data/raw/, which is git-ignored) and extracts every position where the player
was to move, with up to 8 boards of history (current board last) and both
players' ratings.

Inputs are built with Maia-3's own functions (tokenize_board,
get_historical_tokens, get_legal_moves_mask), so the PyTorch reference and the
ONNX export see byte-identical tensors and any difference between them is the
export's, not the preprocessing's.

    python scripts/spikes/s2_maia/positions.py           # fetch (if needed) and summarize
"""

from __future__ import annotations

import json
import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import chess
import httpx
import numpy as np

REPO = Path(__file__).resolve().parents[3]
RAW_GAMES = REPO / "data" / "raw" / "s2_lichess_bgrudz_blitz.ndjson"
USERNAME = "bgrudz"
MAX_GAMES = 200
HISTORY = 8  # boards per input, current board last (Maia-3 presets use 8)
USER_AGENT = "chess-scholar-spike/0.1 (github.com/blakegrudzien/Chess-Scholar)"


@dataclass
class Position:
    game_id: str
    ply: int
    history_fens: list[str]  # up to HISTORY boards, current board last
    played_uci: str
    self_elo: int  # the player's rating in that game
    opponent_elo: int


def fetch_raw_games() -> None:
    """Download the games once; later runs reuse the saved file."""
    if RAW_GAMES.exists():
        return
    response = httpx.get(
        f"https://lichess.org/api/games/user/{USERNAME}",
        params={"max": MAX_GAMES, "perfType": "blitz", "moves": "true"},
        headers={"Accept": "application/x-ndjson", "User-Agent": USER_AGENT},
        timeout=120,
    )
    response.raise_for_status()
    RAW_GAMES.parent.mkdir(parents=True, exist_ok=True)
    RAW_GAMES.write_text(response.text)


def load_positions() -> tuple[list[Position], int]:
    """All positions where the player was to move, and the number of games used."""
    fetch_raw_games()
    positions: list[Position] = []
    games = 0
    for line in RAW_GAMES.read_text().splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        if data.get("variant") != "standard" or data.get("initialFen"):
            continue
        players = data["players"]
        white_name = players["white"].get("user", {}).get("name", "").lower()
        player_color = chess.WHITE if white_name == USERNAME else chess.BLACK
        mine = players["white" if player_color == chess.WHITE else "black"]
        theirs = players["black" if player_color == chess.WHITE else "white"]
        if "rating" not in mine or "rating" not in theirs:
            continue
        games += 1
        board = chess.Board()
        history: deque[str] = deque([board.fen()], maxlen=HISTORY)
        for ply, san in enumerate(data.get("moves", "").split()):
            move = board.parse_san(san)
            if board.turn == player_color:
                positions.append(
                    Position(
                        game_id=data["id"],
                        ply=ply,
                        history_fens=list(history),
                        played_uci=move.uci(),
                        self_elo=mine["rating"],
                        opponent_elo=theirs["rating"],
                    )
                )
            board.push(move)
            history.append(board.fen())
    return positions, games


def sample(positions: list[Position], n: int, seed: int = 0) -> list[Position]:
    rng = random.Random(seed)  # noqa: S311 -- a reproducible sample, not a secret
    return rng.sample(positions, min(n, len(positions)))


@dataclass
class ModelInputs:
    tokens: np.ndarray  # float32 [n, 64, 97]
    opponent_elo: np.ndarray  # int64 [n]
    legal_mask: np.ndarray  # bool [n, vocab]
    played_index: np.ndarray  # int64 [n], index of the played move in Maia's vocabulary


def build_inputs(positions: list[Position], cfg, use_history: bool = True) -> ModelInputs:
    """Tokenize with Maia-3's own functions. Without history, the current board alone
    is passed and Maia-3 repeats it to fill all 8 slots (the official engine's default)."""
    from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
    from maia3.utils import get_all_possible_moves, mirror_move

    vocab = {uci: i for i, uci in enumerate(get_all_possible_moves())}
    tokens, masks, played = [], [], []
    for pos in positions:
        fens = pos.history_fens if use_history else pos.history_fens[-1:]
        boards = [chess.Board(fen) for fen in fens]
        history = deque(tokenize_board(b) for b in boards)
        tokens.append(get_historical_tokens(history, cfg, 0.0, 0.0, 0.0, 0.0).numpy())
        current = boards[-1]
        masks.append(get_legal_moves_mask(current, vocab).numpy())
        uci = pos.played_uci if current.turn == chess.WHITE else mirror_move(pos.played_uci)
        played.append(vocab[uci])
    return ModelInputs(
        tokens=np.stack(tokens).astype(np.float32),
        opponent_elo=np.array([p.opponent_elo for p in positions], dtype=np.int64),
        legal_mask=np.stack(masks),
        played_index=np.array(played, dtype=np.int64),
    )


if __name__ == "__main__":
    all_positions, n_games = load_positions()
    ratings = sorted({p.self_elo for p in all_positions})
    print(f"{n_games} games, {len(all_positions)} positions with the player to move")
    print(f"player rating range in these games: {ratings[0]} to {ratings[-1]}")
