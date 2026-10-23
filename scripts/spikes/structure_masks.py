"""Throwaway spike code for the structure survey: pawn structures as masks.

A mask lists the pawns a structure requires, the files or squares where a
side must have no pawn, and optionally a set of squares where a side must
have at least one pawn; every other pawn is free. Masks are bitboards so a
position can be checked against all of them quickly. Each catalog mask also
gets its color mirror (for example the reversed Carlsbad of the Caro-Kann
Exchange)."""

from __future__ import annotations

from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class Mask:
    name: str
    white_required: int = 0
    white_forbidden: int = 0
    white_any_of: int = 0
    black_required: int = 0
    black_forbidden: int = 0
    black_any_of: int = 0
    mirrored: bool = False

    def matches(self, white_pawns: int, black_pawns: int) -> bool:
        return (
            white_pawns & self.white_required == self.white_required
            and not white_pawns & self.white_forbidden
            and (not self.white_any_of or bool(white_pawns & self.white_any_of))
            and black_pawns & self.black_required == self.black_required
            and not black_pawns & self.black_forbidden
            and (not self.black_any_of or bool(black_pawns & self.black_any_of))
        )


def _squares(names) -> int:
    bb = 0
    for name in names:
        bb |= chess.BB_SQUARES[chess.parse_square(name)]
    return bb


def _files(letters: str) -> int:
    bb = 0
    for letter in letters:
        bb |= chess.BB_FILES[chess.FILE_NAMES.index(letter)]
    return bb


def mask(
    name: str,
    *,
    white=(),
    white_no_files: str = "",
    white_no_squares=(),
    white_any_of=(),
    black=(),
    black_no_files: str = "",
    black_no_squares=(),
    black_any_of=(),
) -> Mask:
    return Mask(
        name=name,
        white_required=_squares(white),
        white_forbidden=_files(white_no_files) | _squares(white_no_squares),
        white_any_of=_squares(white_any_of),
        black_required=_squares(black),
        black_forbidden=_files(black_no_files) | _squares(black_no_squares),
        black_any_of=_squares(black_any_of),
    )


def mirror(m: Mask) -> Mask:
    """The same structure with colors swapped and the board flipped."""
    flip = chess.flip_vertical
    name = (
        m.name.removesuffix(" (reversed colors)") if m.mirrored else f"{m.name} (reversed colors)"
    )
    return Mask(
        name=name,
        white_required=flip(m.black_required),
        white_forbidden=flip(m.black_forbidden),
        white_any_of=flip(m.black_any_of),
        black_required=flip(m.white_required),
        black_forbidden=flip(m.white_forbidden),
        black_any_of=flip(m.white_any_of),
        mirrored=not m.mirrored,
    )


# The reviewed masks, written for the side named in each structure.
CATALOG = [
    mask("Isolani", white=("d4",), white_no_files="ce", black_no_files="d"),
    mask("Hanging pawns", white=("c4", "d4"), white_no_files="be", black_no_files="cd"),
    mask(
        "Carlsbad", white=("d4", "e3"), white_no_files="c", black=("c6", "d5"), black_no_files="e"
    ),
    mask("Rauzer", white=("c4", "e4"), white_no_files="d", black=("c6", "e5"), black_no_files="d"),
    mask(
        "Boleslavsky Wall",
        white=("c4", "e4"),
        white_no_files="d",
        black=("d6",),
        black_no_files="e",
    ),
    mask(
        "Scheveningen",
        white=("e4",),
        white_no_files="d",
        white_no_squares=("c4",),
        black=("d6", "e6"),
        black_no_files="c",
    ),
    mask(
        "Dragon",
        white=("e4",),
        white_no_files="d",
        white_no_squares=("c4",),
        black=("d6", "g6"),
        black_no_files="c",
        black_no_squares=("e5",),
    ),
    mask(
        "Maroczy Bind",
        white=("c4", "e4"),
        white_no_files="d",
        black_no_files="c",
        black_no_squares=("d5",),
    ),
    mask(
        "Hedgehog",
        white=("c4", "e4"),
        white_no_files="d",
        black=("a6", "b6", "d6", "e6"),
        black_no_files="c",
        black_no_squares=("d5",),
    ),
    mask(
        "Boleslavsky Hole",
        white=("e4",),
        white_no_files="d",
        white_no_squares=("c4",),
        black=("d6", "e5"),
        black_no_files="c",
    ),
    mask("d5 chain", white=("d5", "e4"), black=("d6", "e5")),
    mask("e5 chain", white=("d4", "e5"), black=("d5", "e6")),
    mask("Panov", white=("c5", "d4"), white_no_files="e", black=("d5", "e6"), black_no_files="c"),
    mask("Stonewall", white=("d4",), black=("d5", "e6", "f5")),
    mask("Slav", white=("d4", "e3"), white_no_files="c", black=("c6", "e6"), black_no_files="d"),
    mask(
        "Caro",
        white=("d4",),
        white_no_files="e",
        white_no_squares=("c2",),
        white_any_of=("c3", "c4", "c5"),
        black=("c6", "e6"),
        black_no_files="d",
    ),
]

ALL_MASKS = CATALOG + [mirror(m) for m in CATALOG]
