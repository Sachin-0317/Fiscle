"""Unit and pack-size conversion between cases and pieces.

1 case = `pack_size` pieces (from the SKU master, e.g. 24 bottles of 500 ml). Carton and box are
treated as the same pack. Weight and volume units (kg, litre) are a different dimension and are not
convertible to pieces: asking for that raises ValueError instead of guessing.
"""
from __future__ import annotations

PACK_UNITS = {"case", "carton", "box"}
_PIECE_UNITS = {"piece"}


def pieces_per_unit(unit: str, pack_size: int) -> int:
    """How many pieces one `unit` holds."""
    if unit in _PIECE_UNITS:
        return 1
    if unit in PACK_UNITS:
        if pack_size < 1:
            raise ValueError(f"pack_size must be >= 1, got {pack_size}")
        return pack_size
    raise ValueError(f"cannot convert unit {unit!r} to pieces (expected one of piece/case/carton/box)")


def to_pieces(qty: float, unit: str, pack_size: int) -> float:
    """Quantity expressed in pieces: 20 case at pack 24 -> 480."""
    return qty * pieces_per_unit(unit, pack_size)


def rate_per_piece(rate: float, unit: str, pack_size: int) -> float:
    """Price of one piece given a price per `unit`: 240 per case of 24 -> 10 per piece."""
    return rate / pieces_per_unit(unit, pack_size)
