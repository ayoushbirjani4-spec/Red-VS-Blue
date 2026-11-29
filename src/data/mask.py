"""The mutability mask: which features Red may change. Anything not listed here is fixed.

Changeable: timing, packet sizes, flow duration, and the rates those determine.
Fixed: ports, protocol, flags, packet counts, header lengths, TCP windows, and padding pixels.
"""

import re

import numpy as np

from src.data.to_image import SIDE

MUTABLE = re.compile(
    r"^(Flow Duration"
    r"|(Flow|Fwd|Bwd) IAT (Total|Mean|Std|Max|Min)"
    r"|(Active|Idle) (Mean|Std|Max|Min)"
    r"|(Fwd|Bwd) Packet Length (Max|Min|Mean|Std)"
    r"|(Min|Max) Packet Length"
    r"|Packet Length (Mean|Std|Variance)"
    r"|Average Packet Size"
    r"|Avg (Fwd|Bwd) Segment Size"
    r"|Total Length of (Fwd|Bwd) Packets"
    r"|Subflow (Fwd|Bwd) Bytes"
    r"|Flow (Bytes|Packets)/s"
    r"|(Fwd|Bwd) Packets/s)$"
)


def build_mask(pixels: list[str]) -> np.ndarray:
    """Return a float32 (1, 8, 8) mask: 1 = changeable, 0 = fixed."""
    flat = [1.0 if MUTABLE.match(name) else 0.0 for name in pixels]
    return np.array(flat, dtype=np.float32).reshape(1, SIDE, SIDE)
