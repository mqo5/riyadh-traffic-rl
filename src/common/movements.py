"""Movement naming shared by the network builder, demand generator and controllers.

Approaches are named after where vehicles COME FROM; order is clockwise (N, E, S, W).
Right-hand traffic: from approach index i, left goes to i+1, through to i+2, right to i+3,
and a U-turn returns to i.

Edges of approach A (Riyadh layout, see configs/intersection.yaml), inbound to outbound:
  in_A_up -> in_A_bay (U-turn lane starts) -> in_A (stop line; right-turn lane) -> junction
  junction -> out_A -> out_A_rcv (U-turns join in their own lane) -> out_A_dn
  in_A_bay -> uturn_A -> out_A_rcv   (U-turn around the median nose, before the junction)
"""
from __future__ import annotations

TURN_OFFSET = {"L": 1, "T": 2, "R": 3, "U": 0}


def first_in_edge(approach: str) -> str:
    return f"in_{approach}_up"


def bay_edge(approach: str) -> str:
    return f"in_{approach}_bay"


def in_edge(approach: str) -> str:
    """The stop-line edge."""
    return f"in_{approach}"


def out_edge(approach: str) -> str:
    """First outbound edge after the junction."""
    return f"out_{approach}"


def rcv_edge(approach: str) -> str:
    return f"out_{approach}_rcv"


def last_out_edge(approach: str) -> str:
    return f"out_{approach}_dn"


def uturn_edge(approach: str) -> str:
    return f"uturn_{approach}"


def destination(approaches: list[str], approach: str, turn: str) -> str:
    """Approach name whose outgoing road a movement exits on."""
    i = approaches.index(approach)
    return approaches[(i + TURN_OFFSET[turn]) % len(approaches)]


def movement_id(approach: str, turn: str) -> str:
    return f"{approach}_{turn}"


def route_id(approach: str, turn: str) -> str:
    return f"r_{approach}_{turn}"


def route_edges(approaches: list[str], approach: str, turn: str) -> list[str]:
    """Full edge list of a movement, from the start of the approach to the end of the exit road."""
    if turn == "U":
        return [first_in_edge(approach), bay_edge(approach), uturn_edge(approach), rcv_edge(approach),
                last_out_edge(approach)]
    b = destination(approaches, approach, turn)
    return [first_in_edge(approach), bay_edge(approach), in_edge(approach), out_edge(b), rcv_edge(b),
            last_out_edge(b)]


def turn_of(approaches: list[str], from_approach: str, to_approach: str) -> str:
    """Inverse of `destination` for movements through the junction (never U)."""
    for turn in ("L", "T", "R"):
        if destination(approaches, from_approach, turn) == to_approach:
            return turn
    raise ValueError(f"no turn from {from_approach} to {to_approach}")


def lane_turns(in_lanes: int, lane: int) -> tuple[str, ...]:
    """Turns of a SIGNAL-CONTROLLED lane (index 0 = kerb side): leftmost = left, others through.
    Right turns and U-turns have their own free lanes and are not signal-controlled."""
    if lane == in_lanes - 1:
        return ("L",)
    return ("T",)
