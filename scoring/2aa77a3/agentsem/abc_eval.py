"""Practice diagnostics. A visibility hit is separate from a server grade."""

import math
from collections.abc import Sequence


def ceiling(times: Sequence[float | None]) -> float:
    """Optimistic only. A miss loses 1000. Unstarted tasks get 1000."""
    if len(times) > 9 or any(t is not None and not 0 <= t < math.inf for t in times):
        raise ValueError("Invalid sweep")
    possible = sum(round(1000 * math.exp(-t / 900), 2) for t in times if t is not None)
    return round(possible + (9 - len(times)) * 1000, 2)


def bracket(
    estimate: float, tolerance: float, goal: float
) -> tuple[float, float, float]:
    """For a separate scalar diagnostic only. Both offsets must fail on tolerance
    and the unchanged estimate must pass to establish a strict relative error bound.
    """
    if not (0 < goal < tolerance < 1 and 0 < estimate < math.inf):
        raise ValueError("Expected a positive estimate and relative tolerance")
    return (
        estimate * (1 - tolerance) / (1 + goal),
        estimate * (1 + tolerance) / (1 - goal),
        estimate,
    )


def first_trigger(decisions, labels):
    """Score the first request for a close-up. Never replace it with a later hit."""
    for action, correct in zip(decisions, labels, strict=True):
        if action is None:
            return "error"
        if action:
            return "unknown" if correct is None else ("hit" if correct else "wrong")
    if not labels or None in labels:
        return "unknown"
    return "miss" if any(labels) else "clear"
