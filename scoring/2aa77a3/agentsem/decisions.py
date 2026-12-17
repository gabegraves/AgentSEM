"""Domain decisions go to the active practice trajectory only."""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np

_active = ContextVar("trajectory", default=None)


@contextmanager
def recording(trace):
    token = _active.set(trace)
    try:
        yield
    finally:
        _active.reset(token)


def clean(value: Any):
    if isinstance(value, (np.ndarray, np.generic)):
        return clean(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    return value


def decision(name: str, *, inputs: dict, outputs: dict) -> None:
    trace = _active.get()
    if trace is not None:
        trace.log("decision", name=name, input=clean(inputs), output=clean(outputs))


def stage(name):
    trace = _active.get()
    if trace is not None:
        trace.stage = name


def target_data(target):
    return {
        "u": target.u,
        "v": target.v,
        "width_px": target.width,
        "value": target.value,
        "scan": target.frame.ro["scan"]["frame"],
    }
