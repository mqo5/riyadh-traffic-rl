"""Deterministic, independent random streams per (master seed, day, purpose).

Using separate streams means e.g. changing incident settings never changes the
sampled vehicles of the same day.
"""
from __future__ import annotations

import zlib
from datetime import date

import numpy as np

STREAMS = ("demand", "incidents", "sumo")


def day_key(d: date) -> int:
    return d.year * 10000 + d.month * 100 + d.day


def rng_for(master_seed: int, d: date, stream: str) -> np.random.Generator:
    """Independent generator for one day and one purpose."""
    stream_id = zlib.crc32(stream.encode())
    return np.random.default_rng(np.random.SeedSequence([master_seed, day_key(d), stream_id]))


def sumo_seed(master_seed: int, d: date) -> int:
    """Integer seed passed to SUMO's --seed for a given day."""
    return int(rng_for(master_seed, d, "sumo").integers(0, 2**31 - 1))
