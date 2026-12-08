"""Decision log: one JSON line per decision (gzipped). The dashboard and explanations read this.

Each record:
  t, variant, mode (forecast-driven | reactive | incident | fallback), fallback_reason,
  requested / applied phase, switch, override + reason (safety layer),
  scores of ALL actions (Q-values or action probabilities) and their kind,
  the full named state, the forecast + trust state (with reasons), and the reward parts.
Explanations must be built only from these logged numbers (hard rule 6).
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path


def _clean(x):
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else round(x, 5)
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


class DecisionLogger:
    """Gzipped for evaluation runs. A plain .jsonl path is flushed after every record, so the
    dashboard's live mode can read it while the run is going."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.live = path.suffix != ".gz"
        self._f = open(path, "w", encoding="utf-8") if self.live else gzip.open(path, "wt", encoding="utf-8")

    def write(self, record: dict) -> None:
        self._f.write(json.dumps(_clean(record), separators=(",", ":")) + "\n")
        if self.live:
            self._f.flush()

    def close(self) -> None:
        self._f.close()


def read_decisions(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)
