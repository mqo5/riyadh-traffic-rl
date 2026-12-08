"""traffic-rl package root.

The SUMO Windows installer puts SUMO_HOME/tools on PYTHONPATH. Its libsumo copy fails to load
its DLLs from a venv, and it shadows the version-pinned pip packages (sumolib/traci/libsumo).
Move those entries to the end of sys.path so the venv packages win.
"""
import sys as _sys

_sumo_tools = [p for p in _sys.path if "sumo" in p.lower() and p.lower().rstrip("\\/").endswith("tools")]
for _p in _sumo_tools:
    _sys.path.remove(_p)
    _sys.path.append(_p)
for _m in [m for m in _sys.modules if m.split(".")[0] in ("sumolib", "traci", "libsumo")]:
    if "site-packages" not in (getattr(_sys.modules[_m], "__file__", "") or ""):
        del _sys.modules[_m]
