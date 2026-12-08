"""PREVIEW: build a typical Riyadh signalized intersection and open it in sumo-gui.

Usage: python scripts/preview_riyadh.py [--config configs/riyadh_preview.yaml] [--no-gui]
Standalone (does not touch sumo/net, data/ or results/). Writes to out_dir in the config:
nodes/edges/connections -> netconvert -> preview.net.xml (4 lanes per direction, right-turn slip
lanes or right turn on red, U-turns at the signal or through a median opening before it), the
signal program (one road at a time, flashing green, amber, all-red), one hour of sample traffic
and a sumocfg; then starts sumo-gui with it.
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401  (SUMO path fix)
import sumolib  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
POS = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}
ORDER = ["N", "E", "S", "W"]     # clockwise; right-hand traffic


def destination(a: str, turn: str) -> str:
    i = ORDER.index(a)
    return {"U": a, "L": ORDER[(i + 1) % 4], "T": ORDER[(i + 2) % 4], "R": ORDER[(i + 3) % 4]}[turn]


def turn_of(a: str, b: str) -> str:
    return next(t for t in "ULTR" if destination(a, t) == b)


def stop_line_lanes(spec: dict, n: int) -> list[list[str]]:
    """Movements per lane at the stop line, kerb lane first (see configs/riyadh_preview.yaml):
    [right lane (free_lane)] + (n - 1) through lanes + left lane. U-turns leave before the stop line."""
    lanes = [["T"] for _ in range(n - 1)] + [["L"]]
    if spec["right_turn"] == "on_red":
        lanes[0].append("R")
    if spec["right_turn"] == "free_lane":
        lanes = [["R"]] + lanes
    return lanes


def point(a: str, dist: float, side: int, off: float) -> tuple[float, float]:
    """Point on leg `a` at `dist` from the centre, `off` metres from the road axis; side +1 =
    the inbound carriageway's side, -1 = the outbound side (right-hand traffic)."""
    px, py = POS[a]
    rx, ry = -py, px                  # right of the inbound direction (-px, -py)
    return px * dist + side * rx * off, py * dist + side * ry * off


def fmt(pts) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)


def write_inputs(cfg: dict, d: Path) -> list[tuple]:
    """Nodes, edges and lane connections. Returns the barriers as (edge, k, length, at_end):
    k >= 1: a barrier between lanes k-1 and k; k == -1: along the median-side edge of the edge.
    Over the last (at_end) or first `length` metres of the edge.
    Layout (owner's sketch): the U-turn lane is cut out of the median before the junction and
    turns around the median nose into its own lane on the other side; the median continues
    beyond the opening up to the junction (the barrier block), and barriers close the sides of
    the opening. The right-turn lane is added on the kerb side shortly before the junction."""
    g = cfg["geometry"]
    L, v, n, M = g["approach_length_m"], g["speed_limit_kmh"] / 3.6, g["lanes_per_direction"], g["median_m"]
    U, B, RB, bar, w = g["u_turn_m"], g["bay_m"], g["right_bay_m"], g["barrier_m"], g["lane_width_m"]
    aps = g["approaches"]
    h = M / 2
    nodes = ['<nodes>', '  <node id="C" x="0" y="0" type="traffic_light" tl="C"/>']

    def node(name, a, dist, side):
        px, py = point(a, dist, side, h)
        nodes.append(f'  <node id="{name}" x="{px:.2f}" y="{py:.2f}" type="priority"/>')

    def edge(i, f, t, lanes, prio=3, shape=None, spread=None):
        extra = (f' shape="{fmt(shape)}"' if shape else "") + (f' spreadType="{spread}"' if spread else "")
        return (f'  <edge id="{i}" from="{f}" to="{t}" numLanes="{lanes}" speed="{v:.2f}" width="{w}" '
                f'priority="{prio}"{extra}/>')

    def con(f, t, fl, tl):
        return f'  <connection from="{f}" to="{t}" fromLane="{fl}" toLane="{tl}"/>'
    edges, cons, bars = ["<edges>"], ["<connections>"], []
    for a, spec in aps.items():
        x = a.lower()
        lanes = stop_line_lanes(spec, n)
        r = 1 if spec["right_turn"] == "free_lane" else 0
        u = 1 if spec["u_turn"] else 0
        off = h - u * w                       # median-side edge where the U-turn lane is cut out
        rad = h - w / 2                       # U-turn path: half circle around the median nose
        gap = rad + 2.0                       # length of the opening along the road
        for name, dist, side in [("far_in", L, 1), ("bay_in", U + B, 1), ("u_in", U, 1),
                                 ("u_out", U, -1), ("bay_out", U + B, -1), ("far_out", L, -1)]:
            node(f"{x}_{name}", a, dist, side)
        # inbound: far -> U-turn lane starts -> U-turn opening -> (right-turn lane starts) -> stop line
        edges += [edge(f"in_{a}_up", f"{x}_far_in", f"{x}_bay_in", n),
                  edge(f"in_{a}_bay", f"{x}_bay_in", f"{x}_u_in", n + u,
                       shape=[point(a, U + B, 1, off), point(a, U, 1, off)])]
        cons += [con(f"in_{a}_up", f"in_{a}_bay", i, i) for i in range(n)]
        if r:
            node(f"{x}_rb_in", a, RB, 1)
            edges += [edge(f"in_{a}_pre", f"{x}_u_in", f"{x}_rb_in", n,
                           shape=[point(a, U, 1, h), point(a, RB, 1, h)]),
                      edge(f"in_{a}", f"{x}_rb_in", "C", r + n, shape=[point(a, RB, 1, h), point(a, 0, 1, h)])]
            cons += [con(f"in_{a}_bay", f"in_{a}_pre", i, i) for i in range(n)]
            cons += [con(f"in_{a}_pre", f"in_{a}", i, i + 1) for i in range(n)]
            cons.append(con(f"in_{a}_pre", f"in_{a}", 0, 0))              # kerb lane -> right-turn lane
            bars.append((f"in_{a}", 1, bar, True))                        # beside the right-turn lane
            after = f"in_{a}_pre"
        else:
            edges.append(edge(f"in_{a}", f"{x}_u_in", "C", n, shape=[point(a, U, 1, h), point(a, 0, 1, h)]))
            cons += [con(f"in_{a}_bay", f"in_{a}", i, i) for i in range(n)]
            after = f"in_{a}"
        # outbound: stop line -> U-turn opening (its own lane joins) -> far
        edges += [edge(f"out_{a}", "C", f"{x}_u_out", n, shape=[point(a, 0, -1, h), point(a, U, -1, h)]),
                  edge(f"out_{a}_rcv", f"{x}_u_out", f"{x}_bay_out", n + u,
                       shape=[point(a, U, -1, off), point(a, U + B, -1, off)]),
                  edge(f"out_{a}_dn", f"{x}_bay_out", f"{x}_far_out", n)]
        cons += [con(f"out_{a}", f"out_{a}_rcv", i, i) for i in range(n)]
        cons += [con(f"out_{a}_rcv", f"out_{a}_dn", i, i) for i in range(n)]
        if u:
            px, py = POS[a]
            rx, ry = -py, px
            arc = [(px * U + rad * (rx * math.cos(th) - px * math.sin(th)),
                    py * U + rad * (ry * math.cos(th) - py * math.sin(th)))
                   for th in (math.pi * k / 8 for k in range(9))]
            edges.append(edge(f"uturn_{a}", f"{x}_u_in", f"{x}_u_out", 1, prio=1, shape=arc, spread="center"))
            cons.append(con(f"in_{a}_up", f"in_{a}_bay", n - 1, n))       # left lane -> U-turn lane
            cons.append(con(f"in_{a}_bay", f"uturn_{a}", n, 0))
            cons.append(con(f"uturn_{a}", f"out_{a}_rcv", 0, n))          # into its own lane
            cons.append(con(f"out_{a}_rcv", f"out_{a}_dn", n, n - 1))     # ... which merges later
            if g["uturn_barriers"]:
                bars += [(f"in_{a}_bay", n, bar, True),                   # U-turn lane | left lane
                         (f"out_{a}_rcv", n, bar, False),                 # own lane | other lanes
                         (after, -1, gap, False),                         # close the sides of the opening
                         (f"out_{a}", -1, gap, True)]
        # stop line (through, left, right)
        t_lanes = [i for i, mv in enumerate(lanes) if "T" in mv]
        for i, mv in enumerate(lanes):
            for t in mv:
                to = {"T": t_lanes.index(i) if "T" in mv else 0, "R": 0, "L": n - 1}[t]
                cons.append(con(f"in_{a}", f"out_{destination(a, t)}", i, to))
    (d / "preview.nod.xml").write_text("\n".join(nodes + ["</nodes>"]), encoding="utf-8")
    (d / "preview.edg.xml").write_text("\n".join(edges + ["</edges>"]), encoding="utf-8")
    (d / "preview.con.xml").write_text("\n".join(cons + ["</connections>"]), encoding="utf-8")
    return bars


def netconvert(d: Path) -> None:
    subprocess.run([sumolib.checkBinary("netconvert"), "-n", "preview.nod.xml", "-e", "preview.edg.xml",
                    "-x", "preview.con.xml", "-o", "preview.net.xml", "--no-turnarounds", "true",
                    "--tls.guess", "false", "--junctions.corner-detail", "5", "--no-warnings", "true"],
                   cwd=d, check=True)


def barriers(bars: list[tuple], d: Path) -> None:
    """Concrete barriers drawn as grey bars (visual only; vehicles keep to these lanes because
    each only leads one way). See write_inputs for the (edge, k, length, at_end) format."""
    net = sumolib.net.readNet(str(d / "preview.net.xml"))
    polys = ["<additional>"]
    for j, (eid, k, length, at_end) in enumerate(bars):
        e = net.getEdge(eid)
        if k == -1:                                   # median-side edge of the leftmost lane
            s = e.getLane(e.getLaneNumber() - 1).getShape()
            (x0, y0), (x1, y1) = (s[-2], s[-1]) if at_end else (s[1], s[0])
            dx, dy = x1 - x0, y1 - y0
            nrm = (dx * dx + dy * dy) ** 0.5
            lx, ly = -dy / nrm, dx / nrm              # left of the driving direction
            side = 1 if at_end else -1                # (direction is reversed for the start)
            hw = e.getLane(0).getWidth() / 2
            bx, by = x1 + side * lx * hw, y1 + side * ly * hw
        else:
            sa, sb = e.getLane(k - 1).getShape(), e.getLane(k).getShape()
            (x0, y0), (x1, y1) = (sa[-2], sa[-1]) if at_end else (sa[1], sa[0])
            (u0, v0), (u1, v1) = (sb[-2], sb[-1]) if at_end else (sb[1], sb[0])
            bx, by = (x1 + u1) / 2, (y1 + v1) / 2     # lane boundary at the edge end (or start)
            dx, dy = x1 - x0, y1 - y0
        f = min(length, e.getLength()) / (dx * dx + dy * dy) ** 0.5
        polys.append(f'  <poly id="barrier_{j}_{eid}" type="barrier" color="170,170,170" fill="0" '
                     f'lineWidth="0.8" layer="5" shape="{fmt([(bx - dx * f, by - dy * f), (bx, by)])}"/>')
    (d / "preview.poly.xml").write_text("\n".join(polys + ["</additional>"]), encoding="utf-8")


def signal_program(cfg: dict, d: Path) -> list[str]:
    """Phases as (state, duration, name). Returns the movement per link for the report."""
    s = cfg["signal"]
    net = sumolib.net.readNet(str(d / "preview.net.xml"))
    conns = net.getTLSSecure("C").getConnections()
    n = max(c[2] for c in conns) + 1
    mv = [""] * n
    for inl, outl, k in conns:
        a, b = inl.getEdge().getID().split("_")[1], outl.getEdge().getID().split("_")[1]
        mv[k] = f"{a}_{turn_of(a, b)}"
    aps = cfg["geometry"]["approaches"]

    def state(active: str, own: str) -> str:
        """own = state of the active road's links. Right turns: a free right lane always has a
        yielding green ('g'); right turn on red is 'stop, then go if clear' ('s') while red."""
        out = []
        for m in mv:
            a, t = m.split("_")
            free = (t == "R" and aps[a]["right_turn"] == "free_lane") or t == "U"
            if a == active:
                out.append("g" if free and own != "G" else own)
            else:
                out.append("g" if free else ("s" if t == "R" else "r"))
        return "".join(out)

    phases = []
    for a in s["order"]:
        phases.append((state(a, "G"), s["green_s"][a], f"{a} green"))
        for k in range(s["flashing_green_s"]):              # flashing: alternate bright/dark green
            phases.append((state(a, "g" if k % 2 == 0 else "G"), 1, f"{a} flashing green"))
        phases.append((state(a, "y"), s["yellow_s"], f"{a} amber"))
        phases.append((state(a, "r"), s["all_red_s"], "all red"))
    xml = ['<additional>', '  <tlLogic id="C" type="static" programID="riyadh" offset="0">']
    xml += [f'    <phase duration="{dur}" state="{st}" name="{nm}"/>' for st, dur, nm in phases]
    xml += ['  </tlLogic>', '</additional>']
    (d / "preview.tls.xml").write_text("\n".join(xml), encoding="utf-8")
    cycle = sum(p[1] for p in phases)
    print(f"links ({n}): " + ", ".join(f"{k}:{m}" for k, m in enumerate(mv)))
    print(f"signal cycle {cycle} s: " + " -> ".join(f"{a} {s['green_s'][a]}s" for a in s["order"]))
    return mv


def routes(cfg: dict, d: Path) -> None:
    dm = cfg["demand"]
    xml = ['<routes>', '  <vType id="car" vClass="passenger" sigma="0.5"/>']
    for a, vph in dm["vph"].items():
        for t, share in dm["turns"].items():
            xml.append(f'  <flow id="{a}{t}" type="car" begin="0" end="{dm["duration_s"]}" '
                       f'vehsPerHour="{vph * share:.0f}" from="in_{a}_up" to="out_{destination(a, t)}_dn" '
                       f'departLane="best" departSpeed="max"/>')
    (d / "preview.rou.xml").write_text("\n".join(xml + ["</routes>"]), encoding="utf-8")


def sumocfg(cfg: dict, d: Path) -> Path:
    cx, cy = sumolib.net.readNet(str(d / "preview.net.xml")).getNode("C").getCoord()
    (d / "preview.view.xml").write_text(
        '<viewsettings>\n  <scheme name="real world"/>\n  <delay value="100"/>\n'
        f'  <viewport zoom="180" x="{cx:.0f}" y="{cy:.0f}"/>\n</viewsettings>\n', encoding="utf-8")
    p = d / "preview.sumocfg"
    p.write_text(f"""<configuration>
  <input>
    <net-file value="preview.net.xml"/>
    <route-files value="preview.rou.xml"/>
    <additional-files value="preview.tls.xml,preview.poly.xml"/>
  </input>
  <time><begin value="0"/><end value="{cfg['demand']['duration_s']}"/></time>
  <random_number><seed value="{cfg['seed']}"/></random_number>
  <gui_only><gui-settings-file value="preview.view.xml"/><start value="true"/></gui_only>
  <report><no-step-log value="true"/></report>
</configuration>
""", encoding="utf-8")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/riyadh_preview.yaml")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    d = ROOT / cfg["out_dir"]
    d.mkdir(parents=True, exist_ok=True)
    bars = write_inputs(cfg, d)
    netconvert(d)
    barriers(bars, d)
    signal_program(cfg, d)
    routes(cfg, d)
    p = sumocfg(cfg, d)
    if args.no_gui:
        subprocess.run([sumolib.checkBinary("sumo"), "-c", str(p), "--end", "900"], check=True)
        print("headless check ok")
    else:
        subprocess.Popen([sumolib.checkBinary("sumo-gui"), "-c", str(p)])
        print("sumo-gui started")


if __name__ == "__main__":
    main()
