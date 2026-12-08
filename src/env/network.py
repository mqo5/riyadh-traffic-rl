"""Build the Riyadh-style SUMO intersection from YAML: plain XML -> netconvert -> net + TLS programs
+ detectors (layout: configs/intersection.yaml and src/common/movements.py).

Outputs (in net_dir):
  intersection.net.xml   the network
  tls.add.xml            two signal programs with the same phase layout: "python" (stepped from
                         Python) and "actuated" (SUMO built-in). Per phase: green, flashing green
                         (one entry per second), amber, all-red. Right-turn lanes keep a yielding
                         green ('g') in every entry; U-turns never pass the signal.
  detectors.add.xml      per signal-controlled lane: E2 camera zone (may span several road sections),
                         E1 stop-line loop; per approach: E1 arrival loops at the start of the road
  decor.add.xml          concrete barriers beside the right-turn lanes (drawn in sumo-gui only)
  network_info.json      everything controllers, loggers and the camera need (NetworkInfo)
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.sax.saxutils import quoteattr

import sumolib

from src.common.config import IntersectionCfg
from src.common.movements import (
    bay_edge,
    destination,
    first_in_edge,
    in_edge,
    last_out_edge,
    movement_id,
    out_edge,
    rcv_edge,
    route_edges,
    turn_of,
    uturn_edge,
)

TLS_ID = "C"
NET_FILE = "intersection.net.xml"
TLS_FILE = "tls.add.xml"
DET_FILE = "detectors.add.xml"
DECOR_FILE = "decor.add.xml"
INFO_FILE = "network_info.json"
PYTHON_PROGRAM = "python"
ACTUATED_PROGRAM = "actuated"
POS = {"N": (0, 1), "E": (1, 0), "S": (0, -1), "W": (-1, 0)}


@dataclass
class NetworkInfo:
    """Static facts about the built network that controllers, loggers and the camera need."""

    tls_id: str
    approaches: list[str]
    link_movements: list[str]              # movement id per TLS link index
    free_links: list[int]                  # links with a yielding green in every entry (right turns)
    phase_names: list[str]
    stage_names: list[str]                 # program entries of one phase: green, flash..., yellow, all_red
    states: list[list[str]]                # per phase, one state per entry of stage_names
    in_lanes: dict[str, list[str]]         # approach -> signal-controlled stop-line lanes (kerb side first)
    zone_lanes: dict[str, list[str]]       # controlled lane -> SUMO lanes (upstream first) of its camera zone
    full_chains: dict[str, list[str]]      # controlled lane -> all its road sections (stop line first)
    lane_offsets: dict[str, float]         # SUMO lane in a zone (incl. internal) -> distance from its end
                                           # to the stop line
    lane_lengths: dict[str, float]         # every inbound lane (and zone internal lanes)
    approach_lanes: dict[str, list[str]]   # approach -> all inbound lanes (queues, waiting, reward)
    arrival_lanes: dict[str, list[str]]    # approach -> lanes with the arrival loops (road start)
    stop_edges: dict[str, str]             # approach -> stop-line edge
    net_file: str
    tls_file: str
    det_file: str
    decor_file: str
    prefix: str = ""                       # multi-junction: junction id; prefixes edge and detector ids ('' = single)

    def det(self, kind: str, approach: str, i: int) -> str:
        """Detector id: kind 'e2' (camera zone), 'e1s' (stop-line loop) or 'e1u' (arrival loop)."""
        return pid(self.prefix, f"{kind}_{approach}_{i}")

    @property
    def entries_per_phase(self) -> int:
        return len(self.stage_names)

    @property
    def green_states(self) -> list[str]:
        return [s[0] for s in self.states]

    def python_phase_index(self, phase: int, stage: str, k: int = 0) -> int:
        """Program index of the k-th entry of `stage` in `phase` (same layout in both programs)."""
        return self.entries_per_phase * phase + self.stage_names.index(stage) + k

    def stage_of(self, idx: int) -> tuple[int, str]:
        """(phase, stage) of a program index."""
        return idx // self.entries_per_phase, self.stage_names[idx % self.entries_per_phase]

    def dist_to_stop(self, lane: str, pos: float) -> float:
        """Distance (m) from a position on a zone lane to the stop line of its chain."""
        return self.lane_offsets[lane] + self.lane_lengths[lane] - pos

    def save(self, path: Path) -> None:
        d = asdict(self)
        if not d["prefix"]:
            del d["prefix"]                # single intersection: no prefix in the file
        path.write_text(json.dumps(d, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, net_dir: Path) -> "NetworkInfo":
        return cls(**json.loads((net_dir / INFO_FILE).read_text(encoding="utf-8")))


def _point(a: str, dist: float, side: int, off: float, centre: tuple[float, float] = (0.0, 0.0)
           ) -> tuple[float, float]:
    """Point on leg `a` at `dist` from the centre, `off` m from the road axis; side +1 = inbound
    carriageway, -1 = outbound (right-hand traffic)."""
    px, py = POS[a]
    rx, ry = -py, px                  # right of the inbound direction (-px, -py)
    return centre[0] + px * dist + side * rx * off, centre[1] + py * dist + side * ry * off


def pid(j: str, name: str) -> str:
    """Id of a node / edge / detector of junction j ('' = the single intersection: no prefix)."""
    return f"{j}.{name}" if j else name


def _fmt(pts) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)


def stop_line_turns(cfg: IntersectionCfg) -> list[list[str]]:
    """Movements per lane of the stop-line edge, kerb lane first."""
    n = cfg.lanes_per_direction
    lanes = [["T"] for _ in range(n - 1)] + [["L"]]
    if cfg.free_right_lane:
        return [["R"]] + lanes
    lanes[0].append("R")
    return lanes


def junction_plain(cfg: IntersectionCfg, j: str = "", centre: tuple[float, float] = (0.0, 0.0),
                   link_in: dict[str, tuple[str, str]] | None = None, link_out: dict[str, str] | None = None
                   ) -> tuple[list[str], list[str], list[str], list[tuple[str, int, float]]]:
    """Nodes, edges, connections and barriers (edge, lane k, length: between lanes k-1 and k over the
    last `length` metres) of one junction. j = id prefix ('' = the single intersection, TLS id 'C').
    Legs that join a neighbouring junction (multi-junction networks):
      link_in[a]  = (edge id, from node): this edge replaces the first inbound edge of leg a and starts
                    at the neighbour's node; it is created here, the far inbound node is not.
      link_out[a] = edge id that replaces the last outbound edge of leg a (created by the neighbour);
                    the far outbound node is not created."""
    link_in, link_out = link_in or {}, link_out or {}
    n, w, v = cfg.lanes_per_direction, cfg.lane_width_m, cfg.speed_limit_mps
    h, U, B, L = cfg.median_m / 2, cfg.u_turn_m, cfg.u_bay_m, cfg.approach_length_m
    r, u = int(cfg.free_right_lane), int(cfg.u_turn)
    off = h - u * w                       # median-side edge where the U-turn lane is cut out
    tls = j or TLS_ID
    cx, cy = centre
    nodes = [f'    <node id="{tls}" x="{cx:.0f}" y="{cy:.0f}" type="traffic_light" tl="{tls}"/>']

    def P(a, dist, side, o):
        return _point(a, dist, side, o, centre)

    def E(name):
        return pid(j, name)

    def edge(i, f, t, lanes, prio=3, shape=None, spread=None):
        extra = (f' shape="{_fmt(shape)}"' if shape else "") + (f' spreadType="{spread}"' if spread else "")
        return (f'    <edge id="{i}" from="{f}" to="{t}" numLanes="{lanes}" speed="{v}" width="{w}" '
                f'priority="{prio}"{extra}/>')

    def con(f, t, fl, tl):
        return f'    <connection from="{f}" to="{t}" fromLane="{fl}" toLane="{tl}"/>'
    edges, cons, bars = [], [], []
    for a in cfg.approaches:
        x = a.lower()
        first = link_in[a][0] if a in link_in else E(first_in_edge(a))
        last = link_out.get(a, E(last_out_edge(a)))
        for name, dist, side in [("far_in", L, 1), ("bay_in", U + B, 1), ("u_in", U, 1),
                                 ("u_out", U, -1), ("bay_out", U + B, -1), ("far_out", L, -1)]:
            if (name == "far_in" and a in link_in) or (name == "far_out" and a in link_out):
                continue
            px, py = P(a, dist, side, h)
            nodes.append(f'    <node id="{E(f"{x}_{name}")}" x="{px:.2f}" y="{py:.2f}" type="priority"/>')
        far_in = link_in[a][1] if a in link_in else E(f"{x}_far_in")
        edges += [
            edge(first, far_in, E(f"{x}_bay_in"), n),
            edge(E(bay_edge(a)), E(f"{x}_bay_in"), E(f"{x}_u_in"), n + u, shape=[P(a, U + B, 1, off), P(a, U, 1, off)]),
            edge(E(in_edge(a)), E(f"{x}_u_in"), tls, r + n, shape=[P(a, U, 1, h), P(a, 0, 1, h)]),
            edge(E(out_edge(a)), tls, E(f"{x}_u_out"), n, shape=[P(a, 0, -1, h), P(a, U, -1, h)]),
            edge(E(rcv_edge(a)), E(f"{x}_u_out"), E(f"{x}_bay_out"), n + u, shape=[P(a, U, -1, off), P(a, U + B, -1, off)]),
        ]
        if a not in link_out:
            edges.append(edge(last, E(f"{x}_bay_out"), E(f"{x}_far_out"), n))
        cons += [con(first, E(bay_edge(a)), i, i) for i in range(n)]
        cons += [con(E(bay_edge(a)), E(in_edge(a)), i, i + r) for i in range(n)]
        cons += [con(E(out_edge(a)), E(rcv_edge(a)), i, i) for i in range(n)]
        cons += [con(E(rcv_edge(a)), last, i, i) for i in range(n)]
        if r:
            cons.append(con(E(bay_edge(a)), E(in_edge(a)), 0, 0))        # kerb lane -> right-turn lane
            bars.append((E(in_edge(a)), 1, cfg.barrier_m))
        if u:   # own U-turn lane around the median nose, into its own lane, which merges later
            rad = h - w / 2
            px, py = POS[a]
            rx, ry = -py, px
            arc = [(cx + px * U + rad * (rx * math.cos(th) - px * math.sin(th)),
                    cy + py * U + rad * (ry * math.cos(th) - py * math.sin(th)))
                   for th in (math.pi * k / 8 for k in range(9))]
            edges.append(edge(E(uturn_edge(a)), E(f"{x}_u_in"), E(f"{x}_u_out"), 1, prio=1, shape=arc, spread="center"))
            cons += [con(first, E(bay_edge(a)), n - 1, n),               # left lane -> U-turn lane
                     con(E(bay_edge(a)), E(uturn_edge(a)), n, 0),
                     con(E(uturn_edge(a)), E(rcv_edge(a)), 0, n),
                     con(E(rcv_edge(a)), last, n, n - 1)]
        lanes = stop_line_turns(cfg)
        t_lanes = [i for i, mv in enumerate(lanes) if "T" in mv]
        for i, mv in enumerate(lanes):
            for t in mv:
                to = {"T": t_lanes.index(i) if "T" in mv else 0, "R": 0, "L": n - 1}[t]
                cons.append(con(E(in_edge(a)), E(out_edge(destination(cfg.approaches, a, t))), i, to))
    return nodes, edges, cons, bars


def write_plain(d: Path, stem: str, nodes: list[str], edges: list[str], cons: list[str]) -> None:
    (d / f"{stem}.nod.xml").write_text("<nodes>\n" + "\n".join(nodes) + "\n</nodes>\n", "utf-8")
    (d / f"{stem}.edg.xml").write_text("<edges>\n" + "\n".join(edges) + "\n</edges>\n", "utf-8")
    (d / f"{stem}.con.xml").write_text("<connections>\n" + "\n".join(cons) + "\n</connections>\n", "utf-8")


def _write_plain_xml(cfg: IntersectionCfg, d: Path) -> list[tuple[str, int, float]]:
    """Nodes, edges, connections of the single intersection. Returns the barriers."""
    nodes, edges, cons, bars = junction_plain(cfg)
    (d / "intersection.nod.xml").write_text("<nodes>\n" + "\n".join(nodes) + "\n</nodes>\n", "utf-8")
    (d / "intersection.edg.xml").write_text("<edges>\n" + "\n".join(edges) + "\n</edges>\n", "utf-8")
    (d / "intersection.con.xml").write_text("<connections>\n" + "\n".join(cons) + "\n</connections>\n", "utf-8")
    return bars


def _run_netconvert(d: Path, stem: str = "intersection", net_file: str = NET_FILE) -> None:
    cmd = [
        sumolib.checkBinary("netconvert"),
        "--node-files", str(d / f"{stem}.nod.xml"),
        "--edge-files", str(d / f"{stem}.edg.xml"),
        "--connection-files", str(d / f"{stem}.con.xml"),
        "--output-file", str(d / net_file),
        "--no-turnarounds", "true",
        "--tls.guess", "false",
        "--tls.discard-simple", "false",
        "--junctions.corner-detail", "5",
        "--no-warnings", "true",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _link_movements(net: sumolib.net.Net, approaches: list[str], j: str = "") -> list[str]:
    tls = net.getTLS(j or TLS_ID)
    n_links = max(link for _, _, link in tls.getConnections()) + 1
    movements = [""] * n_links
    for in_lane, out_lane, link in tls.getConnections():
        a = in_lane.getEdge().getID().removeprefix(pid(j, "in_"))
        b = out_lane.getEdge().getID().removeprefix(pid(j, "out_"))
        movements[link] = movement_id(a, turn_of(approaches, a, b))
    if "" in movements:
        raise RuntimeError("some TLS links have no movement")
    return movements


def _states(cfg: IntersectionCfg, movements: list[str], free: set[int]) -> tuple[list[str], list[list[str]]]:
    """Stage names of one phase and, per phase, the state of every entry."""
    F = cfg.timing.flash_green_s
    stage_names = ["green"] + ["flash"] * F + ["yellow", "all_red"]
    out = []
    for ph in cfg.phases:
        on = set(ph.movements)

        def st(c_on: str) -> str:
            return "".join("g" if k in free else (c_on if m in on else "r") for k, m in enumerate(movements))
        out.append([st("G")] + [st("g" if k % 2 == 0 else "G") for k in range(F)] + [st("y"), st("r")])
    covered = {m for ph in cfg.phases for m in ph.movements}
    missing = {m for k, m in enumerate(movements) if k not in free} - covered
    if missing:
        raise ValueError(f"movements never served by any phase: {sorted(missing)}")
    return stage_names, out


def _tls_xml(cfg: IntersectionCfg, stage_names: list[str], states: list[list[str]],
             free_lanes: list[str], tls_id: str = TLS_ID, wrap: bool = True) -> str:
    t = cfg.timing
    big = 100000  # python program: Python decides when to advance
    py = [f'    <tlLogic id="{tls_id}" type="static" programID="{PYTHON_PROGRAM}" offset="0">']
    act = [f'    <tlLogic id="{tls_id}" type="actuated" programID="{ACTUATED_PROGRAM}" offset="0">']
    a = cfg.actuated
    act += [
        f'        <param key="max-gap" value="{a.max_gap_s}"/>',
        f'        <param key="detector-gap" value="{a.detector_gap_s}"/>',
        f'        <param key="passing-time" value="{a.passing_time_s}"/>',
    ]
    # free right-turn lanes are 'g' in every phase: without this, their cars would extend every green
    act += [f'        <param key="{lane}" value="NO_DETECTOR"/>' for lane in free_lanes]
    fixed = {"flash": 1, "yellow": t.yellow_s, "all_red": t.all_red_s}
    for ph, sts in zip(cfg.phases, states):
        name = quoteattr(ph.name)
        gmin = math.ceil(cfg.min_green_for(ph))
        gmax = cfg.max_green_for(ph)
        for stage, state in zip(stage_names, sts):
            nm = f" name={name}" if stage == "green" else ""
            py.append(f'        <phase duration="{big}" state="{state}"{nm}/>')
            if stage == "green":
                act.append(f'        <phase duration="{gmin}" minDur="{gmin}" maxDur="{gmax}" state="{state}"{nm}/>')
            else:
                act.append(f'        <phase duration="{fixed[stage]}" state="{state}"/>')
    py.append("    </tlLogic>")
    act.append("    </tlLogic>")
    body = "\n".join(py + act)
    return "<additional>\n" + body + "\n</additional>\n" if wrap else body


def _zone(net: sumolib.net.Net, stop_lane: str, length: float, boundary: frozenset[str] = frozenset()
          ) -> tuple[list[str], list[str], dict[str, float], dict[str, float]]:
    """Walk upstream from a stop-line lane to the start of the road. Returns the normal lanes of the
    camera zone (upstream first, just enough to cover `length`), all normal lanes of the chain
    (stop line first), and for the whole chain the offsets (distance from each lane's end to the
    stop line, incl. internal lanes) and the lane lengths. The walk stops after an edge in `boundary`
    (multi-junction: the first edge of this junction's road, which a neighbour feeds)."""
    lanes, full, offsets, lengths = [stop_lane], [stop_lane], {stop_lane: 0.0}, {}
    cur = net.getLane(stop_lane)
    lengths[stop_lane] = cur.getLength()
    covered = cur.getLength()
    while cur.getEdge().getID() not in boundary:
        incoming = [c for conns in cur.getEdge().getIncoming().values() for c in conns
                    if c.getToLane().getID() == cur.getID()]
        if not incoming:
            break
        c = incoming[0]                   # each signal-controlled lane has a single feeding lane
        nxt_off = offsets[cur.getID()] + lengths[cur.getID()]
        via = c.getViaLaneID()
        if via:
            vl = net.getLane(via)
            offsets[via], lengths[via] = nxt_off, vl.getLength()
            nxt_off += vl.getLength()
            covered += vl.getLength()
        cur = c.getFromLane()
        offsets[cur.getID()], lengths[cur.getID()] = nxt_off, cur.getLength()
        if covered < length:
            lanes.insert(0, cur.getID())
        full.append(cur.getID())
        covered += cur.getLength()
    return lanes, full, offsets, lengths


def _detectors_xml(cfg: IntersectionCfg, info: dict, wrap: bool = True) -> str:
    sink = os.devnull
    j = info.get("prefix", "")
    out = ["<additional>"] if wrap else []
    zone_len = cfg.detectors.e2_length_m
    for a in cfg.approaches:
        for i, lane in enumerate(info["in_lanes"][a]):
            chain = info["zone_lanes"][lane]
            first = chain[0]
            # start on the first lane so that the zone ends at the stop line and is zone_len long
            start = max(0.0, info["lane_offsets"][first] + info["lane_lengths"][first] - zone_len)
            stop_len = info["lane_lengths"][lane]
            if len(chain) == 1:
                out.append(f'    <laneAreaDetector id="{pid(j, f"e2_{a}_{i}")}" lane="{lane}" '
                           f'pos="{max(0.0, start):.2f}" '
                           f'length="{min(zone_len, stop_len):.2f}" period="86400" file="{sink}"/>')
            else:
                out.append(f'    <laneAreaDetector id="{pid(j, f"e2_{a}_{i}")}" lanes="{" ".join(chain)}" '
                           f'pos="{max(0.0, start):.2f}" endPos="{stop_len:.2f}" period="86400" file="{sink}"/>')
            out.append(f'    <inductionLoop id="{pid(j, f"e1s_{a}_{i}")}" lane="{lane}" pos="{stop_len - 1.0:.2f}" '
                       f'period="86400" file="{sink}"/>')
        for i, lane in enumerate(info["arrival_lanes"][a]):
            out.append(f'    <inductionLoop id="{pid(j, f"e1u_{a}_{i}")}" lane="{lane}" '
                       f'pos="{cfg.detectors.upstream_loop_pos_m:.2f}" period="86400" file="{sink}"/>')
    if wrap:
        out.append("</additional>")
    return "\n".join(out) + "\n"


def _decor_xml(bars: list[tuple[str, int, float]], net: sumolib.net.Net) -> str:
    """Concrete barriers drawn as grey bars between lanes k-1 and k over the last metres of an edge."""
    out = ["<additional>"]
    for j, (eid, k, length) in enumerate(bars):
        e = net.getEdge(eid)
        sa, sb = e.getLane(k - 1).getShape(), e.getLane(k).getShape()
        (x0, y0), (x1, y1) = sa[-2], sa[-1]
        (_, _), (u1, v1) = sb[-2], sb[-1]
        bx, by = (x1 + u1) / 2, (y1 + v1) / 2
        dx, dy = x1 - x0, y1 - y0
        f = min(length, e.getLength()) / (dx * dx + dy * dy) ** 0.5
        out.append(f'    <poly id="barrier_{j}_{eid}" type="barrier" color="170,170,170" fill="0" '
                   f'lineWidth="0.8" layer="5" shape="{_fmt([(bx - dx * f, by - dy * f), (bx, by)])}"/>')
    out.append("</additional>")
    return "\n".join(out) + "\n"


def build_network(cfg: IntersectionCfg, net_dir: Path) -> NetworkInfo:
    """Generate all network files into net_dir and return the NetworkInfo."""
    net_dir.mkdir(parents=True, exist_ok=True)
    bars = _write_plain_xml(cfg, net_dir)
    _run_netconvert(net_dir)
    net = sumolib.net.readNet(str(net_dir / NET_FILE), withInternal=True)
    info, (stage_names, states, free_lanes) = junction_info(cfg, net)
    (net_dir / TLS_FILE).write_text(_tls_xml(cfg, stage_names, states, free_lanes), encoding="utf-8")
    (net_dir / DET_FILE).write_text(_detectors_xml(cfg, info), encoding="utf-8")
    (net_dir / DECOR_FILE).write_text(_decor_xml(bars, net), encoding="utf-8")
    ni = NetworkInfo(**info)
    ni.save(net_dir / INFO_FILE)
    return ni


def junction_info(cfg: IntersectionCfg, net: sumolib.net.Net, j: str = "", first_edges: dict[str, str] | None = None,
                  files: tuple[str, str, str, str] = (NET_FILE, TLS_FILE, DET_FILE, DECOR_FILE)
                  ) -> tuple[dict, tuple[list[str], list[list[str]], list[str]]]:
    """NetworkInfo fields of junction j (prefix '' = the single intersection) in a built network, and
    (stage names, states, free right-turn lanes) for its signal programs. first_edges: approach -> id of
    the first edge of its road when it is not the junction's own (a link fed by a neighbouring junction)."""
    E = lambda name: pid(j, name)  # noqa: E731
    first = {a: (first_edges or {}).get(a, E(first_in_edge(a))) for a in cfg.approaches}
    movements = _link_movements(net, cfg.approaches, j)
    free = {k for k, m in enumerate(movements) if m.endswith("_R") and cfg.free_right_lane}
    stage_names, states = _states(cfg, movements, free)

    r = int(cfg.free_right_lane)
    n = cfg.lanes_per_direction
    in_lanes = {a: [f"{E(in_edge(a))}_{r + i}" for i in range(n)] for a in cfg.approaches}
    zone_lanes, full_chains, offsets, lengths = {}, {}, {}, {}
    boundary = frozenset(first.values()) if j else frozenset()
    for a in cfg.approaches:
        for lane in in_lanes[a]:
            chain, full, off, ln = _zone(net, lane, cfg.detectors.e2_length_m, boundary)
            zone_lanes[lane] = chain
            full_chains[lane] = full
            offsets.update(off)
            lengths.update(ln)
    approach_lanes = {}
    for a in cfg.approaches:
        ids = [ln.getID() for e in (first[a], E(bay_edge(a)), E(in_edge(a))) for ln in net.getEdge(e).getLanes()]
        approach_lanes[a] = ids
        for lid in ids:
            lengths.setdefault(lid, net.getLane(lid).getLength())
    info = dict(
        tls_id=j or TLS_ID,
        approaches=list(cfg.approaches),
        link_movements=movements,
        free_links=sorted(free),
        phase_names=[p.name for p in cfg.phases],
        stage_names=stage_names,
        states=states,
        in_lanes=in_lanes,
        zone_lanes=zone_lanes,
        full_chains=full_chains,
        lane_offsets=offsets,
        lane_lengths=lengths,
        approach_lanes=approach_lanes,
        arrival_lanes={a: [f"{first[a]}_{i}" for i in range(n)] for a in cfg.approaches},
        stop_edges={a: E(in_edge(a)) for a in cfg.approaches},
        net_file=files[0],
        tls_file=files[1],
        det_file=files[2],
        decor_file=files[3],
    )
    if j:
        info["prefix"] = j
    free_lanes = [f"{E(in_edge(a))}_0" for a in cfg.approaches] if cfg.free_right_lane else []
    return info, (stage_names, states, free_lanes)


def all_route_edges(cfg: IntersectionCfg) -> dict[str, list[str]]:
    """Edge list per movement id (see movements.route_edges)."""
    turns = ["L", "T", "R"] + (["U"] if cfg.u_turn else [])
    return {movement_id(a, t): route_edges(cfg.approaches, a, t) for a in cfg.approaches for t in turns}
