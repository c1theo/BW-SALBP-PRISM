"""Zero-shared-code independent exact integer verifier for the Simple Assembly Line
Balancing Problem Type 1 (SALBP-1).

Explicitly checks EVERY physical and combinatorial invariant from raw blind inputs ONLY:
  1. Valid integer station assignment for every task i in 0..n-1: 1 <= station_of[i] <= num_stations.
  2. Exact non-empty station bijection: every station k in 1..num_stations receives load > 0.
  3. Exact cycle-time capacity: for every station k, sum_{i: s[i]==k} t[i] <= C.
  4. Exact precedence-DAG monotonicity: for every directed arc (u -> v), station_of[u] <= station_of[v].
  5. Exact task-time conservation: sum_k load[k] == sum_i t[i].
  6. Exact lower-bound soundness: if blind_lb is present, num_stations >= blind_lb.

ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any


def parse_blind_salbp(path: pathlib.Path) -> tuple[int, int, list[int], list[tuple[int, int]]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hdr = [int(x) for x in lines[0].split()]
    if len(hdr) != 3:
        raise ValueError(f"Invalid header in {path}")
    n, c, m_edges = hdr
    times = [int(x) for x in lines[1].split()]
    if len(times) != n:
        raise ValueError(f"Expected {n} task times, got {len(times)}")
    edges: list[tuple[int, int]] = []
    for ln in lines[2:]:
        u, v = (int(x) for x in ln.split())
        edges.append((u, v))
    if len(edges) != m_edges:
        raise ValueError(f"Expected {m_edges} edges, got {len(edges)}")
    return n, c, times, edges


def verify_certificate(blind_path: pathlib.Path, cert: dict[str, Any]) -> dict[str, Any]:
    n, c, times, edges = parse_blind_salbp(blind_path)

    for key in ("num_stations", "station_of"):
        if key not in cert:
            raise ValueError(f"Missing required key '{key}'")

    m = cert["num_stations"]
    if not isinstance(m, int) or isinstance(m, bool) or m <= 0 or m > n:
        raise ValueError(f"Invalid num_stations {m!r}")

    st = cert["station_of"]
    if not isinstance(st, list) or len(st) != n:
        raise ValueError(f"Invalid station_of length: {len(st) if isinstance(st, list) else type(st)}")

    loads = [0] * (m + 1)
    counts = [0] * (m + 1)
    for i, s in enumerate(st):
        if not isinstance(s, int) or isinstance(s, bool):
            raise ValueError(f"Non-integer station assignment {s!r} for task {i}")
        if not (1 <= s <= m):
            raise ValueError(f"Station {s} out of [1..{m}] for task {i}")
        loads[s] += times[i]
        counts[s] += 1

    # Check every station 1..m is non-empty and respects cycle time C
    for k in range(1, m + 1):
        if counts[k] == 0:
            raise ValueError(f"Empty phantom station {k}")
        if loads[k] > c:
            raise ValueError(f"Station {k} capacity violation: load {loads[k]} > cycle_time {c}")

    # Check exact task-time conservation
    total_t = sum(times)
    if sum(loads[1:]) != total_t:
        raise ValueError("Task-time conservation mismatch")

    # Check EVERY directed precedence edge (u -> v)
    for u, v in edges:
        if st[u] > st[v]:
            raise ValueError(f"Precedence violation on arc ({u} -> {v}): station {st[u]} > {st[v]}")

    if "cycle_time" in cert:
        if not isinstance(cert["cycle_time"], int) or isinstance(cert["cycle_time"], bool) or cert["cycle_time"] != c:
            raise ValueError(f"Cycle time mismatch: {cert['cycle_time']!r} != {c}")

    if "blind_lb" in cert:
        blb = cert["blind_lb"]
        if not isinstance(blb, int) or isinstance(blb, bool):
            raise ValueError(f"Invalid blind_lb {blb!r}")
        if m < blb:
            raise ValueError(f"Impossible num_stations {m} < blind_lb {blb}")

    idle_total = m * c - total_t
    efficiency_pct = 100.0 * total_t / (m * c)
    return {
        "n": n,
        "cycle_time": c,
        "num_stations": m,
        "edges_verified": len(edges),
        "tasks_verified": n,
        "stations_verified": m,
        "total_idle_time": idle_total,
        "line_efficiency_pct": round(efficiency_pct, 6),
        "drift": 0,
    }


def verify_file(blind_path: pathlib.Path, cert_path: pathlib.Path) -> dict[str, Any]:
    cert = json.loads(cert_path.read_text(encoding="utf-8"))
    return verify_certificate(blind_path, cert)


if __name__ == "__main__":
    import sys
    print(json.dumps(verify_file(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])), indent=2))
