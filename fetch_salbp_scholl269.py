"""Fetch ALL 269 official Scholl (1993, 1999) Simple Assembly Line Balancing Problem
Type 1 (SALBP-1) benchmark instances directly from the official Armin Scholl archive
(https://assembly-line-balancing.de/wp-content/uploads/2017/01/SALBP-data-sets.zip).

Cross-verifies every one of the 25 .IN2 precedence graphs (n, min_t, max_t, sum_t)
against the official 'Precedence graphs' table inside SALBP data sets.xlsx, extracts
all 269 official (graph, cycle_time C, m*_lb, m*_ub) rows from 'SALBP-1 data set',
writes 269 strictly blind canonical .salbp files (integer n, C, m_edges, task times,
and 0-indexed directed edges ONLY; ZERO m*/LB/UB metadata), and pins all SHA-256
digests in official_data/manifest_salbp_269_sha256.json.

ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

import hashlib
import io
import json
import pathlib
import re
import urllib.request
import zipfile

import openpyxl

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
RAW_DIR = DATA_DIR / "raw"
BLIND_DIR = DATA_DIR / "blind"

OFFICIAL_ZIP_URL = "https://assembly-line-balancing.de/wp-content/uploads/2017/01/SALBP-data-sets.zip"

# Exact canonical mapping from Excel 'SALBP-1 data set' graph names to official .IN2 files
NAME_TO_IN2 = {
    "arcus1": "ARC83.IN2",
    "arcus2": "ARC111.IN2",
    "barthold": "BARTHOLD.IN2",
    "barthol2": "BARTHOL2.IN2",
    "bowman": "BOWMAN8.IN2",
    "buxey": "BUXEY.IN2",
    "gunther": "GUNTHER.IN2",
    "hahn": "HAHN.IN2",
    "heskiaoff": "HESKIA.IN2",
    "heskia": "HESKIA.IN2",
    "jackson": "JACKSON.IN2",
    "jaeschke": "JAESCHKE.IN2",
    "kilbridge": "KILBRID.IN2",
    "kilbrid": "KILBRID.IN2",
    "lutz1": "LUTZ1.IN2",
    "lutz2": "LUTZ2.IN2",
    "lutz3": "LUTZ3.IN2",
    "mansoor": "MANSOOR.IN2",
    "mertens": "MERTENS.IN2",
    "mitchell": "MITCHELL.IN2",
    "mukherje": "MUKHERJE.IN2",
    "roszieg": "ROSZIEG.IN2",
    "sawyer": "SAWYER30.IN2",
    "scholl": "SCHOLL.IN2",
    "tonge": "TONGE70.IN2",
    "warnecke": "WARNECKE.IN2",
    "wee-mag": "WEE-MAG.IN2",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_in2(text: str) -> tuple[int, list[int], list[tuple[int, int]]]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    n = int(lines[0])
    times = [int(lines[1 + i]) for i in range(n)]
    edges: list[tuple[int, int]] = []
    seen = set()
    for ln in lines[1 + n:]:
        parts = re.split(r"[,\s]+", ln.strip())
        if len(parts) < 2:
            continue
        u, v = int(parts[0]), int(parts[1])
        if u == -1 and v == -1:
            break
        assert 1 <= u <= n and 1 <= v <= n and u != v
        e = (u - 1, v - 1)
        if e not in seen:
            seen.add(e)
            edges.append(e)
    return n, times, edges


def write_blind_salbp(n: int, c: int, times: list[int], edges: list[tuple[int, int]], out_path: pathlib.Path) -> str:
    lines = [f"{n} {c} {len(edges)}", " ".join(str(x) for x in times)]
    for u, v in edges:
        lines.append(f"{u} {v}")
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    out_path.write_bytes(payload)
    return sha256_bytes(payload)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    BLIND_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = RAW_DIR / "SALBP-data-sets.zip"
    if not zip_path.exists():
        req = urllib.request.Request(OFFICIAL_ZIP_URL, headers={"User-Agent": "BW-SALBP-PRISM/1.0"})
        zip_bytes = urllib.request.urlopen(req, timeout=30).read()
        zip_path.write_bytes(zip_bytes)
    else:
        zip_bytes = zip_path.read_bytes()

    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    wb = openpyxl.load_workbook(io.BytesIO(zf.read("SALBP data sets.xlsx")), data_only=True)

    # 1. Parse and cross-audit all 25 .IN2 precedence graphs against the official Excel table
    ws_pg = wb["Precedence graphs"]
    excel_pg_meta: dict[str, tuple[int, int, int, int]] = {}
    for r in range(20, ws_pg.max_row + 1):
        fname = ws_pg.cell(r, 1).value
        if isinstance(fname, str) and fname.strip().upper().endswith(".IN2"):
            key = fname.strip().upper()
            n_val = int(str(ws_pg.cell(r, 3).value).strip())
            tmin = int(str(ws_pg.cell(r, 4).value).strip())
            tmax = int(str(ws_pg.cell(r, 5).value).strip())
            tsum = int(str(ws_pg.cell(r, 6).value).strip())
            excel_pg_meta[key] = (n_val, tmin, tmax, tsum)

    graphs: dict[str, dict] = {}
    raw_in2_hashes: dict[str, dict] = {}
    cross_audited = 0
    for entry in sorted(zf.namelist()):
        if not entry.upper().endswith(".IN2"):
            continue
        fname = pathlib.Path(entry).name.upper()
        raw_b = zf.read(entry)
        (RAW_DIR / fname).write_bytes(raw_b)
        n, times, edges = parse_in2(raw_b.decode("latin-1"))
        raw_in2_hashes[fname] = {
            "bytes": len(raw_b),
            "sha256": sha256_bytes(raw_b),
            "n": n,
            "m_edges": len(edges),
            "sum_t": sum(times),
            "max_t": max(times),
        }
        if fname in excel_pg_meta:
            en, etmin, etmax, etsum = excel_pg_meta[fname]
            assert (n, min(times), max(times), sum(times)) == (en, etmin, etmax, etsum), (
                f"Mismatch on {fname}: parsed {(n, min(times), max(times), sum(times))} vs Excel {(en, etmin, etmax, etsum)}"
            )
            cross_audited += 1
        graphs[fname] = {"n": n, "times": times, "edges": edges}

    assert len(graphs) == 25, f"Expected 25 IN2 graphs, got {len(graphs)}"
    assert cross_audited == 25, f"Expected 25/25 Excel cross-audits, got {cross_audited}"

    # 2. Parse ALL 269 official SALBP-1 benchmark rows from 'SALBP-1 data set'
    ws1 = wb["SALBP-1 data set"]
    instances = []
    idx = 0
    for r in range(26, ws1.max_row + 1):
        gname_raw = ws1.cell(r, 1).value
        c_raw = ws1.cell(r, 2).value
        m_raw = ws1.cell(r, 3).value
        if gname_raw is None or c_raw is None or m_raw is None:
            continue
        gname = str(gname_raw).strip()
        key = gname.lower()
        if key not in NAME_TO_IN2:
            continue
        c_val = int(str(c_raw).strip())
        if isinstance(m_raw, (int, float)):
            m_lb = int(m_raw)
            m_ub = int(m_raw)
            opt_proven_1999 = True
        else:
            ms = str(m_raw).strip()
            mm = re.match(r"^\[\s*(\d+)\s*,\s*(\d+)\s*\]$", ms)
            assert mm, f"Unexpected m* token {ms!r} at row {r}"
            m_lb = int(mm.group(1))
            m_ub = int(mm.group(2))
            opt_proven_1999 = False
        salome_lb = int(ws1.cell(r, 5).value)
        salome_ub = int(ws1.cell(r, 6).value)

        idx += 1
        in2_name = NAME_TO_IN2[key]
        g = graphs[in2_name]
        assert c_val >= max(g["times"]), f"Cycle time {c_val} < max_t on {gname}"

        inst_id = f"salbp_{idx:03d}"
        bpath = BLIND_DIR / f"{inst_id}.salbp"
        bhash = write_blind_salbp(g["n"], c_val, g["times"], g["edges"], bpath)

        # Known modern exact optimum: Sewell & Jacobson (INFORMS JOC 2012) proved Wee-Mag c=47 has m* = 32
        m_opt_exact = 32 if (key == "wee-mag" and c_val == 47) else m_ub
        instances.append({
            "id": inst_id,
            "index": idx,
            "graph": gname,
            "in2_file": in2_name,
            "n": g["n"],
            "m_edges": len(g["edges"]),
            "cycle_time": c_val,
            "sum_t": sum(g["times"]),
            "scholl1999_lb": m_lb,
            "scholl1999_ub": m_ub,
            "scholl1999_proven": opt_proven_1999,
            "m_opt_known": m_opt_exact,
            "salome1999_lb": salome_lb,
            "salome1999_ub": salome_ub,
            "blind_file": f"official_data/blind/{inst_id}.salbp",
            "blind_sha256": bhash,
        })

    assert len(instances) == 269, f"Expected 269 SALBP-1 instances, got {len(instances)}"

    manifest = {
        "benchmark": "Official Scholl (1993, 1999) 269 Simple Assembly Line Balancing Problem Type 1 (SALBP-1) Benchmark Suite across All 25 Precedence Graphs (n = 7..297)",
        "source_url": OFFICIAL_ZIP_URL,
        "archive_bytes": len(zip_bytes),
        "archive_sha256": sha256_bytes(zip_bytes),
        "total_graphs": len(graphs),
        "graphs_cross_audited_exact": cross_audited,
        "total_instances": len(instances),
        "raw_in2_files": raw_in2_hashes,
        "instances": instances,
    }
    (DATA_DIR / "manifest_salbp_269_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"FETCHED & CROSS-AUDITED ALL {len(instances)} OFFICIAL SCHOLL SALBP-1 INSTANCES ({cross_audited}/25 graphs verified)!")


if __name__ == "__main__":
    main()
