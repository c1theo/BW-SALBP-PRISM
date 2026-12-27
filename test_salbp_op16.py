"""Zero-trust independent verification test suite for BW-SALBP-PRISM.

Covers:
  1. Manifest integrity, 25/25 Scholl graph cross-audit confirmation, and strict input blindness.
  2. Live cleanroom -Wall -Wextra -Werror compilation + exact 2^12 = 4,096 subset-DP --self-test.
  3. 15/15 hostile negative-control mutations rejected by verify_salbp.py.
  4. Full independent replay of ALL 269/269 persisted .salbp.json certificates (0 capacity
     violations, 0 precedence violations, 0 drift, 0 impossible OPT beats) + combined SHA-256
     + independent 1,076-run Wilcoxon recomputation.
  5. Generic cleanroom hygiene scan across all project text files (0 em/en dashes, 0 hardcoded
     local user paths, 0 stray social handles).

Uses strictly generic regex patterns and pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib
import re
import subprocess
import tempfile

import pytest
from scipy.stats import wilcoxon

from verify_salbp import parse_blind_salbp, verify_certificate, verify_file

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
MANIFEST_PATH = DATA_DIR / "manifest_salbp_269_sha256.json"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"


def _sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_1_manifest_and_blindness() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["total_instances"] == 269
    assert manifest["total_graphs"] == 25
    assert manifest["graphs_cross_audited_exact"] == 25
    assert len(manifest["instances"]) == 269

    for inst in manifest["instances"]:
        bpath = ROOT / inst["blind_file"]
        assert bpath.exists(), f"Missing blind file {bpath}"
        assert _sha256(bpath) == inst["blind_sha256"]
        n, c, times, edges = parse_blind_salbp(bpath)
        assert n == inst["n"] and c == inst["cycle_time"] and len(edges) == inst["m_edges"]
        # Verify strictly integer tokens only (zero m*, LB/UB, or graph-name leakage)
        for tok in bpath.read_text(encoding="utf-8").split():
            assert tok.isdigit(), f"Non-integer token {tok!r} in {bpath.name}"


def test_2_live_compile_and_exact_dp_self_test() -> None:
    cpp_path = ROOT / "bw_salbp_prism.cpp"
    assert cpp_path.exists()
    with tempfile.TemporaryDirectory() as td:
        out_bin = pathlib.Path(td) / "bw_salbp_prism_test.exe"
        cmd = [
            "g++",
            "-O3",
            "-march=native",
            "-fopenmp",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(cpp_path),
            "-o",
            str(out_bin),
        ]
        comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert comp.returncode == 0, f"Compile failed:\nSTDOUT:{comp.stdout}\nSTDERR:{comp.stderr}"
        assert comp.stderr.strip() == "", f"Unexpected compiler warnings: {comp.stderr}"

        st = subprocess.run([str(out_bin), "--self-test"], capture_output=True, text=True, check=False)
        assert st.returncode == 0, f"Self-test failed: {st.stdout} {st.stderr}"
        assert "SELF_TEST PASS: exact_dp_states=4096" in st.stdout
        assert "violations=0" in st.stdout


def test_3_hostile_verifier_negative_controls() -> None:
    bpath = DATA_DIR / "blind" / "salbp_001.salbp"
    cpath = CERTS_DIR / "salbp_001.salbp.json"
    n, c, times, edges = parse_blind_salbp(bpath)
    good = json.loads(cpath.read_text(encoding="utf-8"))
    v_good = verify_certificate(bpath, good)
    assert v_good["drift"] == 0 and v_good["tasks_verified"] == n

    hostile_cases: list[tuple[str, dict]] = []

    x = copy.deepcopy(good); x.pop("num_stations"); hostile_cases.append(("missing_num_stations", x))
    x = copy.deepcopy(good); x.pop("station_of"); hostile_cases.append(("missing_station_of", x))
    x = copy.deepcopy(good); x["num_stations"] = True; hostile_cases.append(("bool_num_stations", x))
    x = copy.deepcopy(good); x["num_stations"] = 0; hostile_cases.append(("zero_stations", x))
    x = copy.deepcopy(good); x["station_of"] = good["station_of"][:-1]; hostile_cases.append(("short_station_of", x))
    x = copy.deepcopy(good); x["station_of"] = good["station_of"] + [1]; hostile_cases.append(("long_station_of", x))
    x = copy.deepcopy(good); x["station_of"][0] = True; hostile_cases.append(("bool_station_id", x))
    x = copy.deepcopy(good); x["station_of"][0] = 0; hostile_cases.append(("zero_station_id", x))
    x = copy.deepcopy(good); x["station_of"][0] = good["num_stations"] + 1; hostile_cases.append(("oob_station_id", x))
    x = copy.deepcopy(good); x["num_stations"] = good["num_stations"] + 1; hostile_cases.append(("empty_phantom_station", x))
    # Capacity overflow: collapse all tasks onto station 1
    x = copy.deepcopy(good); x["num_stations"] = 1; x["station_of"] = [1] * n; hostile_cases.append(("capacity_overflow", x))
    # Precedence DAG reversal: pick an edge (u -> v) and reverse stations across all stations
    u0, v0 = edges[0]
    x = copy.deepcopy(good); x["station_of"][u0] = good["num_stations"]; x["station_of"][v0] = 1; hostile_cases.append(("precedence_violation", x))
    x = copy.deepcopy(good); x["cycle_time"] = c + 1; hostile_cases.append(("cycle_time_mismatch", x))
    x = copy.deepcopy(good); x["blind_lb"] = good["num_stations"] + 1; hostile_cases.append(("impossible_blind_lb", x))
    x = copy.deepcopy(good); x["blind_lb"] = "21"; hostile_cases.append(("non_int_blind_lb", x))

    assert len(hostile_cases) == 15
    for label, bad_cert in hostile_cases:
        with pytest.raises(ValueError, match=r".+"):
            verify_certificate(bpath, bad_cert)


def test_4_independent_269_cert_replay_and_wilcoxon() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    push = json.loads((RESULTS_DIR / "salbp_push_all_269.json").read_text(encoding="utf-8"))
    abl = json.loads((RESULTS_DIR / "salbp_ablation_1076.json").read_text(encoding="utf-8"))
    summary = json.loads((RESULTS_DIR / "salbp_prism_summary.json").read_text(encoding="utf-8"))

    assert len(push["rows"]) == 269
    assert len(abl["rows"]) == 269
    assert abl["total_runs"] == 1076

    by_id = {x["id"]: x for x in manifest["instances"]}
    tot_tasks = 0
    tot_edges = 0
    tot_stations = 0
    cert_hashes = []

    for row in push["rows"]:
        iid = row["id"]
        inst = by_id[iid]
        bpath = ROOT / inst["blind_file"]
        cpath = ROOT / row["cert_file"]
        assert cpath.exists()
        chash = _sha256(cpath)
        assert chash == row["cert_sha256"]
        cert_hashes.append(f"{iid}:{chash}")

        v = verify_file(bpath, cpath)
        assert v["num_stations"] == row["num_stations"]
        assert v["drift"] == 0
        assert row["num_stations"] >= row["blind_lb"]
        assert row["num_stations"] >= inst["m_opt_known"]
        tot_tasks += v["tasks_verified"]
        tot_edges += v["edges_verified"]
        tot_stations += v["stations_verified"]

    assert tot_tasks == push["summary"]["total_tasks_verified"]
    assert tot_edges == push["summary"]["total_edges_verified"]
    assert tot_stations == push["summary"]["total_stations_verified"]
    combined = hashlib.sha256(("\n".join(cert_hashes) + "\n").encode("utf-8")).hexdigest()
    assert combined == push["summary"]["combined_269_certs_sha256"]
    assert combined == summary["part_b_push_269"]["combined_269_certs_sha256"]

    # Independent recomputation of all 3 paired Wilcoxon tests from raw 1,076-run table
    prism_m = [r["arms"]["BW_SALBP_PRISM"]["num_stations"] for r in abl["rows"]]
    for baseline in ["RPW_HelgesonBirnie", "MultiRule_TPG", "Hoffmann_Classic"]:
        other_m = [r["arms"][baseline]["num_stations"] for r in abl["rows"]]
        diffs = [o - p for o, p in zip(other_m, prism_m)]
        stat, pval = wilcoxon(diffs, alternative="greater", zero_method="wilcox")
        rec = abl["paired_wilcoxon"][f"BW_SALBP_PRISM_vs_{baseline}"]
        assert rec["wins"] == sum(1 for d in diffs if d > 0)
        assert rec["ties"] == sum(1 for d in diffs if d == 0)
        assert rec["losses"] == sum(1 for d in diffs if d < 0)
        assert abs(rec["wilcoxon_stat"] - float(stat)) < 1e-6
        assert abs(rec["wilcoxon_p_one_sided"] - float(pval)) < 1e-12
        assert pval < 1e-5


def test_5_hygiene_and_generic_zero_leak_scan() -> None:
    em_dash = "\u2014"
    en_dash = "\u2013"
    local_path_re = re.compile(r"([A-Za-z]:\\Users\\[A-Za-z0-9_-]+|/Users/[A-Za-z0-9_-]+/|/home/[A-Za-z0-9_-]+/)")
    handle_re = re.compile(r"(?<![A-Za-z0-9._%+-])@[A-Za-z0-9_-]+")

    exts = {".py", ".cpp", ".md", ".json"}
    scanned = 0
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith("official_data/raw/") or rel.startswith(".pytest_cache/"):
            continue
        txt = p.read_text(encoding="utf-8")
        scanned += 1
        assert em_dash not in txt, f"Em dash found in {rel}"
        assert en_dash not in txt, f"En dash found in {rel}"
        assert local_path_re.search(txt) is None, f"Hardcoded local path found in {rel}"
        if p.name != pathlib.Path(__file__).name:
            assert handle_re.search(txt) is None, f"Stray handle token found in {rel}"

    assert scanned >= 10
    assert (RESULTS_DIR / "salbp_prism_dashboard.png").stat().st_size > 50_000
    assert (ROOT / "BW_SALBP_PRISM_PAPER.md").stat().st_size > 2_000
