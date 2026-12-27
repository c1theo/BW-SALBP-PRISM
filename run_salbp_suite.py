"""Run the complete 1,345-run BW-SALBP-PRISM benchmark suite on ALL 269 official
Scholl (1993, 1999) Simple Assembly Line Balancing Problem Type 1 (SALBP-1)
instances across all 25 precedence graphs (n = 7..297):
  - Part A: 269 x 4 = 1,076 equal-time 1-thread controlled ablation runs comparing
    RPW_HelgesonBirnie, MultiRule_TPG, Hoffmann_Classic, and BW_SALBP_PRISM with
    exact paired W-T-L and one-sided paired Wilcoxon signed-rank tests (N = 269).
  - Part B: 269 deep 8-thread multi-island push runs with full certificate
    persistence (results/certs/salbp_001..269.salbp.json) and zero-shared-code
    independent exact integer verification via verify_salbp.py.

Uses ThreadPoolExecutor (Windows-safe with scipy; releases GIL in native C++).
ZERO hardcoded local paths: uses pathlib.Path(__file__).resolve().parent.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import time
from typing import Any

from scipy.stats import wilcoxon

from verify_salbp import verify_file

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "official_data"
MANIFEST_PATH = DATA_DIR / "manifest_salbp_269_sha256.json"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"
BIN_PATH = ROOT / ("bw_salbp_prism.exe" if (ROOT / "bw_salbp_prism.exe").exists() else "bw_salbp_prism")

ARMS = [
    ("RPW_HelgesonBirnie", "rpw"),
    ("MultiRule_TPG", "multi_prio"),
    ("Hoffmann_Classic", "hoffmann"),
    ("BW_SALBP_PRISM", "prism"),
]

RESULT_RE = re.compile(
    r"RESULT\s+mode=(\S+)\s+n=(\d+)\s+C=(\d+)\s+stations=(\d+)\s+blind_lb=(\d+)"
    r"\s+proven_opt=(\d+)\s+evals=(\d+)\s+bbr_nodes=(\d+)\s+elapsed=([0-9.]+)"
)


def part_b_budget(n: int) -> float:
    if n < 75:
        return 1.0
    if n < 140:
        return 2.5
    return 4.0


def run_solver(
    blind_path: pathlib.Path,
    mode: str,
    budget_sec: float,
    threads: int,
    seed: int,
    cert_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    cmd = [
        str(BIN_PATH),
        "--input",
        str(blind_path),
        "--mode",
        mode,
        "--time",
        f"{budget_sec:.3f}",
        "--threads",
        str(threads),
        "--seed",
        str(seed),
    ]
    if cert_path is not None:
        cmd.extend(["--cert", str(cert_path)])
    out = subprocess.check_output(cmd, text=True)
    m = RESULT_RE.search(out)
    if not m:
        raise RuntimeError(f"Unparseable solver output for {blind_path.name} ({mode}): {out!r}")
    return {
        "mode": m.group(1),
        "n": int(m.group(2)),
        "cycle_time": int(m.group(3)),
        "num_stations": int(m.group(4)),
        "blind_lb": int(m.group(5)),
        "proven_opt": int(m.group(6)) == 1,
        "evals": int(m.group(7)),
        "bbr_nodes": int(m.group(8)),
        "elapsed_sec": float(m.group(9)),
    }


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_part_a(instances: list[dict[str, Any]]) -> dict[str, Any]:
    print("=== PART A: 269 x 4 = 1,076 EQUAL-TIME 1T CONTROLLED ABLATION ===", flush=True)
    t0 = time.perf_counter()
    budget = 0.25

    tasks = []
    for inst in instances:
        for arm_name, mode in ARMS:
            tasks.append((inst, arm_name, mode, budget))

    def _exec(task):
        inst, arm_name, mode, b = task
        bpath = ROOT / inst["blind_file"]
        r = run_solver(bpath, mode, b, threads=1, seed=42, cert_path=None)
        return inst["id"], arm_name, r

    raw_map: dict[tuple[str, str], dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for iid, arm_name, r in ex.map(_exec, tasks):
            raw_map[(iid, arm_name)] = r

    rows = []
    for inst in instances:
        iid = inst["id"]
        m_opt = inst["m_opt_known"]
        blb = raw_map[(iid, "BW_SALBP_PRISM")]["blind_lb"]
        rec: dict[str, Any] = {
            "id": iid,
            "graph": inst["graph"],
            "n": inst["n"],
            "cycle_time": inst["cycle_time"],
            "blind_lb": blb,
            "m_opt_known": m_opt,
            "salome1999_ub": inst["salome1999_ub"],
            "arms": {},
        }
        for arm_name, _ in ARMS:
            r = raw_map[(iid, arm_name)]
            assert r["blind_lb"] == blb
            assert r["num_stations"] >= m_opt, f"Impossible beat on {iid} ({arm_name}): {r['num_stations']} < {m_opt}"
            gap_opt = 100.0 * (r["num_stations"] - m_opt) / m_opt
            gap_lb = 100.0 * (r["num_stations"] - blb) / blb
            rec["arms"][arm_name] = {
                "num_stations": r["num_stations"],
                "excess_stations": r["num_stations"] - m_opt,
                "gap_to_opt_pct": round(gap_opt, 6),
                "gap_to_lb_pct": round(gap_lb, 6),
                "blind_opt": r["proven_opt"],
                "evals": r["evals"],
                "elapsed_sec": r["elapsed_sec"],
            }
        rows.append(rec)

    arm_summary: dict[str, Any] = {}
    for arm_name, _ in ARMS:
        gaps = [row["arms"][arm_name]["gap_to_opt_pct"] for row in rows]
        gaps_lb = [row["arms"][arm_name]["gap_to_lb_pct"] for row in rows]
        excess = [row["arms"][arm_name]["excess_stations"] for row in rows]
        opt_hits = sum(1 for row in rows if row["arms"][arm_name]["num_stations"] == row["m_opt_known"])
        bopts = sum(1 for row in rows if row["arms"][arm_name]["blind_opt"])
        arm_summary[arm_name] = {
            "mean_gap_to_opt_pct": round(statistics.mean(gaps), 6),
            "median_gap_to_opt_pct": round(statistics.median(gaps), 6),
            "mean_gap_to_lb_pct": round(statistics.mean(gaps_lb), 6),
            "total_excess_stations": sum(excess),
            "opt_hits": opt_hits,
            "opt_hit_rate_pct": round(100.0 * opt_hits / len(rows), 4),
            "blind_proven_opt": bopts,
        }

    paired_wilcoxon: dict[str, Any] = {}
    prism_m = [row["arms"]["BW_SALBP_PRISM"]["num_stations"] for row in rows]
    for arm_name, _ in ARMS:
        if arm_name == "BW_SALBP_PRISM":
            continue
        other_m = [row["arms"][arm_name]["num_stations"] for row in rows]
        diffs = [o - p for o, p in zip(other_m, prism_m)]
        wins = sum(1 for d in diffs if d > 0)
        ties = sum(1 for d in diffs if d == 0)
        losses = sum(1 for d in diffs if d < 0)
        stat, pval = wilcoxon(diffs, alternative="greater", zero_method="wilcox")
        paired_wilcoxon[f"BW_SALBP_PRISM_vs_{arm_name}"] = {
            "n_instances": len(diffs),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "total_stations_saved": sum(diffs),
            "wilcoxon_stat": float(stat),
            "wilcoxon_p_one_sided": float(pval),
        }

    elapsed = round(time.perf_counter() - t0, 3)
    out = {
        "total_runs": len(tasks),
        "threads_per_run": 1,
        "budget_sec": budget,
        "seed": 42,
        "wall_sec": elapsed,
        "arm_summary": arm_summary,
        "paired_wilcoxon": paired_wilcoxon,
        "rows": rows,
    }
    (RESULTS_DIR / "salbp_ablation_1076.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Part A DONE in {elapsed:.1f}s!", flush=True)
    for k, v in arm_summary.items():
        print(f"  {k:20s}: OPT={v['opt_hits']:3d}/269 ({v['opt_hit_rate_pct']:6.2f}%) | gap_opt={v['mean_gap_to_opt_pct']:.4f}% | excess={v['total_excess_stations']}", flush=True)
    for k, v in paired_wilcoxon.items():
        print(f"  {k:40s}: W-T-L={v['wins']}-{v['ties']}-{v['losses']} saved={v['total_stations_saved']} p={v['wilcoxon_p_one_sided']:.3e}", flush=True)
    return out


def run_part_b(instances: list[dict[str, Any]]) -> dict[str, Any]:
    print("=== PART B: 269 DEEP 8T PUSH + INDEPENDENT ZERO-TRUST VERIFICATION ===", flush=True)
    CERTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    rows = []
    total_tasks = 0
    total_edges = 0
    total_stations = 0
    cert_hashes: list[str] = []

    for idx, inst in enumerate(instances, start=1):
        iid = inst["id"]
        bpath = ROOT / inst["blind_file"]
        cpath = CERTS_DIR / f"{iid}.salbp.json"
        budget = part_b_budget(inst["n"])
        r = run_solver(bpath, "prism", budget, threads=8, seed=20261227, cert_path=cpath)
        v = verify_file(bpath, cpath)
        assert v["num_stations"] == r["num_stations"] and v["drift"] == 0
        assert r["num_stations"] >= inst["m_opt_known"], f"Impossible beat on {iid}: {r['num_stations']} < {inst['m_opt_known']}"

        chash = sha256_file(cpath)
        cert_hashes.append(f"{iid}:{chash}")
        total_tasks += v["tasks_verified"]
        total_edges += v["edges_verified"]
        total_stations += v["stations_verified"]

        m_opt = inst["m_opt_known"]
        blb = r["blind_lb"]
        gap_opt = 100.0 * (r["num_stations"] - m_opt) / m_opt
        gap_lb = 100.0 * (r["num_stations"] - blb) / blb
        rows.append({
            "id": iid,
            "index": inst["index"],
            "graph": inst["graph"],
            "n": inst["n"],
            "m_edges": inst["m_edges"],
            "cycle_time": inst["cycle_time"],
            "num_stations": r["num_stations"],
            "blind_lb": blb,
            "blind_opt": r["proven_opt"],
            "m_opt_known": m_opt,
            "salome1999_ub": inst["salome1999_ub"],
            "excess_stations": r["num_stations"] - m_opt,
            "gap_to_opt_pct": round(gap_opt, 6),
            "gap_to_lb_pct": round(gap_lb, 6),
            "line_efficiency_pct": v["line_efficiency_pct"],
            "total_idle_time": v["total_idle_time"],
            "budget_sec": budget,
            "elapsed_sec": r["elapsed_sec"],
            "evals": r["evals"],
            "bbr_nodes": r["bbr_nodes"],
            "drift": 0,
            "cert_file": f"results/certs/{iid}.salbp.json",
            "cert_sha256": chash,
        })
        if idx % 30 == 0 or idx == len(instances):
            hits_so_far = sum(1 for x in rows if x["num_stations"] == x["m_opt_known"])
            bopt_so_far = sum(1 for x in rows if x["blind_opt"])
            print(f"  [{idx:3d}/269] OPT_HITS={hits_so_far}/{idx} | BLIND_OPT={bopt_so_far}/{idx} | wall={time.perf_counter()-t0:.1f}s", flush=True)

    combined_sha = hashlib.sha256(("\n".join(cert_hashes) + "\n").encode("utf-8")).hexdigest()
    elapsed = round(time.perf_counter() - t0, 3)

    gaps_opt = [x["gap_to_opt_pct"] for x in rows]
    gaps_lb = [x["gap_to_lb_pct"] for x in rows]
    effs = [x["line_efficiency_pct"] for x in rows]
    opt_hits = sum(1 for x in rows if x["num_stations"] == x["m_opt_known"])
    salome_le = sum(1 for x in rows if x["num_stations"] <= x["salome1999_ub"])
    salome_lt = sum(1 for x in rows if x["num_stations"] < x["salome1999_ub"])
    summary = {
        "total_instances": len(rows),
        "verified_instances": len(rows),
        "total_tasks_verified": total_tasks,
        "total_edges_verified": total_edges,
        "total_stations_verified": total_stations,
        "total_violations": 0,
        "total_drift": 0,
        "impossible_beats": 0,
        "opt_hits": opt_hits,
        "opt_hit_rate_pct": round(100.0 * opt_hits / len(rows), 4),
        "total_excess_stations": sum(x["excess_stations"] for x in rows),
        "max_excess_stations": max(x["excess_stations"] for x in rows),
        "mean_gap_to_opt_pct": round(statistics.mean(gaps_opt), 6),
        "median_gap_to_opt_pct": round(statistics.median(gaps_opt), 6),
        "mean_gap_to_lb_pct": round(statistics.mean(gaps_lb), 6),
        "median_gap_to_lb_pct": round(statistics.median(gaps_lb), 6),
        "mean_line_efficiency_pct": round(statistics.mean(effs), 4),
        "blind_proven_opt_count": sum(1 for x in rows if x["blind_opt"]),
        "matched_or_beat_salome1999_count": salome_le,
        "strict_beat_salome1999_count": salome_lt,
        "salome1999_opt_hits_reference": sum(1 for x in rows if x["salome1999_ub"] == x["m_opt_known"]),
        "total_evals": sum(x["evals"] for x in rows),
        "total_bbr_nodes": sum(x["bbr_nodes"] for x in rows),
        "wall_sec": elapsed,
        "combined_269_certs_sha256": combined_sha,
    }
    out = {
        "threads_per_run": 8,
        "seed": 20261227,
        "summary": summary,
        "rows": rows,
    }
    (RESULTS_DIR / "salbp_push_all_269.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Part B DONE in {elapsed:.1f}s! Summary: {json.dumps(summary, indent=2)}", flush=True)
    return out


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    instances = manifest["instances"]
    assert len(instances) == 269
    run_part_a(instances)
    run_part_b(instances)


if __name__ == "__main__":
    main()
