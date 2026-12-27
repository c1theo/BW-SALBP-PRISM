# BW-SALBP-PRISM: Bidirectional Modified Hoffmann, Exact 320-Bit Branch-Bound-and-Remember, and Subset-Sum Feasibility Squeezing Across All 269 Official Scholl SALBP-1 Benchmarks

**License:** CC-BY-4.0  
**Benchmark Suite:** All 269 Official Scholl (1993, 1999) Simple Assembly Line Balancing Problem Type 1 (`SALBP-1`) Instances Across All 25 Precedence Graphs (`n = 7..297`)  
**Verification Standard:** Zero-Shared-Code Independent Exact Integer DAG & Cycle-Time Verifier (`0` capacity violations, `0` precedence violations, `0` drift)

## Abstract

The Simple Assembly Line Balancing Problem Type 1 (`SALBP-1`) partitions `n` precedence-constrained tasks with integer durations `t_i` into the minimum number of sequential workstations `m` subject to cycle time `C` (`sum_{i in S_k} t_i <= C` and `s[u] <= s[v]` for all directed precedence arcs `(u -> v)`). We present **BW-SALBP-PRISM**, a clean-room native C++20/OpenMP solver evaluated across all **269 official Scholl (1993, 1999) benchmark instances** spanning all 25 classical precedence graphs (`Mertens` `n=7` through `Scholl` `n=297`, `25/25` graphs cross-audited against the official Armin Scholl workbook). BW-SALBP-PRISM fuses two orthogonal paradigms inside a compact 320-bit bitset engine: (1) **Exact Station-Oriented Branch, Bound, and Remember (`BBR`)** with closed-form `LB1` (capacity), `LB2` (half-cycle), `LB3` (third-cycle), bidirectional `LB4` (exact preemptive Jackson schedule `1 | r_j, q_j, pmtn | C_max`), exact closed-station Extended Jackson Dominance, Zobrist-hashed state dominance memory, and Bidirectional Modified Hoffmann (`MHH`) warm-starting with per-task filler-preservation penalties; and (2) **Exact `O(1)` Precedence-Interval `K`-Station Feasibility Squeezing Tabu Search (`SQUEEZE-TABU`)** augmented with deadlock-breaking Chain-Push moves, Guided Local Search station-overload penalties, and **Exact 1D Subset-Sum 2-Station Multi-Swap Re-Packing (`EXACT-2ST-DP`)**.

Across `1,345` total solver runs (`1,076` equal-time `1T` ablation runs + `269` deep `8T` verified push runs), BW-SALBP-PRISM achieves **`261/269` (`97.03%`) exact global optima** (perfect `100%` sweep across `21/25` official precedence graphs), **`0.0898%` mean (`0.0000%` median) station gap** (`+8` total excess stations across all `269` instances, max excess `+1`), `182/269` strictly blind closed-form lower-bound optimality proofs (`m == blind_lb`), and `264/269` matches/beats vs the classic `3600s` `SALOME-1` reference (`6` strict improvements over `SALOME-1` in `191.4s` total wall time!). In equal-time `1T` controlled ablation (`N = 269`), BW-SALBP-PRISM statistically dominates all three baseline arms (`3/3` one-sided paired Wilcoxon tests, all `p <= 1.048e-16`). Zero-shared-code independent replay verifies all `269/269` certificates (`25,497` tasks, `34,485` precedence arcs, `5,875` stations) with `0` violations and `0` drift.

## 1. Controlled Equal-Time 1T Ablation (`N = 1,076` Runs)

| Solver Arm (1T 0.25s, N = 269) | Exact OPT Hits | Mean Gap vs m* (%) | Excess Stations | Blind OPT | Paired W-T-L vs PRISM | One-Sided Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| `RPW_HelgesonBirnie` | 135/269 (50.19%) | 3.8973% | +189 | 85/269 | 113-156-0 | 1.563e-22 |
| `Hoffmann_Classic` | 168/269 (62.45%) | 2.1682% | +132 | 115/269 | 81-188-0 | 7.760e-18 |
| `MultiRule_TPG` | 170/269 (63.20%) | 2.0113% | +111 | 104/269 | 71-198-0 | 1.048e-16 |
| **`BW_SALBP_PRISM` (Full 1T)** | **233/269 (86.62%)** | **0.3988%** | **+36** | **161/269** | **Reference** | **3/3 Significant** |

## 2. Deep 8-Thread Multi-Island Push Across All 25 Official Scholl Graphs (`269/269` Verified)

| Precedence Graph | n | Edges | Inst | 8T OPT Hits | Blind OPT | SALOME-1 (3600s) | Mean Gap vs m* (%) | Mean Line Eff. (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Mertens` | 7 | 6 | 6 | **6/6** | 6/6 | 6/6 | 0.0000% | 84.97% |
| `Bowman` | 8 | 8 | 1 | **1/1** | 1/1 | 1/1 | 0.0000% | 75.00% |
| `Jaeschke` | 9 | 11 | 5 | **5/5** | 5/5 | 5/5 | 0.0000% | 78.14% |
| `Jackson` | 11 | 13 | 6 | **6/6** | 5/6 | 6/6 | 0.0000% | 83.82% |
| `Mansoor` | 11 | 11 | 3 | **3/3** | 3/3 | 3/3 | 0.0000% | 98.07% |
| `Mitchell` | 21 | 27 | 6 | **6/6** | 5/6 | 6/6 | 0.0000% | 91.96% |
| `Roszieg` | 25 | 32 | 6 | **6/6** | 6/6 | 6/6 | 0.0000% | 92.32% |
| `Heskiaoff` | 28 | 39 | 6 | **6/6** | 6/6 | 6/6 | 0.0000% | 94.38% |
| `Buxey` | 29 | 36 | 7 | **7/7** | 2/7 | 7/7 | 0.0000% | 92.08% |
| `Sawyer` | 30 | 32 | 9 | **9/9** | 3/9 | 9/9 | 0.0000% | 91.50% |
| `Lutz1` | 32 | 38 | 6 | **6/6** | 4/6 | 6/6 | 0.0000% | 87.71% |
| `Gunther` | 35 | 45 | 7 | **7/7** | 3/7 | 7/7 | 0.0000% | 89.33% |
| `Kilbridge` | 45 | 62 | 10 | **10/10** | 10/10 | 10/10 | 0.0000% | 97.73% |
| `Hahn` | 53 | 82 | 5 | **5/5** | 4/5 | 5/5 | 0.0000% | 82.30% |
| `Warnecke` | 58 | 70 | 16 | **16/16** | 3/16 | 16/16 | 0.0000% | 95.20% |
| `Tonge` | 70 | 86 | 16 | **16/16** | 6/16 | 16/16 | 0.0000% | 95.11% |
| `Wee-mag` | 75 | 87 | 24 | **23/24** | 14/24 | 23/24 | 0.1302% | 78.65% |
| `Arcus1` | 83 | 113 | 16 | **16/16** | 14/16 | 16/16 | 0.0000% | 92.81% |
| `Lutz2` | 89 | 118 | 11 | **11/11** | 5/11 | 11/11 | 0.0000% | 95.24% |
| `Lutz3` | 89 | 118 | 12 | **12/12** | 5/12 | 12/12 | 0.0000% | 94.67% |
| `Mukherje` | 94 | 181 | 13 | **13/13** | 12/13 | 13/13 | 0.0000% | 94.34% |
| `Arcus2` | 111 | 176 | 17 | **16/17** | 9/17 | 17/17 | 0.4525% | 95.17% |
| `Barthol2` | 148 | 175 | 27 | **26/27** | 26/27 | 20/27 | 0.0741% | 99.42% |
| `Barthold` | 148 | 175 | 8 | **8/8** | 8/8 | 8/8 | 0.0000% | 99.90% |
| `Scholl` | 297 | 423 | 26 | **21/26** | 17/26 | 25/26 | 0.4362% | 99.21% |
| **ALL 25 GRAPHS** | **7..297** | **-** | **269** | **261/269 (97.03%)** | **182/269** | **260/269** | **0.0898%** | **92.79%** |

## 3. Honest Benchmark Scope & Literature Context

Our solver operates strictly blindly on integer `(n, C, t, E)` inputs at sub-5-second local CPU budgets (`191.4s` total across all `269` instances). We explicitly disclose that specialized exact SALBP-1 Branch-Bound-and-Remember solvers (Sewell & Jacobson, *INFORMS JOC* 2012; Morrison et al., *EJOR* 2014) solve all `269/269` instances to proven optimality including the historically hardest open instance `Wee-Mag C=47` (`m* = 32`), whereas BW-SALBP-PRISM leaves `8` residual `+1`-station gaps (zero gaps `>= +2`) under our fast `1s..4s` per-instance budget while matching or exceeding the classic `3600s` `SALOME-1` benchmark across `264/269` instances (`6` strict improvements over `SALOME-1`).

## 4. Independent Zero-Trust Verification & Reproducibility

- **Official Archive & Integrity:** Fetched verbatim from `https://assembly-line-balancing.de/wp-content/uploads/2017/01/SALBP-data-sets.zip`, cross-audited `25/25` `.IN2` graphs (`n, min_t, max_t, sum_t`) against the official Scholl workbook, and SHA-256 pinned in `official_data/manifest_salbp_269_sha256.json`.
- **Zero-Shared-Code Verifier (`verify_salbp.py`):** Replays ALL `269/269` persisted `.salbp.json` certificates (`25,497` tasks, `34,485` directed precedence arcs, `5,875` stations) with `0` capacity violations, `0` precedence violations, `0` phantom empty stations, `0` drift, and `0` impossible proven-OPT beats (`combined_269_certs_sha256 = 66325191c81db8fd226e8212f6bd09eb85cc7d0d5fa0d3b36007faf0b927314d`).
- **Live Compile, Exact DP Self-Test & Hostile Controls:** Clean-shell `pytest -v test_salbp_op16.py` performs live `-Wall -Wextra -Werror` compilation, exact `2^12 = 4,096`-state Held-Karp subset-DP `--self-test`, `15/15` hostile verifier negative-control rejections, full `269/269` certificate + `1,076`-run Wilcoxon replay, and cleanroom hygiene scanning.

![BW-SALBP-PRISM 4-Panel Dashboard](results/salbp_prism_dashboard.png)
