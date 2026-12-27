# BW-SALBP-PRISM

**Clean-Room Native C++20/OpenMP Solver for the Simple Assembly Line Balancing Problem Type 1 (SALBP-1)**  
Authors: **Deen Aslam, Theo Coleman** ([BespokeWorks AI Ltd](https://bespokeworks.ai)) | Preprint #216 (`CC-BY-4.0`) | Code (`MIT`)

## Headline Verified Results (All 269 Official Scholl 1993/1999 SALBP-1 Benchmarks)

- **Exact Global Optima (Deep 8T Push):** **`261 / 269 (97.03%)`** exact global optima in `191.4s` total (`$0.00` cloud spend), achieving **perfect `100%` sweeps on `21 / 25` official precedence graphs** and beating classic `3600s` `SALOME-1` (`260 / 269`, `264 / 269` matched/beat incl. `6` strict wins, `Barthol2 26/27` vs `SALOME-1 20/27`)!
- **Gap & Line Efficiency:** **`+0.0898%`** mean (**`0.0000%`** median) station gap vs known exact `m*`, only **`+8`** total excess stations across all `269` benchmarks (`max = +1`), **`182 / 269`** strictly blind closed-form lower-bound proofs (`m == blind_lb`), and **`92.79%`** mean line efficiency (reaching `100.00%` on `Scholl n=297, C=2247`).
- **Controlled 1T Equal-Time Ablation (`1,076` runs, `N = 269`):** **`233 / 269 (86.62%)`** OPT (`+0.3988%` gap) with **ZERO pairwise losses (`0 / 807`)** across all 3 baselines: vs `RPW` (`113-156-0 p=1.56e-22`), vs `Hoffmann_Classic` (`81-188-0 p=7.76e-18`), and vs `MultiRule_TPG` (`71-198-0 p=1.05e-16`).
- **Zero-Shared-Code Independent Replay:** ALL **`269 / 269`** persisted `.salbp.json` certificates (`results/certs/`) independently verified across `25,497` tasks, `34,485` directed DAG arcs, and `5,875` stations (`0` capacity/precedence violations, `0` drift, `0` impossible OPT beats, `15/15` hostile controls rejected, `5/5` pytest PASS).

![BW-SALBP-PRISM 4-Panel Dashboard](results/salbp_prism_dashboard.png)

## Quick Reproduce

```bash
python fetch_salbp_scholl269.py
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror bw_salbp_prism.cpp -o bw_salbp_prism
./bw_salbp_prism --self-test
python -m pytest -v test_salbp_op16.py
```
