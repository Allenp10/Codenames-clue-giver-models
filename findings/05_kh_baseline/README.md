# 05 Kumar & Hawkins (2025) baseline

**Claim.** Our port of the K&H speaker (`baselines_kh.py`) matches their code to 1e-12 and reproduces their 2025 Table 2. On our data and our scoring, B+ beats it by +1.38 nats per clue with the same SWOW embedding as our models (K&H-shared) and +1.53 with their published embedding. Their published numbers are scored over the full vocabulary and are not directly comparable to our table.

**Files here.** `kh_table2_reproduction.csv` (their Table 2, recomputed), `bridge_to_final_table.csv` (from their setting to ours, step by step).

**Made by.** `kh_repro_2026-12-15/` (see its README; needs clones of their two public repositories). The K&H rows in the main table come from `run_spec.py --final`.
