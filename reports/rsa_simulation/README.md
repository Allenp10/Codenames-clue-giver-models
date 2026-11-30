# Section 3 · Simulate model and experiment

**Complete for the fixed-target RSA comparison.** The three speakers generated 264,000 synthetic clues on a shared set of 300 training boards. The purpose was to see which observable choices might distinguish limited retrieval from noisy global choice before attempting recovery.

## Experiment

We drew 300 boards uniformly without replacement from 6,819 distinct board states in the 6,875 training turns. Board identity uses the three word categories and ignores order within each category. The first training row represents each duplicate state. Of the selected boards, 250 had one intended target, 37 had two, 10 had three, and three had four. Each model received the supplied targets, avoid words, and neutral words. The training split supplied the association table and vocabulary. Every outcome being analyzed here is a simulated clue.

The known speaker inverse temperatures β were 1, 3, 6, and 10. Higher β gives pragmatic utility more influence on clue choice. Both bounded speakers used search budgets M of 1, 3, 10, 30, and 100. Exact Global RSA used the entire eligible vocabulary at each β. We held the listener scale at 16 and the uniform retrieval floor at 0.0001. For each of the 44 conditions we generated 20 independently simulated datasets, each containing one clue per board. The conditions share boards and use separate random streams. This gives 880 datasets for recovery. At M = 1 the two bounded speakers and all four β settings have the same underlying distribution, so the eight corresponding conditions can differ by Monte Carlo variation alone.

## What the simulations predict

Each entry below summarizes 6,000 synthetic choices at β = 3. The two bounded models saw 10 candidate draws each. A board's *local pool* contains eligible clues previously used for at least one intended target in training. The *most retrievable clue* is any eligible clue tied for the highest probability under the board's retrieval distribution.

| Speaker | Chose outside local pool | Chose a most retrievable clue | Mean utility gap |
|---|---:|---:|---:|
| Exact Global RSA | 13.02% | 5.75% | 0.372 |
| Local Sampling RSA | 0.00% | 25.92% | 0.210 |
| Importance-Sampled RSA | 0.07% | 7.70% | 0.282 |

The **utility gap** is the highest eligible clue utility on the board minus the chosen clue's utility. Lower values put the chosen clue closer to the optimum of the shared RSA utility. At a different noise setting, Local Sampling RSA (β = 1, M = 10) averaged a gap of 0.371, almost the same as Exact Global RSA at β = 3 (0.372). Yet Local Sampling RSA chose outside the local pool on 0 of 6,000 turns, compared with 781 for Exact Global RSA. A single average utility score would hide that difference.

At β = 3 and M = 10, both bounded models rarely left the local pool, but the uncorrected local speaker chose a most retrievable clue over three times as often as the importance-sampled speaker. This makes two features worth checking in recovery: whether the chosen word was in the local pool, and how readily it would have been retrieved within that pool. The rates depend on the retrieval floor. With a floor of 0.0001 and a nonempty pool, even 100 draws give at most about a 1% chance to propose any word outside the pool.

![Simulated choice shares by candidate budget at beta 3](predictions.png)

The dashed lines show simulated global choice rates, which have no budget parameter. Bars on the bounded models show two Monte Carlo standard errors across the 20 replicate datasets, conditional on these boards. A zero observed rate can occur for a rare event with positive probability. The uncertainty here concerns synthetic draws on a fixed design. These data do not estimate human parameters or establish a behavioral winner.

## Reproduce and use the data

From the repository root, run the simulation with `python3 -m cluegiver.simulate_rsa`. NumPy and Matplotlib are in the project's EDA requirements. Use `--output /path/to/directory` for a separate run. Run `python3 -m unittest discover -s tests` for the model and simulation tests.

- [Run configuration](run.json) records the seed, effective settings, training file hash, source hashes and software versions.
- [Board manifest](boards.csv) identifies each board by its one-based data row after the header of the supplied training CSV.
- [Synthetic choices](choices.csv.gz) stores one clue per board, speaker, β, budget and replicate. Group by speaker, β, budget and replicate to reconstruct a 300-turn synthetic dataset. The `all` budget denotes Exact Global RSA.
- [All 44 condition summaries](summary.csv) give rates, average utility gaps and Monte Carlo standard errors in the same units as each metric. Rates are fractions from zero to one.

**Next process · Parameter recovery (Sections 4–5) and model recovery (Section 6).** Estimate the parameters and speaker from the synthetic choices with the generating labels withheld during fitting, then compare against the saved labels. The M = 1 conditions provide a known case of indistinguishability.
