# 02 Richer associative memory (how B+ was chosen)

**Claim.** Adding backward associations (words that bring the target to mind) and two-step associations (associates of associates) to the forward-only memory improves held-out fit; two-step links carry most of the gain.

| Change to B-inf (all-SWOW memory) | Δ LL/clue [95% CI] |
|---|---|
| backward + two-step + fitted and/or mix | +0.235 [+0.186, +0.283] |
| two-step only | +0.171 [+0.134, +0.210] |
| backward only | +0.084 [+0.038, +0.130] |
| and/or mix only | +0.032 [+0.013, +0.052] |

Run on the corrected data before the full board was added (787 turns, 672 clues), same grouped folds. Fitted weights are stable across folds (about forward .72, backward .15, two-step .13; see `params.csv`). The and/or mix adds nothing once memory is richer (-0.005 on the final data, see 01), so B+ keeps the strict "and".

**Files here.** `summary.csv`, `params.csv` (copies of `results/explore_memory/`).

**Made by.** `python explore_memory.py` (all variants) then `python explore_memory.py report`.
