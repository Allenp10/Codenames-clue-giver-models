# 07 Guesser, utility and assassin variants

**Claim.** Of the changes tried to the guesser, the utility and the assassin term, the one carried forward is the complete board: putting the giver's other green words on the board as words the clue must not point to, +0.028 [+0.017, +0.039] in a full refit, better in 5 of 5 folds. It is a data correction and is part of the final configuration. Partial credit (-0.20), weakest-link and margin utilities (-0.24, -0.54), purely associational guessers (-0.16 to -0.33) and every assassin term (within ±0.01, weights change sign across folds) do not help.

Two other screen rows are positive and worth knowing about: backward association with the targets (`base+aT_cw`, +0.034) is a memory-side signal and is what B+ takes up properly (02); adding a symmetrised association term to the cosine guesser (`base+assoc-sym.003`, +0.028 [+0.002, +0.053]) was not followed up with a full refit.

**Files here.** `stage1_summary.csv` (all 44 screened models, including the base, each vs the base and vs its no-board control). Complete-board full refit: `fixes_2026-12-14/stage2/`.

**Made by.** `fixes_2026-12-14/` (see its README: build.py, then s1_run.py / stage1.py, then stage2.py). Run on the 787-turn data (before the full board was added to the final run), screen with memory fixed at each fold's base fit.
