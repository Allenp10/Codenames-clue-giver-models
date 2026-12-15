# Error analysis tables (15 Dec 2026)

Analysis of the final B+ fits; the model was not changed.

| File | Rows | What it is |
|---|---|---|
| `clues.csv` | 673 | One row per turn: targets, human clue, whether it is scorable, B+ held-out log-likelihood and rank, B+'s top 3 clues, how many targets the clue is a forward / backward / two-step SWOW associate of, similarity, frequency, WordNet and compound flags. |
| `misses_labelled.csv` | 94 | Scored clues that B+ ranks below 100, with a hand label for the kind of clue. |
| `wellfit_sample_labelled.csv` | 94 | A random sample of well-predicted clues with the same hand labels, for comparison. |
| `excluded_labelled.csv` | 105 | The clues no model can score, with the reason and a hand label. |

The hand labels were made by one reader, not blind. Treat the counts as rough.
