# 14 Error analysis

**Claim.** Describes which clues B+ ranks poorly (94 scored clues ranked below 100) and which clues no model can score (105), with hand labels for the kind of clue. The hand labels were made by one reader, not blind, so treat the counts as rough.

| File | Rows | What it is |
|---|---|---|
| `clues.csv` | 673 | One row per turn: targets, human clue, scorable, B+ held-out LL and rank, B+'s top 3, number of targets the clue is a forward / backward / two-step SWOW associate of, similarity, frequency, WordNet and compound flags |
| `misses_labelled.csv` | 94 | Scored clues B+ ranks below 100, hand-labelled |
| `wellfit_sample_labelled.csv` | 94 | Random sample of well-predicted clues, same labels |
| `excluded_labelled.csv` | 105 | Clues no model can score, with reason and label |

**Made by.** Scripts in `code/`; paths are relative to this folder, and outputs are written here. Needs NLTK with the WordNet corpus (`pip install nltk`, then `python -m nltk.downloader wordnet omw-1.4`). Each step takes under a minute and reproduces the saved CSVs (to floating-point rounding):
```
python findings/14_error_analysis/code/build.py      # clues.csv, from the cached final fits in results/spec_cv5_final/jobs
python findings/14_error_analysis/code/unsc.py       # unscorable.csv: why each excluded clue cannot be scored
python findings/14_error_analysis/code/labels.py     # applies the hand labels, writes the three *_labelled.csv files
python findings/14_error_analysis/code/summ.py       # summary tables (console)
python findings/14_error_analysis/code/cat_test.py   # held-out test of WordNet category features (console)
```
The hand labels are the word lists at the top of `labels.py`.
