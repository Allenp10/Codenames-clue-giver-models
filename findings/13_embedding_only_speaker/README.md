# 13 Embedding-only speaker (limitation check)

**Claim.** A speaker that uses word-vector similarity instead of SWOW association is far worse than B+ on the scored clues (best embedding speaker -6.38 vs B+ -4.28; B+ better by 2.10 [1.86, 2.35]) and does worse still on the clues that no SWOW model can score (89 of the 105 are in its vocabulary: -9.40 per clue there vs -6.77 on the scored clues, both with 50k candidates). So excluding those clues does not hide a group that a similarity model would explain well.

**Files here.** `analysis_output.txt` (all tables), `per_clue_50000_best.csv` (one row per turn), `sensitivity_20k_fit_log.txt`, `code/` (build_rows.py, prep.py, fit.py, analyse.py).

**Made by.** Scripts in `code/`; paths are relative to this folder, and intermediate files (`*.pkl`) are written here. Needs spaCy and `en_core_web_lg` (`pip install spacy spacy-lookups-data` and the model wheel from github.com/explosion/spacy-models). About 6 minutes on 4 cores, and reproduces `analysis_output.txt` and `per_clue_50000_best.csv` exactly:
```
python findings/13_embedding_only_speaker/code/build_rows.py
python findings/13_embedding_only_speaker/code/prep.py 50000 best
python findings/13_embedding_only_speaker/code/fit.py 50000_best
python findings/13_embedding_only_speaker/code/analyse.py 50000_best > findings/13_embedding_only_speaker/analysis_output.txt
```
`analyse.py` reads the hand labels in `../14_error_analysis/excluded_labelled.csv`.
