# Clue-Giver-Project

The `data/` directory contains the six task datasets from
[SALT-NLP's Cultural Codes project](https://github.com/SALT-NLP/codenames),
downloaded from source commit `9bf4550e681f7a42ac406439b00b0c717f59f13c`.

## Exploratory data analysis

Open [the executed Python notebook](notebooks/codenames_eda.ipynb) for a descriptive
analysis using only the six `all.csv` files. It explains the fields and observation
units, checks data quality, and examines clue vocabulary, target associations,
guesses, recorded correctness, rationales, and player-attribute coverage.
The notebook includes saved tables, charts, and an explanation of what can and
cannot be inferred from these records.

The `all.csv` files are complete processed task exports, not original game event
logs. The notebook does not load the supplied dataset partitions or fit models.

To rerun with Python 3.10 or newer:

```sh
python3 -m pip install -r requirements-eda.txt
python3 -m jupyterlab notebooks/codenames_eda.ipynb
```

Choose **Run All** in JupyterLab. VS Code with the Jupyter extension also works.
Charts are saved in `reports/raw_eda/` and embedded in the notebook. The analysis
does not modify the source CSV files.

The task exports contain related views of the same gameplay. Do not add their
record counts and interpret the total as independent games or turns.

## Local clue giver

Open [the offline slider](reports/cluegiver/explorer.html) in a browser to explore all 373 test turns. It opens on an example where the setting changes the clue. The number alongside a clue gives the number of intended targets.

To generate a clue for your own combination of the 100 training board words or reproduce the evaluation, run these commands from the project root with Python 3.10+ and NumPy installed.

```sh
python3 -m cluegiver --targets sub field --avoid code change drop --neutral trip scientist --tolerance 0.05
python3 -m cluegiver.evaluate
```

The model learns from the clue-generation training split. Its 1,965 candidate clues are normalized alphabetic words that appear as training outputs. It excludes exact matches to the words supplied for each turn. The input contains targets, avoid words, and neutral words. Rule checks cover that visible vocabulary. The CLI uses exact search by default and accepts a tolerance in score points from 0 through 2.

For each clue and board word, the direct association is the count of training turns where the clue targeted that word, divided by the clue's training frequency plus two. The final association uses 80% direct association and 20% from the word's three nearest board-word neighbors, weighted by cosine similarity of their training clue-count profiles. These are fixed modeling choices. Sparse training evidence can produce weak clues, especially for unusual target combinations.

The score is the weakest target association minus the larger of the strongest avoid association and half the strongest neutral association. Search ranks every eligible candidate by its weakest target association. This is an upper bound because penalties are nonnegative. Search stops when the best remaining bound is within the tolerance of the best fully scored clue. Ties retain the first clue in bound order, with alphabetical ties. Zero tolerance certifies the optimum for this vocabulary and scoring rule. Increasing tolerance can save full distractor checks. Every setting still computes and ranks all target bounds.

The evaluation estimates associations on 6,875 training turns, sweeps nine settings on 455 validation turns, and selects the setting with the fewest full checks among those with mean score loss at most 0.01. Ties favor the smaller tolerance. The slider starts at this validation choice of 0.5. The test run compares every setting to an independent exhaustive scorer and checks the per-turn tolerance guarantee and exact-word exclusions. Reference match measures agreement with a single recorded human clue. Human judgments of new clues and gameplay success would require additional observations.

[Evaluation summary](reports/cluegiver/summary.csv) · [Per-turn predictions](reports/cluegiver/predictions.csv). Timings include board preparation and search, exclude fitting and file I/O, and vary by machine.
