# Codenames clue giver

Given a set of intended targets and the visible distractors on a Codenames board, which clue would a person give? This project compares speakers that search the eligible vocabulary with speakers that retrieve a few familiar clues first. Each speaker can be tested on a single board. The experiments compare its predictions with recorded human clues or generate synthetic choices for model recovery.

**Research status:** Section 3, *Simulate model and experiment*, is complete. Sections 4–6 cover parameter and model recovery. The project handoff records the model decisions, results, and next experiment. [Research progress](RESEARCH_PROGRESS.md)

## Quick start

From the project folder containing this README, use Python 3.10 or newer. These commands create a local environment on macOS or Linux, install NumPy, run the tests, and generate a clue from the included training data.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.24,<3'
python -m unittest discover -s tests -v
python -m cluegiver --model original --targets crash slip --avoid trip
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The test suite currently reports **12 tests** and ends with `OK`. The clue command produces this result on the supplied data:

```text
accident 2   (score 0.0648, checked 3/1962 clues)
```

Read this as “accident, for two targets.” The model ranked 1,962 eligible clues by an upper bound and needed the full distractor score for three. The number next to the clue comes from the targets you supplied. To try the saved test boards in a browser, open the [offline threshold explorer](reports/cluegiver/explorer.html).

## Test a board by hand

Supply at least one target. Use `--avoid` for dangerous board words and `--neutral` for neutral distractors. Each board word must appear in the training board vocabulary and occur only once across the three groups. The program learns associations from `data/clue_generation_task/train.csv` on startup. It removes visible board words from the 1,965 alphabetic training clues.

Try two speakers on the same board with the same eight retrieved candidates:

```sh
python -m cluegiver --model rsa-local --targets crash slip --avoid trip --sample-size 8 --seed 42 --show-sample
python -m cluegiver --model rsa-importance --targets crash slip --avoid trip --sample-size 8 --seed 42 --show-sample
```

The first output line lists candidates in draw order. The second gives the chosen clue. With this seed, both speakers can choose the same word even though their choice probabilities differ. To ask how likely a speaker is to produce a particular clue, use `--clue-probability`:

```sh
python -m cluegiver --model rsa-importance --targets crash slip --avoid trip --sample-size 8 --clue-probability fall --repeats 4096 --seed 42
```

This estimates a probability of about **0.004**, or **0.4%**, for producing “fall” on this board, including the chance of retrieving it. Global RSA computes the probability exactly. Both bounded RSA speakers are exact at one draw and use Monte Carlo estimates for larger budgets. Use `python -m cluegiver --help` for all flags.

### Model names and controls

| Value for `--model` | How the speaker chooses | Controls to try |
|---|---|---|
| `original` (default) | Ranks clues by their weakest target association, checks distractor penalties, and stops when the remaining candidates cannot improve the score beyond the tolerance. | `--tolerance 0` gives exact search. Try `0.5` for earlier stopping. |
| `rsa` | Uses the same stopping principle with a Rational Speech Act listener to score each clue. At zero tolerance it returns a highest-utility clue. | `--tolerance` defaults to 0. |
| `sample-max` | Retrieves distinct target-related clues and picks the highest original score in the sample. | `--sample-size`, `--seed` |
| `sample-threshold` | Applies the threshold stopping rule within the retrieved sample. | `--sample-size`, `--tolerance` (default 0.5), `--seed` |
| `sample-softmax` | Draws from the sample, giving higher-scoring clues greater probability. | `--sample-size`, `--beta` (default 4), `--seed` |
| `rsa-global` | Computes a pragmatic utility for every eligible clue and draws from the resulting distribution. | `--beta`, `--seed` |
| `rsa-local` | Draws candidates with replacement from target associations, then favors higher pragmatic utility within the sample. | `--sample-size`, `--beta`, `--seed`, `--proposal-floor` |
| `rsa-importance` | Uses the same draws and adjusts the choice weights for how often each candidate is retrieved. | Same as `rsa-local` |

**Sample size** is the retrieval budget (default 8). **Beta** controls sensitivity to utility (default 1 for probabilistic RSA). **Tolerance** is an allowed loss in the speaker’s own score units. **Proposal floor** gives every eligible clue some retrieval probability in the two bounded RSA models (default 0.0001).

<details>
<summary>How the original score and the retrieval budgets work</summary>

The original speaker learns 80% of each association directly from training clue counts and borrows 20% from the three closest board words by clue-count profile. Its score is the weakest target association minus the larger of the strongest avoid association and half the strongest neutral association. At tolerance zero the search certifies the optimum. The slider’s default of 0.5 came from choosing the fewest full checks among validation settings with mean score loss at most 0.01.

The three `sample-*` speakers draw distinct candidates from the training clues associated with the intended targets. Each target contributes its normalized clue frequencies. The two bounded RSA speakers draw with replacement and add a small uniform retrieval probability. At one draw they must output what they retrieved. With many draws, the importance correction makes the output distribution approach Global RSA. These are predictions about model behavior that the unit tests check.

</details>

## Where each piece lives

| File or folder | Purpose |
|---|---|
| [cluegiver/__main__.py](cluegiver/__main__.py) | Entry point for `python -m cluegiver`. Parses the board, selects a speaker, and prints a clue or its probability. |
| [cluegiver/model.py](cluegiver/model.py) | Defines a board, reads the CSV splits, learns the clue–word association table, and implements the original threshold and exhaustive searches. |
| [cluegiver/sampling.py](cluegiver/sampling.py) | Builds target-related candidate pools and implements Sample-Max, Sample-Threshold, and Sample-Softmax. |
| [cluegiver/rsa.py](cluegiver/rsa.py) | Defines the literal listener, shared pragmatic utility, and deterministic RSA search. |
| [cluegiver/rsa_speakers.py](cluegiver/rsa_speakers.py) | Implements the three probabilistic RSA speakers, including generation and the probability of a specified clue. |
| [cluegiver/glove.py](cluegiver/glove.py) | Implements the GloVe speaker used by the embedding comparison. |
| [cluegiver/evaluate.py](cluegiver/evaluate.py) and [explorer.html](cluegiver/explorer.html) | Evaluate threshold settings, check results against exhaustive search, and fill the HTML template with test-board predictions. Open the generated explorer under `reports/cluegiver/`. |
| [cluegiver/simulate_rsa.py](cluegiver/simulate_rsa.py) | Runs the Section 3 experiment on sampled training boards and saves labeled synthetic choices. |
| [experiments/](experiments/) | Contains the four comparison scripts listed below. Its `review.html` template generates blinded reviewer forms. |
| [cluegiver/score_reviews.py](cluegiver/score_reviews.py) | Checks two completed reviewer ballots against their scoring key and summarizes preferences and agreement. |
| [tests/](tests/) | `test_sampling.py` checks retrieval and scoring. `test_rsa_speakers.py` checks probability calculations and sampling limits. `test_simulate_rsa.py` checks board selection and reproducible simulation output. |
| [data/](data/) | Six Cultural Codes task exports covering clues, target selection, guesses, correctness, and rationales. The models read the extracted clue-generation CSVs. The local `data.zip` is a separate archive. |
| [notebooks/](notebooks/) and the root-level notebooks | Exploratory data analysis (EDA). The notebook guide below explains which one to open. |
| [reports/](reports/) | Saved results. Experiment directories contain summaries and per-turn files. The EDA directories contain figures. |
| [requirements-eda.txt](requirements-eda.txt) and [requirements-embeddings.txt](requirements-embeddings.txt) | Optional dependencies for notebooks and plotting, or for the GloVe and fastText comparison. |

The `__init__.py` files mark `cluegiver` and `experiments` as Python packages. Run their entry points from the project root with `python -m` so imports resolve.

## Run the Section 3 simulation

Install the plotting dependencies in the active environment. For a quick end-to-end test, use five boards, two replicates, and a separate output directory:

```sh
python -m pip install -r requirements-eda.txt
python -m cluegiver.simulate_rsa --boards 5 --replicates 2 --seed 42 --output reports/rsa_smoke
```

Expect **440 synthetic choices** (5 boards × 44 settings × 2 replicates). Open `run.json` for the settings, `boards.csv` for the selected boards, `choices.csv.gz` for individual generated clues, `summary.csv` for setting-level metrics, and `predictions.png` for the plot.

To reproduce the full experiment, run `python -m cluegiver.simulate_rsa`. The default run writes 264,000 synthetic choices from 300 boards to `reports/rsa_simulation/`. Each outcome is generated by a known speaker. [Full simulation report](reports/rsa_simulation/README.md)

## Search comparison and blind review

Run these commands individually from the project root to regenerate the corresponding reports. Each writes to the directory shown, replacing its generated files.

| Command | What it tests | Where to start reading |
|---|---|---|
| `python -m cluegiver.evaluate` | Selects the original speaker’s tolerance on validation data and checks the score-loss guarantee on test boards. | [Threshold summary](reports/cluegiver/summary.csv) |
| `python -m experiments.compare_search` | Compares adaptive stopping with fixed budgets and budgets matched on mean checks. Generates review forms for turns where exact and approximate choices differ. | [Budget summary](reports/search_comparison/budget_summary.csv) |
| `python -m experiments.compare_rsa` | Selects a listener scale on validation data and compares the earlier deterministic RSA speaker with the original speaker. Generates a second pair of review forms. | [RSA summary](reports/rsa/summary.csv) |
| `python -m experiments.compare_sampling` | Compares local retrieval budgets and choice rules with full-vocabulary baselines. Reports probability assigned to human clues and search effort. | [Sampling results and metric definitions](reports/limited_sampling/README.md) |

**Reading the results.** `reference_match` compares the prediction with the single recorded human clue. `exact_agreement` compares the prediction with the exhaustive model choice. A full check is one complete candidate score. Lower negative log-likelihood means the model assigned more probability to the observed words on the scored turns. The earlier comparisons used 6,875 training, 455 validation, and 373 previously examined test turns.

### Rational Speech Act clue giver

The listener estimates which visible word a teammate might associate with a clue. The speaker rewards high mean log listener probability across the intended targets and penalizes the strongest avoid probability plus half the strongest neutral probability. The listener scale of 16 was selected on validation data. The three probabilistic speakers use this same utility. [RSA background](https://aclanthology.org/2024.findings-emnlp.711/)

For a manual preference test, give each reviewer their own `R1.html` or `R2.html` from the same report directory. Each independently selects their preferred clue or a tie, then downloads their ballot. Keep the scoring key separate from the forms. The threshold forms cover 54 disagreements and the deterministic RSA forms cover 56. Score the two downloaded ballots with the matching command, substituting their actual paths:

```sh
python -m cluegiver.score_reviews /path/to/R1-ballot.json /path/to/R2-ballot.json
python -m cluegiver.score_reviews --key reports/rsa/scoring_key.json /path/to/rsa-R1-ballot.json /path/to/rsa-R2-ballot.json
```

### Published embedding baselines

`experiments/compare_embeddings.py` runs the published GloVe scoring rule and a reconstruction of fastText nearest-training-prompt retrieval. This experiment requires external weights and several GB of disk space and RAM. The linked replication guide gives download and decompression commands. Pass the gzipped GloVe vectors and the **uncompressed** fastText binary. [Weights and replication guide](reports/embedding_comparison/README.md)

```sh
python -m pip install -r requirements-embeddings.txt
python -m experiments.compare_embeddings --glove /path/to/glove-wiki-gigaword-300.gz --fasttext /path/to/cc.en.300.bin
```

The run saves predictions, retrieved training neighbors, and a comparison summary under [reports/embedding_comparison/](reports/embedding_comparison/).

## Exploratory data analysis

Start with [the executed EDA notebook](notebooks/codenames_eda.ipynb). It reads the six complete `all.csv` exports and writes figures to `reports/raw_eda/`. The root-level `(all.csv)codenames_eda.ipynb` also covers the full exports. The root-level [split analysis](codenames_eda.ipynb) examines all 24 CSVs, including train, validation, and test partitions, and uses `reports/figures/`. The six tasks are related views of gameplay, so their row counts overlap in what they describe.

```sh
python -m pip install -r requirements-eda.txt
python -m jupyterlab notebooks/codenames_eda.ipynb
```

Select the kernel for your local environment and choose **Run All Cells**. The local data comes from source commit `9bf4550e681f7a42ac406439b00b0c717f59f13c`. [SALT-NLP Cultural Codes dataset](https://github.com/SALT-NLP/codenames)
