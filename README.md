# Codenames clue giver

Given a set of target words, which clue would a person give? This project compares a speaker that considers every eligible clue with speakers that first retrieve a few target-related words. Each model sees the intended targets, dangerous words, and neutral words from the Cultural Codes dataset. [Research progress](RESEARCH_PROGRESS.md) · [Experiment results](reports/README.md)

## Run locally

From the project root, use Python 3.10+ and the included training data. On macOS or Linux:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'numpy>=1.24,<3'
python -m unittest discover -s tests -v
python -m cluegiver --targets crash slip --avoid trip
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. The example prints `accident 2`: “accident” is the clue for the two supplied targets. To try your own board, supply at least one target and use distinct words from the training board vocabulary.

## Try a model

The default speaker uses threshold search. This command shows which eight candidates Local Sampling RSA retrieved and which clue it chose:

```sh
python -m cluegiver --model rsa-local --targets crash slip --avoid trip --sample-size 8 --seed 42 --show-sample
```

| Model name | How it chooses a clue |
|---|---|
| `original`, `rsa` | Search using an association score or a Rational Speech Act (RSA) listener. Set `--tolerance 0` for the highest-scoring clue. |
| `sample-max`, `sample-threshold`, `sample-softmax` | Retrieve distinct clues, then pick the best, stop early, or draw according to score. |
| `rsa-global` | Draw from a distribution over all eligible clues. |
| `rsa-local` | Retrieve candidates and favor clues that steer the listener toward the targets. |
| `rsa-importance` | Apply the same local search and correct for how often each clue is retrieved. |

To score a particular word under a probabilistic RSA speaker, replace `--show-sample` with `--clue-probability fall`. Use `python -m cluegiver --help` for all options.

## Reproduce an experiment

Run a module with `python -m` followed by its name. Each command regenerates files in the linked report directory.

| Module | Experiment and output |
|---|---|
| `cluegiver.evaluate` | [Original threshold evaluation and offline explorer](reports/cluegiver/) |
| `experiments.compare_search` | [Fixed versus adaptive search budgets](reports/search_comparison/) |
| `experiments.compare_sampling` | [Limited-sampling benchmarks](reports/limited_sampling/README.md) |
| `experiments.compare_rsa` | [Deterministic RSA versus original search](reports/rsa/) |
| `experiments.compare_rsa_probabilities` | [Three probabilistic RSA speakers scored on recorded clues](reports/rsa_probabilities/summary.csv) |
| `cluegiver.simulate_rsa` | [Section 3 synthetic choices](reports/rsa_simulation/README.md). Install Matplotlib first with `python -m pip install matplotlib`. |
| `experiments.compare_embeddings` | [GloVe and fastText benchmarks](reports/embedding_comparison/README.md). The guide supplies dependencies, weights, and required arguments. |

Model code lives in `cluegiver/`, comparison scripts in `experiments/`, the paired five-model evaluation framework in [`evaluation/`](evaluation/README.md), and automated checks in `tests/`. The clue givers read `data/clue_generation_task/`. For a descriptive overview of all six task exports, open the [EDA notebook](%28all.csv%29codenames_eda.ipynb).
