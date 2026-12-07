# Five-model evaluation framework

A paired evaluator for the team's five clue-giver models. Every model sees the same board and the same two targets. Each one returns a full probability distribution over legal clues. The evaluator then scores how well that distribution predicts the clue a person actually gave. Only the evaluator sees the human clue.

| File | Purpose |
|---|---|
| `Codenames_Five_Models.ipynb` | Walkthrough, model registry and an offline synthetic demo. Start here. |
| `codenames_five_models.py` | The same definitions as the notebook's library cells, for import from scripts: `make_models`, `evaluate`, `export`, `load_glove`, and the example MH + RSA adapter `make_mh_rsa`. |

## Model slots

| ID | Model | Reference |
|---|---|---|
| M1 | Independent SWOW sampling + RSA | |
| M2 | Random walk + RSA | Kumar & Hawkins |
| M3 | RSA only | Frank & Goodman |
| M4 | MCMC | |
| M5 | MCMC + RSA | |

All five slots are empty. The demo temporarily puts the example MH + RSA adapter in M5, using its own registry. This adapter is a placeholder, not a team model.

## Connecting a model

Each model exposes one function:

```python
def predict(board: list[str], targets: list[str], turn_id: str) -> dict[str, float]:
    ...
```

- Return the natural log probability of **every legal clue**: each word in the shared vocabulary that is not on the board. Do not return board words.
- All values must be finite, and their exponentials must sum to 1 (tolerance 1e-6). Sampling models must give a smoothed predictive distribution that also covers words they never sampled.
- Load resources and frozen parameters once, when you build the predictor. Never use `turn_id` to look up the human clue. Use it only for things like a reproducible seed.

Keep each model in its own file. Wrap existing code in an adapter, and do not edit the existing code. That applies to `cluegiver/` and `akshat-clue-giver-models/`. Then register the function. From the project root:

```python
from evaluation.codenames_five_models import make_models, evaluate, export, load_glove
from my_model import predict as predict_walk   # your adapter

models = make_models(M2=predict_walk)          # unfilled slots stay None (pending)
matrix, trials, excluded = evaluate(rows, models, vocab, vectors=load_glove(vocab), preview=True)
```

`preview=True` scores only the connected models. The final run omits `preview` and stops with an error if any slot is empty.

## Evaluation metrics

Models are ranked by each turn's legal clues. Rank 1 is the most probable clue, and ties are broken alphabetically. Only turns that every active model can score are included (paired turns).

| Metric | Better | Definition |
|---|---|---|
| `mean_log_likelihood` | Higher | Mean natural log probability of the recorded clue. **Primary metric.** |
| `top_1_accuracy` | Higher | Fraction of turns where the recorded clue is ranked 1. |
| `top_5_accuracy` | Higher | Fraction of turns where the recorded clue is ranked 1–5. |
| `median_rank` | Lower | Median rank of the recorded clue. |
| `semantic_similarity` | Higher | Mean GloVe 100d cosine between the top prediction and the recorded clue. |
| `paired_N` | Count | Eligible turns shared by all active models. |
| `cosine_N` | Count | Paired turns that have vectors for every top prediction and for the recorded clue. |

No composite score is computed. `export()` writes `Matrix`, `Trials`, `Excluded`, `Settings`, `Metric guide` and `Models` as CSV files. It also writes `evaluation.xlsx` when XlsxWriter or openpyxl is installed. Each run must use a new output folder.

## Testing data requirements

Pass a list of dicts or a DataFrame with one record per turn:

| Field | Type | Requirement |
|---|---|---|
| `turn_id` | str | Unique across the dataset. |
| `board` | list[str] | The full board for that turn, with no repeated words. Every word must be in `vocab`. |
| `targets` | list[str] | Exactly two distinct words from `board`. |
| `human_clue` | str | The recorded clue. It must be in `vocab` and not on the board. |

Turns that break these rules are skipped, and the reason is recorded in `Excluded`. Pass lists, not strings. Every model must use the same `vocab` and the same word normalization.

The project's human data is in `data/clue_generation_task/`. Those files have to be converted to this format first, and turns with one target or with three or more targets will be excluded. Choose and freeze each model's settings using only the train and validation splits. Run the final comparison once, on held-out turns.

## Requirements and running the demo

Use Python 3.10+ with `numpy`, `pandas` and `scipy`. Excel output also needs `XlsxWriter` or `openpyxl`. CSV export works without either. To run the notebook you need Jupyter.

Open the notebook and choose **Run All**. The demo runs offline. It uses three invented turns with a 19-word vocabulary and the GloVe vectors embedded in the notebook. It loads no human data and fits nothing. Expected result: M5 shows status `Preview` with `paired_N = 2` and `cosine_N = 2`, one turn is excluded (`demo3`), and M1–M4 are `Pending`. The results are written to a new `demo_*/results/` folder next to the notebook. Git ignores that folder.

`load_glove()` downloads the 128 MiB `glove-wiki-gigaword-100` file only when it is called for real data. The file is cached in `~/gensim-data`, or in `$GENSIM_DATA_DIR` if that is set, and is never stored in this repository.
