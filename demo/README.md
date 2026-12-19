# Live demo: how does the model rate your clue?

`live_demo.ipynb` is an interactive notebook. A person looks at a Codenames board, gives a one-word clue for two or three target words, and the final model (B+ with K = 16 sampled candidates) shows:

* the clue's probability and its rank among the roughly 11,000 legal clues,
* the model's own ten most likely clues,
* which board words the model's guesser would pick on hearing the clue.

Nothing is fitted. The notebook reads the saved parameters of the final model (`results/bplus_k16_2026-12-15/team/params.csv`, the official-split fit) and uses the same equations as `hand_check.py`.

## Run

```bash
pip install -r ../requirements.txt notebook
jupyter notebook live_demo.ipynb
```

Run the cells from top to bottom (about 10 seconds), then call `live()` and type at the prompts:

| Type | Board |
|---|---|
| `a` | a new random board; the player picks 2 or 3 green words as targets |
| `b` | a new random board; 2 or 3 random green words are marked as targets |
| `pb`, `pa` | the worked example from the paper's data: a real Cultural Codes turn (row 390 of `data/cultural_codes_clues.csv`) with targets life, death, soul, for which the player said "existence" |
| `3a`, `3b` | one of five saved boards |
| `q` | stop |

`rate(board, clue)` and `rate(board, clue, targets="word word")` score a clue directly. Random boards draw 25 of the 97 Cultural Codes board words that are SWOW cues (9 green, 3 assassins, 13 neutral); a random board's number is its seed, so the same board can be rebuilt.

## Two conditions

The model has no target-selection step: it treats the targets as given. In condition (a) people choose their own targets, in condition (b) the targets are assigned. Every clue is appended to `demo_clues.csv` (not tracked by git), and `summary()` compares the two conditions: mean log probability, median rank, and top-1, top-5 and top-10 accuracy. A clue that is a board word, more than one word, or outside the model's vocabulary is reported and logged as not scored.
