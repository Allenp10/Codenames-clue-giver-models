# Comparing published clue-giver baselines

We compared both baselines against the project's existing, validation-selected tolerance of 0.50 using identical targets and visible distractors. All 6,875 training examples were available to the retrieval index. Evaluation covers all 455 validation and 373 test turns, including human clues outside the training vocabulary. The previously analyzed test set supports an exploratory comparison.

| Method | Validation matches | Test matches | Single-target test matches | Multi-target test matches | Mean test cosine |
|---|---:|---:|---:|---:|---:|
| Threshold, tolerance 0.50 | 81/455 | 66/373 | 57/279 | 9/94 | 0.375 |
| GloVe, published scoring rule | 10/455 | 9/373 | 6/279 | 3/94 | 0.250 |
| fastText nearest training prompt | 3/455 | 0/373 | 0/279 | 0/94 | 0.117 |

Exact match compares normalized clue strings with the recorded human clue. Mean cosine compares the English Common Crawl fastText word vectors for the predicted and recorded clues on every turn. The Cultural Codes paper also reports ROUGE-1 and uses a percentage scale for semantic similarity. Our exact-match numbers and 0–1-style decimal presentation of cosine use the project's reporting conventions (cosine itself ranges from −1 to 1). These metrics measure reproduction of players' word choices. Nobody guessed from the newly generated clues in this evaluation.

### GloVe clue generation

We reproduced the unaugmented GloVe configuration of Koyyalagunta et al. We used their 300-dimensional Wikipedia/Gigaword GloVe release (400,000 entries), took the union of the 500 nearest neighbors of each supplied target, and applied their alphabetic, substring, and Porter-stem legality checks. A candidate's score is the sum of its target cosine similarities minus half its largest distractor cosine. This corresponds to Equation 1 with weights 1 and 0.5. The original experiments used boards where the model could select its targets. Here the dataset supplies the targets, both avoid and neutral words act as distractors, and alphabetical order breaks exact score ties. The separate DETECT-enhanced model uses extra resources and is outside this comparison. [Paper](https://arxiv.org/abs/2105.05885) · [Reference code](https://github.com/divyakoyy/codenames/tree/1dc673dde41351b2b2140f998870c696572cd126)

The vocabulary-control variant scores all 1,853 of the project's 1,965 training clue types present in GloVe and applies the project's exact board-word exclusion. It matched **17/373** test clues, with mean cosine **0.279**. The broader published shortlist and the training-vocabulary variant have different candidate and legality rules. The project vocabulary could reproduce 294/373 recorded test clues under its eligibility check.

### fastText retrieval

Shaikh et al. describe returning the output for the nearest training input using pretrained fastText. Their released scoring code identifies the English Common Crawl model, but it does not specify the prompt-pooling implementation for k-NN. Our reconstruction applies the native fastText sentence-vector operation to the full unmodified `base_text` field, normalizes the resulting vectors, and selects the training row with the largest cosine. Ties go to the first training row. Held-out reference clues enter metric computation only. The raw baseline returns the retrieved clue verbatim after the same case and whitespace normalization used for all models. A second variant retrieves the closest training row with a project-eligible clue. [Paper, §5](https://aclanthology.org/2023.findings-acl.410/) · [Released fastText scorer](https://github.com/SALT-NLP/codenames/blob/9bf4550e681f7a42ac406439b00b0c717f59f13c/models/baseline_summarization_wvec.py)

On test, only 14 retrieved turns shared any target with the query, and only five had exactly the same target set. Full-prompt similarity can therefore select a board with a different clue-giving goal. The eligibility filter changed one test prediction and yielded zero exact matches. This finding applies to full-prompt retrieval. Other representations of targets and distractors can select different neighbors.

### Reproduce

Use a Python environment with the dependencies in `requirements-embeddings.txt`. Run the following from the project root. The two pretrained weights are external inputs and require several GB of disk space and RAM. The paths below match the local run.

```sh
python3 -m pip install -r requirements-embeddings.txt
curl -fL https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-wiki-gigaword-300/glove-wiki-gigaword-300.gz -o /private/tmp/ccm-glove-wiki-gigaword-300.gz
curl -fL https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.en.300.bin.gz -o /private/tmp/ccm-fasttext-cc.en.300.bin.gz
gzip -dc /private/tmp/ccm-fasttext-cc.en.300.bin.gz > /private/tmp/ccm-fasttext-cc.en.300.bin
python3 -m experiments.compare_embeddings --glove /private/tmp/ccm-glove-wiki-gigaword-300.gz --fasttext /private/tmp/ccm-fasttext-cc.en.300.bin
```

[All metrics including exact threshold and RSA](summary.csv) · [Predictions for each turn](predictions.csv) · [Neighbor row IDs, cosine and target overlap](neighbors.csv). Row IDs are one-based within each original split.
