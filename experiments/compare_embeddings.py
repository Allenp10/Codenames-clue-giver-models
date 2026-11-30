"""Reproduce the published GloVe speaker and reconstruct fastText prompt retrieval."""
import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import fasttext
import numpy as np

from cluegiver.evaluate import write_csv
from cluegiver.glove import GloveSpeaker
from cluegiver.model import DATA, ClueGiver, load_split
from cluegiver.rsa import DEFAULT_SCALE, RSAGiver

OUT = Path(__file__).resolve().parents[1] / "reports" / "embedding_comparison"
CHOSEN = "Threshold 0.50"
RETRIEVAL = "fastText 1-NN"
LEGAL = "fastText 1-NN eligible"


def unit_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1)


def prompt_vectors(ft, split):
    with (DATA / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
        vectors = [ft.get_sentence_vector(r["base_text"]) for r in csv.DictReader(stream)]
    # Compare sentence vectors in float64 to distinguish near-neighbors.
    return unit_rows(np.array(vectors, dtype=np.float64))


def compare(args):
    train = load_split("train")
    model = ClueGiver(train)
    rsa = RSAGiver(model, DEFAULT_SCALE)
    speaker = GloveSpeaker(args.glove, sorted(model.word_index), set(model.clues))
    ft = fasttext.load_model(str(args.fasttext))
    bank = prompt_vectors(ft, "train")

    @lru_cache(maxsize=None)
    def word_vector(word):
        v = ft.get_word_vector(word).astype(np.float64)
        norm = np.linalg.norm(v)
        if not norm:
            raise ValueError(f"Missing semantic evaluation vector for {word!r}")
        return v / norm

    predictions = []
    selected_neighbors = []
    for split in ("val", "test"):
        turns = load_split(split)
        queries = prompt_vectors(ft, split)
        assert len(queries) == len(turns) and len(train) == len(bank)
        similarities = queries @ bank.T
        for i, (b, similarity) in enumerate(zip(turns, similarities), 1):
            clues = speaker.predict(b)
            visible = set(b.targets + b.avoid + b.neutral)
            nearest = int(similarity.argmax())
            raw = train[nearest].reference
            eligible = nearest
            if not raw.isalpha() or raw in visible:
                order = np.argsort(-similarity, kind="stable")
                eligible = next(j for j in order if train[j].reference.isalpha() and train[j].reference not in visible)
            clues.update({RETRIEVAL: raw, LEGAL: train[eligible].reference})
            neighbor_targets = set(train[nearest].targets)
            current_targets = set(b.targets)
            selected_neighbors.append(dict(split=split, row=i, nearest_train_row=nearest+1,
                                           cosine=similarity[nearest], eligible_train_row=eligible+1,
                                           eligible_cosine=similarity[eligible],
                                           target_overlap=len(current_targets & neighbor_targets),
                                           same_target_set=int(current_targets == neighbor_targets)))
            space = model.prepare(b)
            clues[CHOSEN] = model.search(space, 0.5)[0]
            clues["Threshold exact"] = model.search(space, 0)[0]
            clues["RSA exact"] = rsa.search(rsa.prepare(b, space))[0]
            for policy, clue in clues.items():
                predictions.append(dict(split=split, row=i, targets="|".join(b.targets), target_count=len(b.targets),
                                        model=policy, clue=clue, reference=b.reference,
                                        exact_match=int(clue == b.reference),
                                        reference_cosine=float(np.clip(word_vector(clue) @ word_vector(b.reference), -1, 1)),
                                        eligible=int(clue.isalpha() and clue not in visible),
                                        reference_in_project_pool=int(b.reference in model.clue_index and b.reference not in visible)))
    groups = defaultdict(list)
    for r in predictions:
        for subset in ("all", "single" if r["target_count"] == 1 else "multi"):
            groups[r["split"], r["model"], subset].append(r)
    summary = []
    for (split, model_name, subset), group in groups.items():
        summary.append(dict(split=split, model=model_name, subset=subset, turns=len(group),
                            matches=sum(r["exact_match"] for r in group), match_rate=mean(r["exact_match"] for r in group),
                            mean_cosine=mean(r["reference_cosine"] for r in group),
                            eligible_count=sum(r["eligible"] for r in group),
                            project_reference_coverage=mean(r["reference_in_project_pool"] for r in group)))
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "predictions.csv", predictions)
    write_csv(OUT / "neighbors.csv", selected_neighbors)
    write_csv(OUT / "summary.csv", summary)
    print("Shared GloVe candidate coverage:", len(speaker.training_ids), "/", len(model.clues))
    for r in summary:
        if r["split"] == "test" and r["subset"] == "all":
            print(r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glove", required=True, type=Path, help="gensim glove-wiki-gigaword-300.gz")
    parser.add_argument("--fasttext", required=True, type=Path, help="uncompressed cc.en.300.bin")
    compare(parser.parse_args())
