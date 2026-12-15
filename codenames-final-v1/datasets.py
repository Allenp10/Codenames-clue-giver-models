"""Loaders that turn the two public datasets into `Item`s.

Connector (Kumar, Steyvers & Balota 2021; Kumar, Garg & Hawkins 2021)
    github.com/hawkrobe/connector_cogsci, osf.io/haes8
    Speaker sees a 20-word board, two highlighted targets, gives ONE clue for
    both. No assassin; the other 18 words are distractors. 2,250 clue trials,
    60 word pairs, with clue response time and difficulty (Easy/Medium/Hard).

Cultural Codes (Shaikh et al. 2023, Codenames Duet)
    github.com/SALT-NLP/codenames, `clue_generation_task`
    Giver has ALREADY chosen the target set (1-5 words, mostly 1); board shows
    3 assassins ("black") and ~13 bystanders ("tan"). 7,703 clues with giver /
    guesser demographics.
"""
from __future__ import annotations

import json
import os
from collections import Counter

import pandas as pd

from models import Item
from semantics import DATA


def connector_items(lex, experiment=None):
    trials = pd.read_csv(os.path.join(DATA, "connector_trials.csv"))
    pairs = pd.read_csv(os.path.join(DATA, "connector_pairs.csv"))
    boards = json.load(open(os.path.join(DATA, "connector_boards.json")))
    if experiment:
        trials = trials[trials.Experiment == experiment]
    trials = trials.assign(clue=trials.Clue1.astype(str).str.lower().str.strip())
    board_of = {(r.Experiment, r.Word1, r.Word2): r.boardnames for r in pairs.itertuples()}
    items, cache = [], {}
    for (exp, w1, w2), g in trials.groupby(["Experiment", "Word1", "Word2"]):
        board = boards[board_of[(exp, w1, w2)]]
        others = [w for w in board if w not in (w1, w2)]
        it = Item(targets=[w1, w2], bystanders=others,
                  clues=dict(Counter(g.clue)),
                  meta=dict(experiment=exp, level=g.Level.iloc[0],
                            median_rt=float(g["Player1.RT"].median()) / 1000,
                            guess_acc=float(g["Player2.ACC"].mean()),
                            n=len(g)))
        if all(lex.has(w) for w in it.board) and all(lex.has_vector(w) for w in it.targets):
            items.append(it.prepare(lex, cache))
    return items


def cultural_codes_items(lex, n_items=500, max_targets=3, seed=0, min_targets=1):
    df = pd.read_csv(os.path.join(DATA, "cultural_codes_clues.csv"))
    df["n_targets"] = df.targets.str.count(r"\|") + 1
    df = df[(df.n_targets <= max_targets) & (df.n_targets >= min_targets)]
    if n_items and n_items < len(df):
        df = df.sample(n_items, random_state=seed)
    items, cache = [], {}
    for r in df.itertuples():
        it = Item(targets=r.targets.split("|"), assassins=r.assassins.split("|"),
                  bystanders=r.bystanders.split("|"), clues={r.clue: 1},
                  meta=dict(n_targets=r.n_targets, country=r.giver_country,
                            native=r.giver_native))
        if all(lex.has(w) for w in it.board) and all(lex.has_vector(w) for w in it.targets):
            items.append(it.prepare(lex, cache))
    return items


def toy_item():
    """A board from the team's own 2 Nov game (team colours invented)."""
    return Item(targets=["doctor", "needle"],
                assassins=["war"],
                bystanders=["march", "seal", "roulette", "degree", "line", "moon",
                            "wake", "block", "honey",
                            "iron", "dragon", "drill", "camera", "tablet", "jam",
                            "green", "fish", "tube", "pie", "church"])
