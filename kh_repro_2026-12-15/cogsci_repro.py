"""Reproduce Kumar, Garg & Hawkins (2021, CogSci) Table 3, SWOW rows.

Functions below are copied from hawkrobe/connector_cogsci analysis/model_results.ipynb
(cells 18, 22, 26, 30, 53, 70), only re-wrapped so they run as a script.
The SWOW embedding is read from the 2025 repo (data/exp1/model_input/swow_embeddings.csv)
because the 2021 embedding zip sits on Google Drive.

usage: python cogsci_repro.py <connector_cogsci dir> <lexical-search-and-pragmatics dir> <out dir>
"""
import sys, json, itertools
import numpy as np, pandas as pd, scipy.spatial.distance
from scipy.special import softmax

cog, kh, out = sys.argv[1:4]
sample_df = pd.read_csv(f"{cog}/data/vocab.csv")
emb = pd.read_csv(f"{kh}/data/exp1/model_input/swow_embeddings.csv").transpose().values
assert emb.shape == (12218, 300)
boards = json.load(open(f"{cog}/data/boards.json"))
expdata = pd.read_csv(f"{cog}/data/final_board_clues_all.csv", encoding="unicode_escape")
target_df = pd.read_csv(f"{cog}/data/connector_wordpairs_boards.csv")
target_df["wordpair"] = target_df["Word1"] + "-" + target_df["Word2"]
vocab = list(sample_df["Word"])


def compute_board_combos(board_name):
    board = boards[board_name]
    combs_df = pd.DataFrame(list(itertools.combinations(board, 2)), columns=["Word1", "Word2"])
    combs_df["wordpair"] = combs_df["Word1"] + "-" + combs_df["Word2"]
    return combs_df


board_combos = {b: compute_board_combos(b) for b in boards}


def create_board_matrix(combs_df, context_board, embeddings):
    board_df = sample_df[sample_df["Word"].isin(context_board)]
    board_vectors = embeddings[list(board_df.index)]
    clue_sims = 1 - scipy.spatial.distance.cdist(board_vectors, embeddings, "cosine")
    board_df = board_df.reset_index()
    f_w1 = np.array([clue_sims[board_df[board_df["Word"] == r["Word1"]].index.values[0]] for _, r in combs_df.iterrows()])
    f_w2 = np.array([clue_sims[board_df[board_df["Word"] == r["Word2"]].index.values[0]] for _, r in combs_df.iterrows()])
    return ((f_w1 + 1) / 2) * ((f_w2 + 1) / 2)


board_matrices = {b: create_board_matrix(board_combos[b], boards[b], emb) for b in boards}


def literal_guesser_np(board_name):
    return softmax(board_matrices[board_name], axis=0)


def pragmatic_speaker_np(board_name, beta, costweight):
    literal_guesser_prob = np.log(literal_guesser_np(board_name))
    clues_cost = -np.array(list(sample_df["LgSUBTLWF"]))
    utility = (1 - costweight) * literal_guesser_prob - costweight * clues_cost
    return softmax(beta * utility, axis=1)


def speaker_board_func(combs_df, context_board, alpha, beta, tdf):
    board_df = sample_df[sample_df["Word"].isin(context_board)]
    board_vectors = emb[list(board_df.index)]
    clue_sims = (1 - scipy.spatial.distance.cdist(board_vectors, emb, "cosine") + 1) / 2
    w1 = [list(board_df["Word"]).index(r["Word1"]) for _, r in tdf.iterrows()]
    w2 = [list(board_df["Word"]).index(r["Word2"]) for _, r in tdf.iterrows()]
    clue_prod = np.multiply(clue_sims[w1], clue_sims[w2])
    avg = np.mean(np.array([np.delete(clue_sims, [w1[i], w2[i]], axis=0) for i in range(len(w1))]), axis=1)
    return softmax(beta * np.subtract(alpha * clue_prod, (1 - alpha) * avg), axis=1)


cb = pd.DataFrame({"Experiment": ["E1"] * 10 + ["E2"] * 10,
                   "Board": ["TrialList" + str(i) for i in range(1, 11)] * 2,
                   "boardnames": [f"e1_board{i}_words" for i in range(1, 11)] + [f"e2_board{i}_words" for i in range(1, 11)]})


def score(kind, p0, p1):
    rows = []
    for _, row in cb.iterrows():
        bn = row["boardnames"]
        tdf = target_df[(target_df["boardnames"] == bn) & (target_df["Experiment"] == row["Experiment"])]
        pairs = list(tdf["wordpair"])
        if kind == "rsa":
            sm = pragmatic_speaker_np(bn, p0, p1)
            wl = list(board_combos[bn]["wordpair"])
            y = np.array([sm[wl.index(wp)] for wp in pairs])
        else:
            y = speaker_board_func(board_combos[bn], boards[bn], p1, p0, tdf)
        rank = (-y).argsort(axis=1).argsort(axis=1)
        eb = expdata[(expdata["Board"] == row["Board"]) & (expdata["Experiment"] == row["Experiment"])]
        for _, r in eb.iterrows():
            wp = str(r["wordpair"]).replace(" ", "")
            if r["Clue1"] in vocab:
                ci = vocab.index(r["Clue1"]); wi = pairs.index(wp)
                rows.append(dict(Experiment=row["Experiment"], boardnames=bn, wordpair=wp, clue=r["Clue1"],
                                 clueCount=r["clueCount"], prob=y[wi, ci], rank=rank[wi, ci]))
    d = pd.DataFrame(rows)
    ll = float((d.clueCount * np.log(d.prob)).sum())
    n = int(d.clueCount.sum())
    top5 = float((d.clueCount * (d["rank"] < 5)).sum() / n)
    top5_types = float((d["rank"] < 5).mean())
    mrank = float((d.clueCount * d["rank"]).sum() / n)
    return d, dict(LL=ll, n_tokens=n, n_types=len(d), LL_per_clue=ll / n, top5_tokens=top5,
                   top5_types=top5_types, mean_rank_tokens=mrank, mean_rank_types=float(d["rank"].mean()))


res = []
for name, kind, p0, p1, pub in [
    ("SWOW Pragmatic", "rsa", 25.1522030761838, 0.03863169001849234, -12895.74),
    ("SWOW Target-only", "board", 23.488850322875496, 1.0, -13204.00),
    ("SWOW Target+Board (alpha .9)", "board", 23.488850322875496, 0.9, -13287.74),
]:
    d, s = score(kind, p0, p1)
    s.update(model=name, published_LL=pub, diff=s["LL"] - pub)
    res.append(s)
    d.to_csv(f"{out}/cogsci2021_items_{kind}_{p1:.3f}.csv", index=False)
    print(s, flush=True)
pd.DataFrame(res).to_csv(f"{out}/cogsci2021_table3_repro.csv", index=False)
