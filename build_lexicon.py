"""Rebuild data/lexicon_*.npz from a spaCy vector model (optional; the
bundled file was built with en_core_web_lg 3.8.0, Common-Crawl GloVe-style
300-d vectors).

    pip install spacy && python -m spacy download en_core_web_lg
    python build_lexicon.py --model en_core_web_lg

Candidate clues = SWOW-EN cue words (12,218; the vocabulary used by
Kumar et al.) that have a vector. Board words from both datasets are added
as non-candidates so every board can be scored. Frequencies are SUBTLEX-US
log10 counts (LgSUBTLWF) shipped in data/swow_vocab_subtlex.csv.
"""
import argparse, json, os
import numpy as np, pandas as pd
from semantics import DATA

ap = argparse.ArgumentParser(); ap.add_argument("--model", default="en_core_web_lg")
args = ap.parse_args()
import spacy
V = spacy.load(args.model).vocab
voc = pd.read_csv(os.path.join(DATA, "swow_vocab_subtlex.csv"))
voc = voc[voc.Word.astype(str).str.fullmatch(r"[a-z]+")]
words = [w for w in voc.Word if V.has_vector(w)]
freq = dict(zip(voc.Word, voc.LgSUBTLWF))
board = set(w for b in json.load(open(os.path.join(DATA, "connector_boards.json"))).values() for w in b)
cc = pd.read_csv(os.path.join(DATA, "cultural_codes_clues.csv"))
for col in ("targets", "assassins", "bystanders"):
    board |= set(w for s in cc[col] for w in s.split("|"))
extra = [w for w in sorted(board - set(words)) if V.has_vector(w)]
allw = words + extra
E = np.stack([V.get_vector(w) for w in allw]).astype(np.float32)
E /= np.linalg.norm(E, axis=1, keepdims=True)
np.savez_compressed(os.path.join(DATA, f"lexicon_{args.model.split('_')[-1]}.npz"),
                    words=np.array(allw), E=E.astype(np.float16),
                    logfreq=np.array([freq.get(w, np.nan) for w in allw], np.float32),
                    is_candidate=np.array([True] * len(words) + [False] * len(extra)))
print(len(words), "candidates,", len(extra), "extra board words")
