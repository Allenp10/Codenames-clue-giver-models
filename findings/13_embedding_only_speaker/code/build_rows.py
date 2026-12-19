"""Lower-cased word table for the spaCy en_core_web_lg vectors: word -> [(is_cased, log prob, vector row, written form)].
Needs: pip install spacy spacy-lookups-data, plus the en_core_web_lg 3.8.0 wheel from github.com/explosion/spacy-models."""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this finding's folder
ROOT = os.path.dirname(os.path.dirname(HERE))                        # repository root
sys.path.insert(0, ROOT)
os.chdir(HERE)  # intermediate and output files are read and written in the finding's folder
import spacy, re, pickle
from spacy.lookups import load_lookups
V = spacy.load("en_core_web_lg", disable=["tagger", "parser", "ner", "lemmatizer", "attribute_ruler"]).vocab
P = load_lookups("en", ["lexeme_prob"]).get_table("lexeme_prob")
pat = re.compile(r"^[a-z0-9][a-z0-9'\-]*$"); rows = {}
for key, row in V.vectors.key2row.items():
    s = V.strings[key]; l = s.lower()
    if pat.match(l):
        rows.setdefault(l, []).append((0 if s == l else 1, P.get(key, -25.0), int(row), s))
pickle.dump(rows, open("rows.pkl", "wb"))
