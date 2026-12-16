"""Run K&H's own models/search.py (class SWOW) on Experiment 1, unmodified.
usage: python run_their_search.py <repo/models dir> <exp dir>"""
import sys, time
import numpy as np
sys.path.insert(0, sys.argv[1])
t = time.time()
np.random.seed(1235)                      # as in their __main__
from search import SWOW
s = SWOW(sys.argv[2])                     # builds swow.gpickle and walks.pkl in <exp>/model_input
print("walks", s.rw.shape, s.rw.dtype, "graph nodes", s.graph.number_of_nodes(), "edges", s.graph.number_of_edges(),
      "vocab", s.vocab_size, "secs", round(time.time() - t))
