"""GloVe clue generation with published and training-vocabulary candidate sets."""
import gzip

import numpy as np
from nltk.stem import PorterStemmer


GLOVE = "GloVe published"
SHARED = "GloVe training vocabulary"


class GloveSpeaker:
    def __init__(self, filename, board_words, train_clues):
        with gzip.open(filename, 'rb') as stream:
            count, dims = map(int, stream.readline().split())
            words = []
            vectors = np.empty((count, dims), dtype=np.float32)
            for i, line in enumerate(stream):
                word, values = line.split(b' ', 1)
                words.append(word.decode())
                vectors[i] = np.fromstring(values.decode('ascii'), sep=' ', dtype=np.float32)
        if len(words) != count or dims != 300:
            raise ValueError("Expected complete 300-dimensional GloVe vocabulary")
        index = {w: i for i, w in enumerate(words)}
        self.board_index = {w: j for j, w in enumerate(board_words)}
        board_ids = [index[w] for w in board_words]
        norms = np.linalg.norm(vectors, axis=1)
        vectors /= np.where(norms > 0, norms, 1)[:, None]
        # Compute cosine only against board words. All 400k words are eligible
        # to enter the published 500-nearest shortlist before clue filtering.
        similarity = vectors @ vectors[board_ids].T
        neighbors = {}
        retained = {index[w] for w in train_clues if w in index}
        for j, w in enumerate(board_words):
            scores = similarity[:, j].copy()
            scores[board_ids[j]] = -np.inf
            ids = np.argpartition(scores, -500)[-500:]
            neighbors[w] = {int(i) for i in ids if words[i].isalpha()}
            retained.update(neighbors[w])
        retained = sorted(retained, key=lambda i: words[i])
        local = {old: new for new, old in enumerate(retained)}
        self.words = [words[i] for i in retained]
        self.sim = similarity[retained]
        self.neighbors = {w: [local[i] for i in ids] for w, ids in neighbors.items()}
        self.training_ids = np.array([i for i, w in enumerate(self.words) if w in train_clues])
        stem = PorterStemmer().stem
        self.stems = {w: stem(w) for w in set(self.words).union(board_words)}

    def predict(self, b):
        target = [self.board_index[w] for w in b.targets]
        distract = [self.board_index[w] for w in b.avoid + b.neutral]
        scores = self.sim[:, target].sum(axis=1)
        if distract:
            scores -= 0.5 * self.sim[:, distract].max(axis=1)
        visible = set(b.targets + b.avoid + b.neutral)
        stems = {self.stems[w] for w in visible}
        pool = sorted({i for w in b.targets for i in self.neighbors[w]})
        # Port of the public alpha/substring/Porter filters.
        legal = [i for i in pool if self.stems[self.words[i]] not in stems and
                 not any(w in self.words[i] or self.words[i] in w for w in visible)]
        # Controlled variant shares the project's vocabulary and exact-word mask.
        shared = [i for i in self.training_ids if self.words[i] not in visible]
        return {GLOVE: self.words[legal[np.argmax(scores[legal])]],
                SHARED: self.words[shared[np.argmax(scores[shared])]]}
