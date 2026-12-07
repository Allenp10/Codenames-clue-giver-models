from pathlib import Path
from collections import Counter
import itertools
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.special import logsumexp

MODEL_NAMES = {
    "M1": "Independent SWOW sampling + RSA",
    "M2": "Random walk + RSA",
    "M3": "RSA only",
    "M4": "MCMC",
    "M5": "MCMC + RSA",
}
MODEL_NOTES = {
    "M1": "",
    "M2": "Kumar & Hawkins",
    "M3": "Frank & Goodman",
    "M4": "",
    "M5": "",
}
METRICS = [
    ("mean_log_likelihood", "Higher", "Mean natural log probability of the recorded clue. Primary metric."),
    ("top_1_accuracy", "Higher", "Fraction of turns with the recorded clue at rank 1."),
    ("top_5_accuracy", "Higher", "Fraction of turns with the recorded clue at ranks 1 through 5."),
    ("median_rank", "Lower", "Median 1-based rank of the recorded clue across paired turns."),
    ("semantic_similarity", "Higher", "Mean GloVe cosine between the top prediction and the recorded clue."),
    ("paired_N", "Count", "Eligible turns shared by all active models."),
    ("cosine_N", "Count", "Shared turns with valid vectors for every top prediction and the recorded clue."),
]

def make_models(*, M1=None, M2=None, M3=None, M4=None, M5=None):
    """Register predictors by slot. None means pending."""
    return dict(M1=M1, M2=M2, M3=M3, M4=M4, M5=M5)

def matrix_template():
    return pd.DataFrame([dict(id=k, model=name, status="Pending", **{m:np.nan for m,_,_ in METRICS})
                         for k,name in MODEL_NAMES.items()])


def load_associations(path):
    # INPUT
    #  path : swow_strengths.csv (cue, response, R123.Strength), from the Kumar & Hawkins repository
    # RETURN
    #  assoc : dict  assoc[cue][response] = P(response | cue)   (each cue's row sums to 1)
    #  vocab : list of all words
    df = pd.read_csv(path, keep_default_na=False, na_values=[])
    df = df[df["R123.Strength"] > 0]
    assoc = {}
    for cue, rows in df.groupby("cue"):
        strengths = rows["R123.Strength"].to_numpy()
        assoc[cue] = dict(zip(rows["response"], strengths / strengths.sum()))
    vocab = sorted(set(df.cue) | set(df.response))
    return assoc, vocab

def make_sampling_tables(assoc):
    # For each cue: its responses and their cumulative probabilities, so that we can draw
    # a response with np.searchsorted(cdf, u)  (inverse-CDF sampling, "Randomness" page)
    return {cue: (list(row.keys()), np.cumsum(list(row.values()))) for cue, row in assoc.items()}
EPS = 0.01     # background noise: chance that any cue brings up a random word
def p_assoc(word, cue, assoc, V):
    # P(word | cue), smoothed: (1 - EPS) * association strength + EPS spread evenly over all words
    return (1 - EPS) * assoc.get(cue, {}).get(word, 0.0) + EPS / V
def log_target(word, targets, assoc, V, combine="or"):
    # Unnormalised log-probability of `word` under the search's target distribution.
    #   combine = "or" : words associated with ANY target   pi(word) = mean over t of P(word | t)
    #                    (how Kumar & Hawkins pool their walks)
    #   combine = "and": words associated with ALL targets  pi(word) = product over t of P(word | t)
    #                    (the Remote Associates Test version)
    if combine == "and":
        return sum(np.log(p_assoc(word, t, assoc, V)) for t in targets)
    return np.log(np.mean([p_assoc(word, t, assoc, V) for t in targets]))
def mh_search(targets, n_steps, assoc, tables, vocab, n_chains=10, seed=0, combine="or"):
    # Metropolis-Hastings search through memory, n_chains chains starting from each target.
    # INPUT
    #  targets  : list of target words
    #  n_steps  : number of MCMC steps per chain  (the search budget)
    #  n_chains : chains per target (more chains = more precise estimate, not a cognitive parameter)
    #  combine  : "or" or "and", see log_target
    # RETURN
    #  chains   : list of chains; each chain is the list of words visited, one per step
    rng = np.random.default_rng(seed)
    V = len(vocab)
    chains = []
    for start in targets:
        for c in range(n_chains):
            x = start
            visited = []
            for step in range(n_steps):
                # 1. propose: usually follow one association from x; with probability EPS jump anywhere
                if rng.random() < EPS or x not in tables:
                    x_new = vocab[rng.integers(V)]
                else:
                    responses, cdf = tables[x]
                    x_new = responses[min(np.searchsorted(cdf, rng.random(), side="right"), len(responses) - 1)]
                # 2. accept or reject (Metropolis-Hastings ratio, in logs)
                log_ratio = (log_target(x_new, targets, assoc, V, combine) - log_target(x, targets, assoc, V, combine)
                             + np.log(p_assoc(x, x_new, assoc, V)) - np.log(p_assoc(x_new, x, assoc, V)))
                if np.log(rng.random()) < log_ratio:
                    x = x_new
                visited.append(x)
            chains.append(visited)
    return chains
DELTA = 0.1    # pseudo-count for words the search never visited
def retrieval_prior(chains, n_steps, vocab):
    # P_search(word): how often the first n_steps of every chain visited each word, plus DELTA.
    # RETURN numpy vector over vocab (sums to 1)
    counts = Counter(w for chain in chains for w in chain[:n_steps])
    c = np.array([counts.get(w, 0) for w in vocab], dtype=float) + DELTA
    return c / c.sum()
def literal_listener(board, k, assoc, vocab):
    # Bayes' rule for every possible clue at once.
    #   hypotheses : every set of k board words (uniform prior)
    #   likelihood : P(clue | h) = product over w in h of P(clue | w)
    #   posterior  : L0(h | clue) = likelihood / sum of likelihoods over hypotheses
    # RETURN
    #  hypotheses : list of k-word tuples
    #  log_L0     : array (len(vocab), len(hypotheses)) of log L0(h | clue)
    V = len(vocab)
    index = {w: i for i, w in enumerate(vocab)}
    log_p = np.full((V, len(board)), np.log(EPS / V))          # log P(clue | w) for every clue, board word
    for j, w in enumerate(board):
        for response, p in assoc.get(w, {}).items():
            log_p[index[response], j] = np.log((1 - EPS) * p + EPS / V)
    hypotheses = list(itertools.combinations(board, k))
    pos = {w: j for j, w in enumerate(board)}
    log_lik = np.stack([log_p[:, [pos[w] for w in h]].sum(axis=1) for h in hypotheses], axis=1)
    log_L0 = log_lik - logsumexp(log_lik, axis=1, keepdims=True)
    return hypotheses, log_L0
def rsa_speaker(log_prior, log_inf, board, vocab, alpha):
    # S1(clue | targets) proportional to P_search(clue) * L0(targets | clue) ** alpha,
    # over every word that is not on the board.
    # RETURN numpy vector over vocab (0 for board words)
    score = log_prior + alpha * log_inf
    on_board = np.isin(vocab, board)
    score = np.where(on_board, -np.inf, score)
    return np.exp(score - logsumexp(score))

def make_mh_rsa(assoc, vocab, *, mh_alpha, steps, chains=10, seed=0):
    """Optional adapter for the original MH + RSA implementation."""
    vocab = list(vocab)
    tables = make_sampling_tables(assoc)
    if steps < 1 or chains < 1 or mh_alpha < 0:
        raise ValueError("Check steps, chains and mh_alpha.")
    def sampled(board, targets, turn):
        import zlib
        rng_seed=(int(seed)+zlib.crc32(str(turn).encode())) % 2**32
        ch=mh_search(targets,steps,assoc,tables,vocab,n_chains=chains,seed=rng_seed,combine="or")
        prior=retrieval_prior(ch,steps,vocab)
        hyps,ls=literal_listener(board,2,assoc,vocab)
        key=tuple(w for w in board if w in targets)
        p=rsa_speaker(np.log(prior),ls[:,hyps.index(key)],board,vocab,mh_alpha)
        return {w:float(np.log(v)) for w,v in zip(vocab,p) if w not in board}
    return sampled


GLOVE_NAME = "glove-wiki-gigaword-100"
GLOVE_URL = f"https://github.com/RaRe-Technologies/gensim-data/releases/download/{GLOVE_NAME}/{GLOVE_NAME}.gz"
GLOVE_MD5 = "40ec481866001177b8cd4cb0df92924f"

def load_glove(words, path=None, *, download=True):
    """Load just the requested 100d vectors from Gensim's GloVe release or a local .txt/.gz file."""
    import gzip, hashlib, os, tempfile, urllib.request
    from shutil import copyfileobj
    wanted = {str(w).lower() for w in words}
    if not wanted:
        return {}
    cache = Path(os.environ.get("GENSIM_DATA_DIR", str(Path.home() / "gensim-data")))
    file = Path(path).expanduser() if path else cache / GLOVE_NAME / (GLOVE_NAME + ".gz")
    def verify(p):
        digest = hashlib.md5()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(1024**2), b""):
                digest.update(block)
        if digest.hexdigest() != GLOVE_MD5:
            raise ValueError(f"GloVe checksum mismatch. Check the cached file at {file}.")
    if not file.is_file():
        if path or not download:
            raise FileNotFoundError(str(file))
        file.parent.mkdir(parents=True, exist_ok=True)
        print("Downloading GloVe 100d (128 MiB). This file will be cached locally.")
        with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            with urllib.request.urlopen(GLOVE_URL, timeout=60) as response, temp.open("wb") as out:
                copyfileobj(response, out)
            verify(temp)
            temp.replace(file)
        finally:
            temp.unlink(missing_ok=True)
    elif path is None:
        verify(file)
    result = {}
    opener = gzip.open if file.suffix.lower() == ".gz" else open
    with opener(file, "rt", encoding="utf-8") as stream:
        for n, line in enumerate(stream):
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                continue
            w, values = fields
            if n == 0 and w.isdigit() and values.isdigit():
                if int(values) != 100:
                    raise ValueError("Expected a 100-dimensional GloVe file.")
                continue
            if w not in wanted:
                continue
            vec = np.asarray(values.split(), dtype=np.float32)
            if vec.shape != (100,) or not np.isfinite(vec).all():
                raise ValueError(f"Invalid GloVe vector for {w}. Expected 100 finite values.")
            result[w] = vec
            wanted.remove(w)
            if not wanted:
                break
    print(f"GloVe vectors loaded: {len(result)}. Missing words: {len(wanted)}.")
    return result


def cosine(lookup, a, b):
    if lookup is None: return np.nan
    a = a if a in lookup else a.lower()
    b = b if b in lookup else b.lower()
    if a not in lookup or b not in lookup: return np.nan
    u,v=np.asarray(lookup[a],float),np.asarray(lookup[b],float)
    den=np.linalg.norm(u)*np.linalg.norm(v)
    return float(u@v/den) if den>0 else np.nan



def evaluate(rows, models, vocab, vectors=None, *, preview=False):
    """Score five registered predictors on common trials. Preview permits incomplete slots."""
    if set(models) != set(MODEL_NAMES):
        raise ValueError("Use make_models() with slots M1 to M5.")
    missing = [k for k in MODEL_NAMES if models[k] is None]
    if missing and not preview:
        raise ValueError("Missing predictors: " + ", ".join(missing))
    active = {k:models[k] for k in MODEL_NAMES if models[k] is not None}
    if not active or not all(callable(f) for f in active.values()):
        raise ValueError("Provide at least one callable predictor and use None for pending slots.")
    if isinstance(rows,pd.DataFrame): rows=rows.to_dict("records")
    vocab=set(vocab)
    results=[]; skipped=[]; seen=set()
    for row in rows:
        key=str(row["turn_id"])
        if key in seen: raise ValueError(f"Duplicate ID {key}")
        seen.add(key)
        b,t,h=row["board"],row["targets"],row["human_clue"]
        if isinstance(b,str) or isinstance(t,str): raise TypeError("Pass lists of words, not text.")
        legal=vocab-set(b)
        reason=None
        if len(t)!=2 or len(set(t))!=2: reason="Requires two distinct targets"
        elif not set(t)<=set(b) or len(b)!=len(set(b)): reason="Invalid board"
        elif not set(b)<=vocab: reason="Board word outside vocabulary"
        elif h not in legal: reason="Human clue unavailable or on board"
        if reason:
            skipped.append(dict(turn_id=key,reason=reason)); continue
        pair=[]
        for name,predict in active.items():
            lp=predict(list(b),list(t),key)
            if set(lp)!=legal: raise ValueError(f"{name}: different candidate set on {key}")
            values=np.asarray(list(lp.values()),float)
            if not np.isfinite(values).all() or abs(logsumexp(values))>1e-6:
                raise ValueError(f"{name}: expected finite normalized log probabilities on {key}")
            order=sorted(lp,key=lambda w:(-lp[w],w))
            rank=order.index(h)+1
            pair.append(dict(turn_id=key,id=name,model=MODEL_NAMES[name],targets=" + ".join(t),human_clue=h,
                top_prediction=order[0],log_p=lp[h],rank=rank,top1=int(rank==1),
                top5=int(rank<=5),cosine=cosine(vectors,order[0],h),top_5_words=", ".join(order[:5])))
        if any(not np.isfinite(q["cosine"]) for q in pair):
            for q in pair:q["cosine"]=np.nan
        results.extend(pair)
    if not results: raise ValueError(f"No paired rows. Exclusions: {skipped[:3]}")
    trials=pd.DataFrame(results)
    stats=trials.groupby("id",sort=False).agg(
        paired_N=("turn_id","size"),mean_log_likelihood=("log_p","mean"),
        top_1_accuracy=("top1","mean"),top_5_accuracy=("top5","mean"),
        median_rank=("rank","median"),semantic_similarity=("cosine","mean"),
        cosine_N=("cosine","count")).reset_index()
    matrix=matrix_template().set_index("id")
    stats=stats.set_index("id")
    matrix.loc[stats.index,stats.columns]=stats
    matrix.loc[stats.index,"status"]="Preview" if preview else "Scored"
    matrix=matrix.reset_index()
    for col in ("paired_N","cosine_N"):
        matrix[col]=matrix[col].astype("Int64")
    return matrix,trials,pd.DataFrame(skipped,columns=["turn_id","reason"])



def export(frames, folder, settings, label="DEMO • synthetic only"):
    """Always write CSV files and add a workbook when an Excel engine is available. Use a fresh output directory."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    sheets=dict(zip(["Matrix","Trials","Excluded"],frames))
    sheets["Settings"]=pd.DataFrame([(k,str(v)) for k,v in settings.items()],columns=["Parameter","Value"])
    sheets["Metric guide"]=pd.DataFrame(METRICS, columns=["Metric","Preferred","Definition"])
    sheets["Models"]=pd.DataFrame([(i,MODEL_NAMES[i],note) for i,note in MODEL_NOTES.items()],
                                columns=["ID","Model","Owner or reference"])
    for title, df in sheets.items():
        df.to_csv(folder / (title + ".csv"), index=False, encoding="utf-8-sig")
    try:
        import xlsxwriter
    except ImportError:
        try:
            import openpyxl
        except ImportError:
            print("Saved six CSV files. For Excel output, run %pip install XlsxWriter in this notebook.")
            return folder / "Matrix.csv"
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
        book = openpyxl.Workbook()
        book.remove(book.active)
        for title, df in sheets.items():
            ws = book.create_sheet(title)
            ws.freeze_panes = "B3"
            ws.sheet_view.showGridLines = False
            ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(df.columns))
            ws["A1"] = label + "  /  " + title
            ws.append(list(df.columns))
            for values in df.itertuples(index=False, name=None):
                ws.append(["N/A" if pd.isna(v) else v for v in values])
            for row in ws.iter_rows():
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"
                    if cell.row <= 2:
                        cell.font = Font(bold=True, color="FFFFFF")
                        cell.fill = PatternFill("solid", fgColor="16304B" if cell.row == 1 else "157267")
            for j, col in enumerate(df.columns, 1):
                letter = get_column_letter(j)
                ws.column_dimensions[letter].width = min(105, max(18, len(col)+5, max([len(str(x)) for x in df[col]]+[0])+3))
                fmt = "0.0%" if "accuracy" in col else ("0.0000" if col in ("log_p","mean_log_likelihood","cosine","semantic_similarity") else "General")
                for cell in ws[letter][2:]:
                    cell.number_format = fmt
            if len(df):
                ws.auto_filter.ref = f"A2:{get_column_letter(len(df.columns))}{len(df)+2}"
        book.save(folder / "evaluation.xlsx")
        return folder / "evaluation.xlsx"
    with pd.ExcelWriter(folder/"evaluation.xlsx",engine="xlsxwriter",engine_kwargs={
        "options":{"strings_to_formulas":False,"strings_to_urls":False}}) as writer:
        book=writer.book
        banner=book.add_format({"bold":True,"bg_color":"#16304B","font_color":"white","valign":"vcenter","indent":1})
        head=book.add_format({"bold":True,"bg_color":"#157267","font_color":"white","valign":"vcenter"})
        for title,df in sheets.items():
            df.to_excel(writer,sheet_name=title,index=False,startrow=2,header=False,na_rep="N/A")
            sh=writer.sheets[title];sh.hide_gridlines(2);sh.freeze_panes(2,1)
            sh.merge_range(0,0,0,max(1,len(df.columns)-1),label+"  /  "+title,banner)
            sh.set_row(0,28);sh.set_row(1,23);sh.write_row(1,0,list(df.columns),head)
            for j,col in enumerate(df):
                fmt="0.0%" if "accuracy" in col else ("0.0000" if col in ("log_p","mean_log_likelihood","cosine","semantic_similarity") else "General")
                width=max(18,len(col)+5,min(105,max([len(str(x)) for x in df[col]]+[0])+3))
                sh.set_column(j,j,width,book.add_format({"num_format":fmt}))
            if len(df): sh.autofilter(1,0,len(df)+1,len(df.columns)-1)
    return folder/"evaluation.xlsx"