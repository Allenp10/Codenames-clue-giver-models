import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this finding's folder
ROOT = os.path.dirname(os.path.dirname(HERE))                        # repository root
sys.path.insert(0, ROOT)
os.chdir(HERE)  # intermediate and output files are read and written in the finding's folder
import pandas as pd, numpy as np
D=pd.read_csv("clues.csv",keep_default_na=False,na_values=[""])
CAT="character costume action adjective virtuous profession elements element person supernatural myth creature folklore legendary negative senses mythical nature science fiction game deceitful fierce crowded metallic".split()
LET=["s","m"]; PHR=["due","blind"]
UNC="bike hurt freeze room kill bus written born smoothly wife unique dead close".split()
M=D[D.scorable&(D["rank"]>100)].copy()
M["type"]=M.clue.map(lambda c:"category or shared-property label" if c in CAT else "shared first letter" if c in LET else "completes a phrase with one target" if c in PHR else "link unclear" if c in UNC else "scene or domain, often a second sense of a target")
print(M.type.value_counts().to_string()); print(M.groupby("type").agg(n=("ll","size"),ll=("ll","mean"),nolink=("n_dir",lambda x:(x==0).mean())).round(2).to_string())
# the random sample of well-fit clues that was labelled (saved with its labels in wellfit_sample_labelled.csv)
G=pd.read_csv("good_sample.csv" if os.path.exists("good_sample.csv") else "wellfit_sample_labelled.csv",keep_default_na=False,na_values=[""]).drop(columns=["type"],errors="ignore")
GC="number fantasy color supernatural conflict place game music change sandwich noise large funny green intelligence attack sports".split()
GS="sketch circle middle hit throw slide fall dot stealthy sick".split()
GP="blank night drama finger button title".split()
G["type"]=G.clue.map(lambda c:"category or shared-property label" if c in GC else "near-synonym of the targets" if c in GS else "completes a phrase with a target" if c in GP else "scene or domain associate")
print(G.type.value_counts().to_string())
U=pd.read_csv("unscorable.csv")
PROP="halloween wednesday 007 batman fbi ironman elon maryland dell lucifer tinder 17th 13th 1917 ireland ufo james powerball instagram russia dna h2o morse mach stpatrick mozart reykjavik olympic manga pearlygates coronavirus covid pandemic roomba midwest davinci henryviii spiderman sci-fi".split()
WP="w__ m____ w___ r-words _?_engine_?_ secrete_ ound s_____ splatch _book".split()
MIS="inteligence datrk".split()
def ut(r):
    if r.why.startswith("illegal"): return "ordinary word, breaks the stem rule"
    if r.why=="stopword": return "function word (out, by, down, same)"
    if r.clue in PROP: return "proper name, cultural or topical reference"
    if r.clue in WP: return "letter pattern or wordplay"
    if r.clue in MIS: return "misspelling"
    return "ordinary but rare, inflected or compound word"
U["type"]=U.apply(ut,axis=1)
print(U.groupby("type").agg(n=("clue","size"),linked_any=("n_dir",lambda x:(x>0).mean()),in_swow=("swow_resp",lambda x:x.mean()),ex=("clue",lambda x:", ".join(list(dict.fromkeys(x))[:8]))).round(2).sort_values("n",ascending=False).to_string())
M.to_csv("misses_labelled.csv",index=False); U.to_csv("excluded_labelled.csv",index=False); G.to_csv("wellfit_sample_labelled.csv",index=False)
