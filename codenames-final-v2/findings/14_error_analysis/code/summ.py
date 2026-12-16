import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this finding's folder
ROOT = os.path.dirname(os.path.dirname(HERE))                        # repository root
sys.path.insert(0, ROOT)
os.chdir(HERE)  # intermediate and output files are read and written in the finding's folder
import pandas as pd, numpy as np
from nltk.corpus import wordnet as wn
D=pd.read_csv("clues.csv",keep_default_na=False,na_values=[""]); S=D[D.scorable].copy().set_index("row")
il=pd.read_csv(os.path.join(ROOT, "results", "spec_cv5_final", "item_ll.csv"),index_col=0).reindex(S.index)
S["cls"]=np.where(S.n_dir==S.n,"linked to all targets",np.where(S.n_dir>0,"linked to some targets","no direct link"))
S["band"]=np.where(S["rank"]<=5,"top 5",np.where(S["rank"]<=100,"6-100","below 100"))
def depth(w):
    s=wn.synsets(w,"n"); return s[0].min_depth() if s else np.nan
S["depth"]=S.clue.map(depth)
print(S.groupby("band").agg(n=("ll","size"),ll=("ll","mean"),freq=("freq","mean"),depth=("depth","mean"),sim_max=("sim_max","mean"),sim_min=("sim_min","mean"),hyper=("n_hyper",lambda x:(x>0).mean()),comp=("n_comp",lambda x:(x>0).mean()),nolink=("n_dir",lambda x:(x==0).mean()),three=("n",lambda x:(x==3).mean())).round(3).to_string())
cols=["rich:back+two","rich:nb-back+two","B-inf","B-1","A","K&H-shared","uniform"]
for g,idx in S.groupby("cls").groups.items(): print(g,len(idx),il.loc[idx,cols].mean().round(2).to_dict())
for g,idx in S.groupby("band").groups.items(): print(g,len(idx),il.loc[idx,cols].mean().round(2).to_dict())
# which model is best on each clue among B+, A
print("A beats B+ on share of clues by class:", ((il["A"]>il["rich:back+two"]).groupby(S.cls).mean().round(2)).to_dict())
tot=S.ll.sum(); 
for g,sub in S.groupby("cls"): print(g, "n",len(sub),"share of clues %.3f"%(len(sub)/len(S)),"share of total -LL %.3f"%(sub.ll.sum()/tot))
print("mean LL without no-link clues:", S[S.cls!="no direct link"].ll.mean().round(3))
# imputation for excluded
U=pd.read_csv("unscorable.csv")
U["cls"]=np.where(U.n_dir==U.n,"linked to all targets",np.where(U.n_dir>0,"linked to some targets","no direct link"))
m=S.groupby("cls").ll.mean(); print(U.cls.value_counts().to_dict(), (U.cls.value_counts(normalize=True)).round(2).to_dict(), S.cls.value_counts(normalize=True).round(2).to_dict())
imp=U.cls.map(m).mean(); print("imputed LL for excluded if in vocab, by class: %.2f"%imp)
for lab,v in [("class-imputed",imp),("uniform",-9.327)]:
    print(lab,"-> all 673: B+ %.3f"%((S.ll.sum()+len(U)*v)/673))
print("differences shrink by factor", round(568/673,3), "if every model scored the excluded clues alike: B+-A %.2f, B+-Binf %.3f"%(0.945*568/673,0.219*568/673))
