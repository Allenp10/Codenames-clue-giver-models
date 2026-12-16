from stage1 import *
V = {
 "base": ["lpw","am"], "nb": ["ssum"], "memory-only": [],
 # utility form
 "lpw-only": ["lpw"], "ecorr+am": ["ecorr","am"], "ecorr_n+am": ["ecorr_n","am"], "lpw+ecorr+am": ["lpw","ecorr","am"],
 "lp1+am": ["lp1","am"],
 "smin": ["smin"], "ssum+smin": ["ssum","smin"], "margin": ["margin"], "smin+sAmax+sDmax": ["smin","sAmax","sDmax"],
 "ssum+sDmax": ["ssum","sDmax"], "ssum+sDmean": ["ssum","sDmean"],
 # assassin
 "base+pat": ["lpw","am","pat"], "lpw+pat": ["lpw","pat"], "lpw+lsafe": ["lpw","lsafe"], "lpw+amax": ["lpw","amax"],
 "base+sAmax": ["lpw","am","sAmax"], "base+aA_sym": ["lpw","am","aA_sym"], "base+aAany": ["lpw","am","aAany"],
 "nb+sAmax": ["ssum","sAmax"], "nb+sAmean": ["ssum","sAmean"], "nb+am": ["ssum","am"], "nb+aA_sym": ["ssum","aA_sym"], "nb+aAany": ["ssum","aAany"],
 "nb+sAmax+sDmax": ["ssum","sAmax","sDmax"],
 # associational guesser
 "assoc-cw.003": ["lpw_cw0.003","am_cw0.003"], "assoc-cw.03": ["lpw_cw0.03","am_cw0.03"],
 "assoc-sym.003": ["lpw_sym0.003","am_sym0.003"], "assoc-sym.03": ["lpw_sym0.03","am_sym0.03"],
 "base+assoc-sym.003": ["lpw","am","lpw_sym0.003","am_sym0.003"], "base+assoc-sym.03": ["lpw","am","lpw_sym0.03","am_sym0.03"],
 "base+assoc-cw.03": ["lpw","am","lpw_cw0.03","am_cw0.03"],
 "nb+assoc-sym.03": ["ssum","lpw_sym0.03"], "nb+aT_cw": ["ssum","aT_cw_sum"], "base+aT_cw": ["lpw","am","aT_cw_sum"],
 "ecorr-sym.03": ["ecorr_sym0.03","pat_sym0.03"],
 # other greens
 "greens-as-distractors": ["lpw_gd","am_g"], "greens-count-correct": ["lpw_gg","am_g"], "ecorr_gg": ["ecorr_gg","am_g"],
 "base+sGmax": ["lpw","am","sGmax"], "base+sGsum": ["lpw","am","sGsum"], "nb+sGsum": ["ssum","sGsum"],
}
T, IL = table(V)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90)
print(T.round(3).to_string(index=False))
T.to_csv("stage1_summary.csv", index=False); IL.to_csv("stage1_item_ll.csv", index=False)
