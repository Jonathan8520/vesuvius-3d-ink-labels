"""Shift curve (mean over 8 directions) for all 3 models via the point grid: label of p vs score of the point nearest
rc_p + offset (tol 3 px), macro over groups. Also with local negatives (<=8 px 0841, <=4 px 1447)."""
import numpy as np, json
from scipy.spatial import cKDTree
from scipy.stats import rankdata
S="/tmp/claude-0/s/464152736277/scratchpad"; OUT=f"{S}/audit_r3"
def auc(y,s):
    y=np.asarray(y,bool); n1=y.sum(); n0=(~y).sum()
    if n1==0 or n0==0: return np.nan
    r=rankdata(s); return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
def bm(p):
    L=np.load(p)["logits"].astype(np.float32); return np.where(np.isfinite(L),L,-np.inf).max(0)
dirs=[(1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)]
res={}
for s in ("0841","1447"):
    P=np.load(f"{S}/sec/pts_{s}_rc.npz"); lab=P["label"].astype(bool); grp=P["group"]; rc=P["rc"].astype(float)
    keep=np.load(f"{OUT}/keep_{s}.npy"); dn=np.load(f"{OUT}/dist_{s}.npy"); Rl=8 if s=="0841" else 4
    sc={"v8b":bm(f"{S}/k1b/train_1b/eval_secondary/{s}__v8b.npz"),"r3s":bm(f"{S}/k1b/train_1b/eval_secondary/{s}__r3s.npz"),
        "rv3":bm(f"{S}/k1b/train_1b/reader_v3_secondary/{s}__reader-v3.npz")}
    G=np.unique(grp); trees={}
    for g in G:
        idx=np.where(keep&(grp==g))[0]
        trees[g]=(idx,cKDTree(rc[idx]))
    R={}
    for m in (0,8,16,32,64,128):
        acc={k:[] for k in sc}; accl={k:[] for k in sc}; cov=[]
        for (a,b) in (dirs if m else [(1,0)]):
            n=np.hypot(a,b); off=np.array([round(m*a/n),round(m*b/n)]) if m else np.array([0,0])
            pg={k:[] for k in sc}; pgl={k:[] for k in sc}
            for g in G:
                idx,t=trees[g]; d,j=t.query(rc[idx]+off); ok=d<=3; cov.append(ok.mean())
                y=lab[idx][ok]; loc=y|(dn[idx][ok]<=Rl)
                for k,v in sc.items():
                    vv=v[idx][j[ok]]
                    pg[k].append(auc(y,vv)); pgl[k].append(auc(y[loc],vv[loc]))
            for k in sc:
                acc[k].append(np.nanmean(pg[k])); accl[k].append(np.nanmean(pgl[k]))
        R[m]={k:[round(100*float(np.mean(acc[k])),1),round(100*float(np.mean(accl[k])),1)] for k in sc}
        R[m]["coverage"]=round(float(np.mean(cov)),3)
        print(s,m,R[m])
    res[s]=R
json.dump(res,open(f"{OUT}/localneg_audit/audit8.json","w"),indent=1)
