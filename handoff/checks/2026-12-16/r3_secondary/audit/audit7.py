"""Shift labels vs scores within the point grid (score of the point nearest rc+offset, tol 3 px) for all 3 models."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
S="/tmp/claude-0/s/464152736277/scratchpad"; OUT=f"{S}/audit_r3"
def auc(y,s):
    y=np.asarray(y,bool); n1=y.sum(); n0=(~y).sum(); r=rankdata(s); return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
def bm(p):
    L=np.load(p)["logits"].astype(np.float32); return np.where(np.isfinite(L),L,-np.inf).max(0)
for s in ("0841","1447"):
    P=np.load(f"{S}/sec/pts_{s}_rc.npz"); lab=P["label"].astype(bool); grp=P["group"]; rc=P["rc"].astype(float)
    keep=np.load(f"{OUT}/keep_{s}.npy")
    sc={"v8b":bm(f"{S}/k1b/train_1b/eval_secondary/{s}__v8b.npz"),"r3s":bm(f"{S}/k1b/train_1b/eval_secondary/{s}__r3s.npz"),
        "rv3":bm(f"{S}/k1b/train_1b/reader_v3_secondary/{s}__reader-v3.npz")}
    for g in np.unique(grp):
        idx=np.where(keep&(grp==g))[0]
        if s=="1447": idx=idx[::3]  # subsample for speed
        t=cKDTree(rc[idx])
        out={k:{} for k in sc}
        for dr in range(-40,41,8):
            for dc in range(-40,41,8):
                d,j=t.query(rc[idx]+[dr,dc]); ok=d<=3
                for k,v in sc.items():
                    out[k][(dr,dc)]=auc(lab[idx][ok],v[idx][j[ok]])
        line=[]
        for k in sc:
            best=max(out[k],key=out[k].get)
            line.append("%s: 0=%.1f best=%.1f at %s; (+16..24,0)=%.1f/%.1f"%(k,100*out[k][(0,0)],100*out[k][best],best,100*out[k][(16,0)],100*out[k][(24,0)]))
        print(s,int(g)," | ".join(line))
