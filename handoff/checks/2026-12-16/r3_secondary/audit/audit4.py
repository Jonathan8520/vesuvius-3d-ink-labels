import json, numpy as np, tifffile
from scipy.stats import rankdata
S="/tmp/claude-0/s/464152736277/scratchpad"; OUT=f"{S}/audit_r3"
def auc(y,s):
    y=np.asarray(y,bool); n1=y.sum(); n0=(~y).sum()
    if n1==0 or n0==0: return float('nan')
    r=rankdata(s); return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
def bm(p):
    L=np.load(p)["logits"].astype(np.float32); return np.where(np.isfinite(L),L,-np.inf).max(0)
res={}
for s in ("0841","1447"):
    P=np.load(f"{S}/sec/pts_{s}_rc.npz"); lab=P["label"].astype(bool); grp=P["group"]; rc=P["rc"].astype(int); win=P["win"]
    keep=np.load(f"{OUT}/keep_{s}.npy"); dn=np.load(f"{OUT}/dist_{s}.npy")
    sc={"v8b":bm(f"{S}/k1b/train_1b/eval_secondary/{s}__v8b.npz"),"r3s":bm(f"{S}/k1b/train_1b/eval_secondary/{s}__r3s.npz"),
        "rv3":bm(f"{S}/k1b/train_1b/reader_v3_secondary/{s}__reader-v3.npz")}
    G=[int(g) for g in np.unique(grp)]
    bins=[(0,8),(8,16),(16,32),(32,64),(64,128),(128,1e9)]
    out={}
    for lo,hi in bins:
        row={}
        for k,v in sc.items():
            vals=[]
            for g in G:
                gm=keep&(grp==g); sel=gm&(lab|((dn>lo)&(dn<=hi)))
                vals.append(auc(lab[sel],v[sel]))
            row[k]=round(100*float(np.nanmean(vals)),1)
        row["n_neg"]=[int((keep&(grp==g)&~lab&(dn>lo)&(dn<=hi)).sum()) for g in G]
        out[f"{lo}-{hi}"]=row
    # per-direction shift at 32 and 128
    maps={g:tifffile.imread(f"{S}/sec/r3_{s}_g{g}.tif") for g in G}
    dirs={"+r":(1,0),"-r":(-1,0),"+c":(0,1),"-c":(0,-1)}
    sh={}
    for d in (32,128):
        for nm,(a,b) in dirs.items():
            vals=[]; cov=[]
            for g in G:
                r0,r1,c0,c1=(int(x) for x in win[g]); M=maps[g]; gm=keep&(grp==g)
                rr=rc[gm,0]-r0+a*d; cc=rc[gm,1]-c0+b*d
                ins=(rr>=0)&(rr<M.shape[0])&(cc>=0)&(cc<M.shape[1])
                vals.append(auc(lab[gm][ins],M[rr[ins],cc[ins]])); cov.append(round(float(ins.mean()),3))
            sh[f"{d}{nm}"]=(round(100*float(np.mean(vals)),1),[round(100*x,1) for x in vals],cov)
    # distinct values of rv3 per group (ties)
    nv={g:int(len(np.unique(sc["rv3"][keep&(grp==g)]))) for g in G}
    res[s]={"binned":out,"shift_dir":sh,"rv3_distinct_values":nv}
json.dump(res,open(f"{OUT}/localneg_audit/audit4.json","w"),indent=1)
for s in res:
    print(s)
    for k,v in res[s]["binned"].items(): print("  neg dist",k,v)
    for k,v in res[s]["shift_dir"].items(): print("  shift",k,v)
    print("  distinct",res[s]["rv3_distinct_values"])
