import numpy as np, tifffile, json
from scipy.stats import rankdata
S="/tmp/claude-0/s/464152736277/scratchpad"; OUT=f"{S}/audit_r3"
def auc(y,s):
    y=np.asarray(y,bool); n1=y.sum(); n0=(~y).sum(); r=rankdata(s); return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
res={}
for s in ("0841","1447"):
    P=np.load(f"{S}/sec/pts_{s}_rc.npz"); lab=P["label"].astype(bool); grp=P["group"]; rc=P["rc"].astype(int); win=P["win"]
    keep=np.load(f"{OUT}/keep_{s}.npy"); dn=np.load(f"{OUT}/dist_{s}.npy"); Rl=8 if s=="0841" else 4
    for g in np.unique(grp):
        r0,r1,c0,c1=(int(x) for x in win[g]); M=tifffile.imread(f"{S}/sec/r3_{s}_g{g}.tif"); gm=keep&(grp==g)
        y=lab[gm]; loc=y|(dn[gm]<=Rl)
        offs=range(-16,17,2); A=np.zeros((len(offs),len(offs))); B=np.zeros_like(A)
        for i,a in enumerate(offs):
            for j,b in enumerate(offs):
                v=M[np.clip(rc[gm,0]-r0+a,0,M.shape[0]-1),np.clip(rc[gm,1]-c0+b,0,M.shape[1]-1)].astype(float)
                A[i,j]=auc(y,v); B[i,j]=auc(y[loc],v[loc])
        ia=np.unravel_index(A.argmax(),A.shape); ib=np.unravel_index(B.argmax(),B.shape)
        res[f"{s}_g{g}"]={"auc0":round(100*A[8,8],2),"argmax_full":[offs[ia[0]],offs[ia[1]]],"max_full":round(100*A.max(),2),
                          "auc0_local":round(100*B[8,8],2),"argmax_local":[offs[ib[0]],offs[ib[1]]],"max_local":round(100*B.max(),2)}
        print(s,g,res[f"{s}_g{g}"])
json.dump(res,open(f"{OUT}/localneg_audit/audit5.json","w"),indent=1)
