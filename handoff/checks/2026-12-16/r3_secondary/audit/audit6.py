import numpy as np, tifffile
from scipy.stats import rankdata
S="/tmp/claude-0/s/464152736277/scratchpad"; OUT=f"{S}/audit_r3"
def auc(y,s):
    y=np.asarray(y,bool); n1=y.sum(); n0=(~y).sum(); r=rankdata(s); return float((r[y].sum()-n1*(n1+1)/2)/(n1*n0))
s="0841"
P=np.load(f"{S}/sec/pts_{s}_rc.npz"); lab=P["label"].astype(bool); grp=P["group"]; rc=P["rc"].astype(int); win=P["win"]
dn=np.load(f"{OUT}/dist_{s}.npy")
for g in (0,1,2):
    r0,r1,c0,c1=(int(x) for x in win[g]); M=tifffile.imread(f"{S}/sec/r3_{s}_g{g}.tif"); gm=grp==g
    y=lab[gm]; loc=y|(dn[gm]<=8)
    offs=list(range(-48,49,4)); A=np.zeros((len(offs),len(offs))); B=np.zeros_like(A)
    for i,a in enumerate(offs):
        for j,b in enumerate(offs):
            v=M[np.clip(rc[gm,0]-r0+a,0,M.shape[0]-1),np.clip(rc[gm,1]-c0+b,0,M.shape[1]-1)].astype(float)
            A[i,j]=auc(y,v); B[i,j]=auc(y[loc],v[loc])
    ia=np.unravel_index(A.argmax(),A.shape); ib=np.unravel_index(B.argmax(),B.shape)
    k0=offs.index(0)
    print(g,"auc0 %.1f max %.1f at"%(100*A[k0,k0],100*A.max()),(offs[ia[0]],offs[ia[1]]),"| local0 %.1f max %.1f at"%(100*B[k0,k0],100*B.max()),(offs[ib[0]],offs[ib[1]]))
    # row profile at col offset 0 and at best col
    print("   rows profile (col=0):"," ".join("%d:%.1f"%(o,100*A[i,k0]) for i,o in enumerate(offs) if o%8==0))
    print("   cols profile (row=0):"," ".join("%d:%.1f"%(o,100*A[k0,j]) for j,o in enumerate(offs) if o%8==0))
