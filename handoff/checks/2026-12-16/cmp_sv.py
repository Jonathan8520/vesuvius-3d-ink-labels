import numpy as np, json, sys
def load(z):
    m=json.load(open(f'{z}/0/.zarray')); S,h,w=m['shape']; a=np.zeros((S,h,w),np.uint8)
    for i in range(h//128):
        for j in range(w//128):
            a[:,i*128:(i+1)*128,j*128:(j+1)*128]=np.fromfile(f'{z}/0/0/{i}/{j}',np.uint8).reshape(S,128,128)
    return a
t=load(sys.argv[1]).astype(np.float32); o=load(sys.argv[2]).astype(np.float32); first=float(sys.argv[3])
c=lambda a,b: np.corrcoef(a[200:-200,200:-200].ravel(), b[200:-200,200:-200].ravel())[0,1]
for k in range(0,t.shape[0],3):
    cs=[c(t[k],o[j]) for j in range(o.shape[0])]
    j=int(np.argmax(cs)); print('team layer',k,'-> ours',j,'offset',first+j,'corr %.3f'%cs[j], 'mean abs diff %.2f'%np.abs(t[k,200:-200,200:-200]-o[j,200:-200,200:-200]).mean())
