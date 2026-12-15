import sys, time, math, cmath, numpy as np
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from sym import *
W6=cmath.exp(1j*math.pi/3)
def hexpatch(R): return [a+b*W6 for a in range(-R,R+1) for b in range(-R,R+1) if abs(a+b)<=R]
def modwin(A,B,r,cosang=5/6):
    e=cmath.exp(1j*math.acos(cosang)); out=[]
    for a in hexpatch(A):
        for b in hexpatch(B):
            z=a+b*e
            if abs(z)<=r+1e-9 and all(abs(z-w)>1e-7 for w in out): out.append(z)
    return out
if __name__=="__main__":
    log=lambda *x: print(*x,flush=True)
    if sys.argv[1]=="list":
        for A,B in ((1,1),(2,1),(2,2)):
            for r in (0.6,0.8,1.0,1.05,1.16,1.2,1.3,1.4,1.5,1.6):
                C=modwin(A,B,r); D=np.abs(np.array(C)[:,None]-np.array(C)[None,:]); E=int((np.abs(D-1)<1e-7).sum()//2); dmin=np.min(D[D>1e-9]) if len(C)>1 else 0
                print("A=%d B=%d r=%.2f: %3d points, %3d unit pairs (%.2f per point), min distance %.3f"%(A,B,r,len(C),E,2*E/max(1,len(C)),dmin))
    else:
        A,B=int(sys.argv[1]),int(sys.argv[2]); r=float(sys.argv[3]); lo,hi=float(sys.argv[4]),float(sys.argv[5]); steps=int(sys.argv[6]) if len(sys.argv)>6 else 6; quiet=lambda *x: None
        import os
        W=SymWin(modwin(A,B,r),tri=True,quad=bool(int(os.environ.get("QUAD","0"))),log=log).patterns(log=log)
        for it in range(steps):
            mid=(lo+hi)/2; t=time.time(); res,v=W.run(mid,log=quiet); log("p=%.5f: gap %+.6f artificial %.1e -> %s (%.0fs)"%(mid,res["gap"],res["art"],v,time.time()-t))
            if v.startswith("FEAS"): lo=mid
            else: hi=mid
        log("RESULT A=%d B=%d r=%.2f (%d points): feasible up to %.5f, excluded from %.5f"%(A,B,r,W.n,lo,hi))
