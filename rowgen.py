#!/usr/bin/env python3
"""rowgen.py NAME KBASE KTOP NADD ROUNDS -- window NAME with all congruence classes of order <= KBASE, plus the most violated classes of orders KBASE+1..KTOP (row generation)"""
import sys, time, pickle, collections, numpy as np
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from mw import *
import t_sym
log=lambda *x: print(*x,flush=True); quiet=lambda *x: None
name=sys.argv[1]; kbase=int(sys.argv[2]); ktop=int(sys.argv[3]); nadd=int(sys.argv[4]); rounds=int(sys.argv[5]); p0=float(sys.argv[6]) if len(sys.argv)>6 else 0.244
W=Win(t_sym.pts(name),kmax=ktop,log=log); extra=set()
cls=collections.defaultdict(list)
for o,k_ in W.okeys.items():
    if k_[0]>kbase: cls[k_].append(o)
cls={k_:v for k_,v in cls.items() if len(v)>=2}; log("classes of order %d..%d with at least two orbits: %d (%d orbits)"%(kbase+1,ktop,len(cls),sum(len(v) for v in cls.values())))
radii=None
for rd in range(rounds+1):
    M=Model([W],log=log,keep=lambda k_: k_[0]<=kbase or k_ in extra)
    if radii is not None: M.radii=radii
    p=M.bound(p0,log=quiet); radii=M.radii; p0=p; log("round %d: %d extra classes, %d rows -> BOUND %.6f   (%.0fs)"%(rd,len(extra),M.m,p,M.res["time"]))
    pickle.dump(dict(extra=extra,bound=p,radii=radii),open("rowgen_%s.pkl"%name,"wb"))
    if rd==rounds: break
    t=time.time(); P=M.orbit_probs(0,list(range(kbase+1,ktop+1))); sp=[]
    for k_,mem in cls.items():
        if k_ in extra: continue
        v=[P[o] for o in mem]; sp.append((max(v)-min(v),len(mem)-1,k_))
    sp.sort(reverse=True); tot=0; nsel=0
    for d,r,k_ in sp:
        if tot+r>nadd or d<1e-7: break
        extra.add(k_); tot+=r; nsel+=1
    log("   spreads: max %.2e, median %.2e; selected %d classes (%d rows), smallest selected spread %.2e, %d classes left  (%.0fs)"%(sp[0][0],sp[len(sp)//2][0],nsel,tot,sp[nsel-1][0] if nsel else 0,len(sp)-nsel,time.time()-t))
