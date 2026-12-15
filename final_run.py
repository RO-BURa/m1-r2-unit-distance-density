#!/usr/bin/env python3
"""final_run.py OUT.json NADD [SPECS] -- multi-window model: X36 (mirror closure of Galan's X31; congruence classes of order <=4, plus the most violated classes of order 5),
   and the D6-symmetric windows m1_1_1.5 and o0,13,14,6,25 (orders <=5); all windows share the spectral measure and the congruence classes.
   Writes OUT_stage1.json (before the row generation) and OUT.json (after it)."""
import sys, os, time, pickle, collections, json, numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from mw import *
import t_sym, cert, sym
sym.IPMW.ncorr=4
log=lambda *x: print(*x,flush=True)
outf=sys.argv[1]; nadd=int(sys.argv[2]); specs=sys.argv[3].split(";") if len(sys.argv)>3 else ["x36","m1_1_1.5","o0,13,14,6,25"]; p0=float(sys.argv[4]) if len(sys.argv)>4 else 0.2433468
wins=[Win(t_sym.pts(sp_),kmax=5,log=log) for sp_ in specs]
where=collections.defaultdict(set)
for w,W in enumerate(wins):
    for o,k_ in W.okeys.items(): where[k_].add(w)
extra=set(); st="final_state.pkl"
keep=lambda k_: k_[0]<=4 or where[k_]!={0} or k_ in extra
M=Model(wins,log=log,keep=keep); M.stop_rc=2e-5; p=M.bound(p0,passes=3,outer=1,log=log); pickle.dump(dict(stage=1,bound=p,radii=M.radii),open(st,"wb"))
c=cert.extract(M); c["spec"]=";".join(specs)+" (stage 1)"; json.dump(c,open(outf.replace(".json","_stage1.json"),"w")); log("stage-1 certificate written: terms %s; LP bound %.7f; kernel minimum %.10f at t=%.5f"%([len(w_["terms"]) for w_ in c["windows"]],c["lp_bound"],c["kernel_min"][1],c["kernel_min"][0]))
if nadd<=0: sys.exit(0)
# order-5 classes with all members in window 0: select the most violated ones
t=time.time(); P=M.orbit_probs(0,[5]); cls=collections.defaultdict(list)
for o,k_ in wins[0].okeys.items():
    if k_[0]==5 and where[k_]=={0}: cls[k_].append(o)
sp=sorted(((max(P[o] for o in mem)-min(P[o] for o in mem),len(mem)-1,k_) for k_,mem in cls.items() if len(mem)>=2),reverse=True); tot=0
for d,r,k_ in sp:
    if tot+r>nadd: break
    extra.add(k_); tot+=r
log("order-5 classes inside window 1: %d with at least two orbits; max spread %.2e, median %.2e; selected %d classes (%d rows), smallest selected spread %.2e  (%.0fs)"%(len(sp),sp[0][0],sp[len(sp)//2][0],len(extra),tot,min(d for d,r,k_ in sp if k_ in extra),time.time()-t))
radii=M.radii; p1=p; del M
M=Model(wins,log=log,keep=keep); M.radii=radii; M.stop_rc=2e-5; p=M.bound(p1-0.0003,passes=3,outer=1,log=log); pickle.dump(dict(stage=2,bound=p,radii=M.radii,extra=extra),open(st,"wb"))
c=cert.extract(M); c["spec"]=";".join(specs)+" (stage 2: +%d rows of order 5)"%tot; json.dump(c,open(outf,"w")); log("certificate written to %s: terms %s; LP bound %.7f; kernel minimum %.10f at t=%.5f"%(outf,[len(w_["terms"]) for w_ in c["windows"]],c["lp_bound"],c["kernel_min"][1],c["kernel_min"][0]))
