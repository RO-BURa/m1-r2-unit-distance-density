#!/usr/bin/env python3
"""cert.py -- solve a multi-window model and write a certificate (JSON) for verify_m1.py"""
import sys, json, math, time, numpy as np
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from mw import *
import t_sym
W6=complex(0.5,math.sqrt(3)/2); E=complex(5/6,math.sqrt(11)/6); BAS=[1.0,W6,E,W6*E]
def module_coords(z):
    """integers (n1,n2,n3,n4) with z = n1 + n2 w + n3 e + n4 w e"""
    s3,s11,s33=math.sqrt(3),math.sqrt(11),math.sqrt(33)
    # real = a + d*sqrt33, imag = b*sqrt3 + c*sqrt11; solve by brute force over small integers via least squares + rounding
    A=np.array([[b.real for b in BAS],[b.imag for b in BAS]])
    best=None
    for n3 in range(-9,10):
        for n4 in range(-9,10):
            r=z-n3*E-n4*W6*E; n2=r.imag/(s3/2); n1=r.real-n2/2
            if abs(n2-round(n2))<1e-7 and abs(n1-round(n1))<1e-7: return [int(round(n1)),int(round(n2)),n3,n4]
    raise ValueError("point not in the module: %r"%z)
def canon_order(Z,D):
    """canonical form of the point set and the index order realising it"""
    k=len(Z); iu=np.triu_indices(k,1); dd=D[iu]; dm=dd.min(); best=None
    for a,b in zip(iu[0][dd<=dm+1e-7],iu[1][dd<=dm+1e-7]):
        for i,j in ((a,b),(b,a)):
            u=(Z[j]-Z[i]); u/=abs(u); Y0=(Z-Z[i])/u
            for Y in (Y0,np.conj(Y0)):
                t=sorted((int(round(y.real*1e5)),int(round(y.imag*1e5)),q) for q,y in enumerate(Y)); kk=tuple((a_,b_) for a_,b_,_ in t)
                if best is None or kk<best[0]: best=(kk,[q for _,_,q in t])
    return best
def extract(M,N=2**36,margin=2e-7):
    y=M.res["y"]; Y=np.array([int(round(float(v)*N)) for v in y],dtype=object); out=dict(scale=N,windows=[]); labels={}
    for w,W in enumerate(M.wins):
        rm1,c1,rm2,c2=M.rowmaps[w]; terms=[]; n=W.n
        for o in range(len(W.reps)):
            k=int(W.pc[o])
            if k==0 or (rm1[o]<0 and rm2[o]<0): continue
            ix=[i for i in range(n) if (int(W.reps[o])>>i)&1]
            if k<=2: g=int(Y[rm1[o]]); lab=-1; order=ix
            else:
                cf=M.Lg//int(round(W.osz[o])); assert cf*int(round(W.osz[o]))==M.Lg
                g=cf*((int(Y[rm1[o]]) if rm1[o]>=0 else 0)-(int(Y[rm2[o]]) if rm2[o]>=0 else 0))
                kk,od=canon_order(W.C[ix],W.D[np.ix_(ix,ix)]); assert (k,kk)==W.okeys[o]; lab=labels.setdefault((k,kk),len(labels)); order=[ix[q] for q in od]
            if g==0: continue
            seen=set()
            for gp in W.G:
                im=[int(gp[i]) for i in order]; fs=frozenset(im)
                if fs in seen: continue
                seen.add(fs); terms.append([im,g,lab])
            assert len(seen)==int(round(W.osz[o]))
        out["windows"].append(dict(points=[module_coords(z) for z in W.C0],terms=terms))
    # gamma: numerical minimum over t of the rounded kernel  h(t) - beta J0(t)  (fine scan + refinement), minus a small margin
    from scipy.special import j0 as J0
    from scipy.optimize import minimize_scalar
    Cd={}
    for w,W in enumerate(M.wins):
        rm1=M.rowmaps[w][0]
        for o in np.nonzero(W.pc==2)[0]:
            ix=[i for i in range(W.n) if (int(W.reps[o])>>i)&1]; d=round(float(W.D[ix[0],ix[1]]),9); Cd[d]=Cd.get(d,0)+int(Y[rm1[o]])*int(round(W.osz[o]))
    dd=np.array(sorted(Cd)); cc=np.array([Cd[d]/N for d in dd]); beta=int(-Y[2])/N
    ker=lambda t: float((cc*J0(dd*t)).sum()-beta*J0(t))
    tailc=float((np.abs(cc)/np.sqrt(dd)).sum()+abs(beta))*math.sqrt(2/math.pi); Tm=(tailc/abs(float(y[1])))**2*1.05+10
    best=(0.0,ker(0.0)); step=0.002
    for c0 in np.arange(0,Tm,2000.0):
        ts=np.arange(c0,min(Tm,c0+2000.0)+step,step); v=J0(np.outer(ts,dd))@cc-beta*J0(ts)
        for i in np.nonzero((v[1:-1]<=v[:-2])&(v[1:-1]<=v[2:])&(v[1:-1]<float(y[1])+1e-4))[0]+1:
            r=minimize_scalar(ker,bounds=(ts[i-1],ts[i+1]),method="bounded",options=dict(xatol=1e-11))
            if r.fun<best[1]: best=(float(r.x),float(r.fun))
    out["kernel_min"]=best; out["tail_T"]=Tm
    out["beta"]=int(-Y[2]); out["gamma"]=int(math.floor((min(best[1],float(y[1]))-margin)*N)); out["lp_bound"]=float(M.res["p"]); out["p0"]=float(M.p0)
    return out
if __name__=="__main__":
    log=lambda *x: print(*x,flush=True)
    spec=sys.argv[1]; outf=sys.argv[2]; p0=float(sys.argv[3]) if len(sys.argv)>3 else 0.246
    wins=[Win(t_sym.pts(sp_.split(":")[0]),kmax=(int(sp_.split(":")[1]) if ":" in sp_ else 10),log=log) for sp_ in spec.split(";")]
    M=Model(wins,log=log); M.bound(p0,log=log); c=extract(M); c["spec"]=spec
    json.dump(c,open(outf,"w")); log("certificate written to %s: %d windows, %s terms; LP bound %.7f; y0=%.6f y1=%.6f y2=%.6f"%(outf,len(c["windows"]),[len(w_["terms"]) for w_ in c["windows"]],c["lp_bound"],M.res["y"][0],M.res["y"][1],M.res["y"][2])); log("kernel minimum %.10f at t=%.6f (y1 = %.10f), scan up to T=%.0f"%(c["kernel_min"][1],c["kernel_min"][0],M.res["y"][1],c["tail_T"]))
