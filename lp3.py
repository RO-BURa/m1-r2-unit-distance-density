#!/usr/bin/env python3
"""
lp3.py -- "pairs + 3-point isometry classes" LP for Erdős #188 on a window, own interior point solver, optional column generation.
   python3 lp3.py k window p [--cg K] [--notri]
Rows: norm, P(a red)=p, mass, f(1)=0, pair rows, triple rows.  Columns: patterns, radii nu_t (t grid), a_inf, artificials (cost 1),
free rho_c.  Objective: min -nu_0.   gap = nu_0 - p^2.
Rigorous (up to the radius grid) bound from any dual vector y with F^T y = 0:
      LP value >= b^T y - max_S w_y(S) + p * min(min_t rc_t, rc_inf)        (w_y(S) = sum of duals over the rows of pattern S)
"""
import sys, os, time, math, ctypes, argparse
import numpy as np, scipy.sparse as sp
from numpy.ctypeslib import ndpointer
from scipy.special import j0
from ipm import IPM, lib as ilib
from win import window
u64p=ndpointer(dtype=np.uint64,flags="C_CONTIGUOUS"); i32p=ndpointer(dtype=np.int32,flags="C_CONTIGUOUS"); f64p=ndpointer(dtype=np.float64,flags="C_CONTIGUOUS"); i64p=ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
lib=ilib
lib.price.restype=ctypes.c_longlong
lib.price.argtypes=[ctypes.c_int,u64p,i32p,u64p,ctypes.c_double,f64p,f64p,f64p,ctypes.c_double,ctypes.c_int,u64p,f64p,ctypes.POINTER(ctypes.c_int)]
lib.build_cols.restype=ctypes.c_longlong
lib.build_cols.argtypes=[ctypes.c_int,ctypes.c_int,u64p,ctypes.c_int,i32p,i32p,i32p,i64p,i32p,ctypes.c_longlong]
def pkey(z): return (round(z.real*1e6),round(z.imag*1e6))
class Win:
    def __init__(self,C,k,tri=True,log=print):
        self.C=C; self.k=k; n=self.n=len(C); assert n<=64
        Z=np.array(C); D=self.D=np.abs(Z[:,None]-Z[None,:]); idx={pkey(z):i for i,z in enumerate(C)}
        unit=[(i,j) for i in range(n) for j in range(i+1,n) if abs(D[i,j]-1)<1e-7]; unitset=set(unit)
        aps=set()
        for i,j in unit:
            for a,b in ((i,j),(j,i)):
                u=Z[b]-Z[a]
                if pkey(Z[a]-u) in idx: continue
                run=[a]; z=Z[a]+u
                while pkey(z) in idx: run.append(idx[pkey(z)]); z=z+u
                for s in range(len(run)-k+1): aps.add(tuple(sorted(run[s:s+k])))
        self.naps=len(aps); adj=np.zeros(n,dtype=np.uint64)
        for i,j in unit: adj[i]|=np.uint64(1<<j); adj[j]|=np.uint64(1<<i)
        byl=[[] for _ in range(n)]
        for w in aps: byl[max(w)].append(sum(1<<x for x in w))
        self.adj=adj; self.nby=np.array([len(b) for b in byl],dtype=np.int32); self.byflat=np.array([m for b in byl for m in b]+[0],dtype=np.uint64)
        self.rnorm=0; self.rpt=np.arange(1,n+1,dtype=np.int32); self.rmass=n+1; self.runit=n+2; r=n+3
        rpair=-np.ones((n,n),dtype=np.int32); pairs=[]
        for a in range(n):
            for b in range(a+1,n):
                if (a,b) in unitset: continue
                rpair[a,b]=rpair[b,a]=r; pairs.append((a,b,r)); r+=1
        self.rpair=np.ascontiguousarray(rpair.ravel()); self.pairs=pairs
        rtri=-np.ones((n,n,n),dtype=np.int32); tris=[]; ncls=0
        if tri:
            Dr=np.round(D,6); classes={}
            for a in range(n):
                for b in range(a+1,n):
                    if (a,b) in unitset: continue
                    for c in range(b+1,n):
                        if (a,c) in unitset or (b,c) in unitset: continue
                        classes.setdefault(tuple(sorted((Dr[a,b],Dr[a,c],Dr[b,c]))),[]).append((a,b,c))
            for key,mem in classes.items():
                if len(mem)<2: continue
                for (a,b,c) in mem: rtri[c,a,b]=r; tris.append((a,b,c,r,ncls)); r+=1
                ncls+=1
        self.rtri=np.ascontiguousarray(rtri.ravel()); self.tris=tris; self.ncls=ncls; self.m=r
        self.pd=np.array([D[a,b] for a,b,_ in pairs]); self.prow=np.array([rr for _,_,rr in pairs],dtype=np.int64)
        self.dvals,self.dinv=np.unique(np.round(self.pd,9),return_inverse=True)
        self.tri_row=np.array([t[3] for t in tris],dtype=np.int64); self.tri_cls=np.array([t[4] for t in tris],dtype=np.int64)
        self.F=sp.csc_matrix((-np.ones(len(tris)),(self.tri_row,self.tri_cls)),shape=(r,ncls)) if ncls else sp.csc_matrix((r,0))
        # dense arrays used by the pricing routine
        self._pa=np.array([a for a,b,_ in pairs]); self._pb=np.array([b for a,b,_ in pairs])
        self._ta=np.array([t[0] for t in tris],dtype=np.int64); self._tb=np.array([t[1] for t in tris],dtype=np.int64); self._tc=np.array([t[2] for t in tris],dtype=np.int64)
        self.rowsD=np.concatenate([[self.rmass,self.runit],self.prow]).astype(np.int64)
        log("window: %d points, %d unit pairs, %d k-APs | rows %d (pairs %d, triples %d in %d classes)"%(n,len(unit),self.naps,r,len(pairs),len(tris),ncls))
    def b(self,p):
        b=np.zeros(self.m); b[0]=1.0; b[1:self.n+1]=p; b[self.rmass]=p; return b
    def radius_block(self,ts):
        ts=np.asarray(ts,dtype=float); return np.vstack([np.ones(len(ts)),-j0(ts),-j0(np.outer(self.pd,ts))])
    def pattern_cols(self,masks):
        masks=np.ascontiguousarray(masks,dtype=np.uint64); mm=len(masks); CH=20000; S=[np.zeros(1,dtype=np.int64)]; I=[]; off=0
        for c0 in range(0,mm,CH):
            mk=np.ascontiguousarray(masks[c0:c0+CH]); k=len(mk); maxnz=int(k*6000)+1000; st=np.zeros(k+1,dtype=np.int64); ix=np.zeros(maxnz,dtype=np.int32)
            nz=lib.build_cols(self.n,k,mk,self.rnorm,self.rpt,self.rpair,self.rtri,st,ix,maxnz); assert nz>=0
            I.append(ix[:nz].copy()); S.append(st[1:]+off); off+=nz
        starts=np.concatenate(S); idx=np.concatenate(I) if I else np.zeros(0,dtype=np.int32); lib.sort_cols(mm,starts,idx); return starts,idx
    def project(self,y):
        y=y.copy()
        if self.ncls:
            s=np.bincount(self.tri_cls,weights=y[self.tri_row],minlength=self.ncls); c=np.bincount(self.tri_cls,minlength=self.ncls); y[self.tri_row]-=(s/c)[self.tri_cls]
        return y
    def price(self,y,K,thr):
        n=self.n; upt=np.ascontiguousarray(y[1:n+1]); upair=np.zeros((n,n)); utri=np.zeros((n,n,n))
        upair[self._pa,self._pb]=y[self.prow]; upair[self._pb,self._pa]=y[self.prow]
        if len(self.tris): utri[self._tc,self._ta,self._tb]=y[self.tri_row]
        outm=np.zeros(4*K+16,dtype=np.uint64); outw=np.zeros(4*K+16); nout=ctypes.c_int(0)
        npat=lib.price(n,self.adj,self.nby,self.byflat,float(y[0]),upt,np.ascontiguousarray(upair.ravel()),np.ascontiguousarray(utri.ravel()),float(thr),int(K),outm,outw,ctypes.byref(nout))
        mm=nout.value; o=np.argsort(-outw[:mm]); return outm[:mm][o].copy(),outw[:mm][o].copy(),npat
    def rc_radii(self,y,tg):
        Y=np.bincount(self.dinv,weights=y[self.prow],minlength=len(self.dvals))
        return -y[self.rmass]+y[self.runit]*j0(tg)+j0(np.outer(tg,self.dvals))@Y
    def all_patterns(self,cap=4000000):
        m_,w_,npat=self.price(np.zeros(self.m),cap,-1.0); assert len(m_)==npat, "too many patterns (%d) for a direct solve"%npat
        return m_
TG=np.concatenate([np.arange(0.01,10.0,0.01),np.arange(10.0,60.0,0.02),np.arange(60.0,float(os.environ.get("TMAX","600"))+1e-9,0.05)])
def bound(W,p,y):
    """rigorous (on the radius grid TG) upper bound on the full LP gap from an arbitrary dual vector"""
    y=W.project(y); masks,w,npat=W.price(y,2000,-1e300); wmax=float(w[0]); rc=W.rc_radii(y,TG); rmin=min(float(rc.min()),float(-y[W.rmass]),float(-1.0-(-y[W.rmass]-y[W.runit]-y[W.prow].sum())) if False else float(rc.min()))
    rc0=-1.0-(y[W.rmass]-y[W.runit]-y[W.prow].sum())        # radius 0 column: cost -1, entries mass 1, unit -1, pairs -1
    rmin=min(float(rc.min()),float(-y[W.rmass]),float(rc0))
    lb=float(W.b(p)@y)-wmax+p*rmin
    return -lb-p*p,wmax,rmin,npat,masks,w
def solve(W,p,masks,radii,Mbig=1.0,tol=1e-8,log=None,maxit=200):
    m=W.m; starts,idx=W.pattern_cols(masks); VD=W.radius_block(radii); cD=np.where(np.asarray(radii)==0.0,-1.0,0.0)
    art_rows=np.concatenate([[0],np.arange(1,W.n+1),np.arange(1,W.n+1),np.arange(W.n+3,m),np.arange(W.n+3,m)])
    art_vals=np.concatenate([[1.0],np.ones(W.n),-np.ones(W.n),np.ones(m-W.n-3),-np.ones(m-W.n-3)])
    rowS=np.concatenate([[W.rmass],art_rows]); valS=np.concatenate([[1.0],art_vals]); cS=np.concatenate([[0.0],np.full(len(art_rows),Mbig)])
    S=IPM(m,starts,idx,W.rowsD,VD,cD,rowS,valS,cS,W.F,W.b(p),log=log); res=S.solve(tol=tol,maxit=maxit)
    xG=res["xG"]; nD=len(radii); nu=xG[:nD]; i0=int(np.argmin(np.abs(np.asarray(radii)))); res["nu0"]=float(nu[i0]); res["gap"]=res["nu0"]-p*p; res["art"]=float(xG[nD+1:].sum()); res["nu"]=nu
    return res
if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("k",type=int); ap.add_argument("window"); ap.add_argument("p"); ap.add_argument("--cg",type=int,default=0); ap.add_argument("--notri",action="store_true")
    ap.add_argument("--verbose",action="store_true"); ap.add_argument("--rounds",type=int,default=60); ap.add_argument("--tol",type=float,default=1e-8)
    a=ap.parse_args(); log=lambda s:print(s,flush=True)
    W=Win(window(a.window),a.k,tri=not a.notri,log=log); radii=[0.0]+[round(float(t),6) for t in np.arange(0.05,60.0+1e-9,0.05)]
    for p in [float(v) for v in a.p.split(",")]:
        t0=time.time()
        if a.cg==0:
            masks=W.all_patterns(); log("   %d patterns"%len(masks)); radii=[0.0]+[round(float(t),6) for t in np.arange(0.1,40.0+1e-9,0.1)]
            for rr in range(4):
                res=solve(W,p,masks,radii,log=log if a.verbose else None,tol=a.tol); ub,wmax,rmin,npat,_,_=bound(W,p,res["y"])
                rc=W.rc_radii(W.project(res["y"]),TG); cand=[i for i in range(len(TG)) if rc[i]<-1e-7 and (i==0 or rc[i]<=rc[i-1]) and (i==len(TG)-1 or rc[i]<=rc[i+1])]
                new=[round(float(TG[i]),6) for i in cand if round(float(TG[i]),6) not in radii]
                log("   pass %d: gap %+.6f (art %.1e, %s, %d it, %.0fs) | dual bound: gap <= %+.6f (max pattern %+.1e, min radius %+.1e) | +%d radii"%(rr,res["gap"],res["art"],res["status"],res["iters"],res["time"],ub,wmax,rmin,len(new)))
                if not new or ub-res["gap"]<3e-6: break
                radii=radii+new
            log("RESULT %s k=%d p=%.4f%s: gap %+.6f (artificial %.1e, %s, %d ipm iterations) | dual bound: gap <= %+.6f (max pattern %+.1e, min radius %+.1e) | %d patterns, %.0fs"%(a.window,a.k,p," (pairs only)" if a.notri else "",res["gap"],res["art"],res["status"],res["iters"],ub,wmax,rmin,npat,time.time()-t0))
        else:
            # column generation with interior point master problems
            masks,w,npat=W.price(np.zeros(W.m),a.cg,-1.0); best=float("inf"); allm=set(int(x) for x in masks)
            for rd in range(a.rounds):
                tolr=max(a.tol,1e-5*(0.3**rd)); res=solve(W,p,np.array(sorted(allm),dtype=np.uint64),radii,log=log if a.verbose else None,tol=tolr)
                ub,wmax,rmin,npat,nm,nw=bound(W,p,res["y"]); best=min(best,ub)
                # new columns: the K best patterns for the projected duals
                y=W.project(res["y"]); nm,nw,_=W.price(y,a.cg,max(1e-9,0.0)+float(y[0])*0.0+1e-9)
                new=[int(x) for x in nm if int(x) not in allm]; allm.update(new)
                log("round %2d: %7d patterns | master gap %+.6f art %.1e (%s, tol %.0e, %d it, %.0fs) | bound: gap <= %+.6f (best %+.6f; max pattern %+.2e, min radius %+.2e) | +%d patterns | %.0fs"%(
                    rd,len(allm)-len(new),res["gap"],res["art"],res["status"],tolr,res["iters"],res["time"],ub,best,wmax,rmin,len(new),time.time()-t0))
                if not new or (res["art"]<1e-7 and best-res["gap"]<2e-6 and tolr<=a.tol*1.01): break
            log("RESULT %s k=%d p=%.4f: gap %+.6f (artificial %.1e); bound on the full LP: gap <= %+.6f; %d admissible patterns, %d used; %.0fs"%(a.window,a.k,p,res["gap"],res["art"],best,npat,len(allm),time.time()-t0))
