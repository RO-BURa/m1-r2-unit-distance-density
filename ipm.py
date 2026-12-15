#!/usr/bin/env python3
"""
ipm.py -- Mehrotra predictor-corrector interior point method for LPs of the form
      min c^T x   s.t.   A x + F z = b,  x >= 0,  z free,
where A = [A_P  A_G]: A_P = many unit-entry columns (pattern columns, given as index lists), A_G = general sparse columns,
F = columns of the free variables.  Normal equations M = A D A^T are formed densely (m up to ~2e4) with a threaded C routine,
factorised by LAPACK; the free variables are handled by a Schur complement.
"""
import os, time, ctypes, math
import numpy as np, scipy.sparse as sp, scipy.linalg as sla
def _chof(a,**kw):
    c,low=sla.cho_factor(a,**kw); return (np.asfortranarray(c),low)
from numpy.ctypeslib import ndpointer
HERE=os.path.dirname(os.path.abspath(__file__))
lib=ctypes.CDLL(os.path.join(HERE,"libprice.so"))
i32p=ndpointer(dtype=np.int32,flags="C_CONTIGUOUS"); f64p=ndpointer(dtype=np.float64,flags="C_CONTIGUOUS"); i64p=ndpointer(dtype=np.int64,flags="C_CONTIGUOUS")
lib.sort_cols.argtypes=[ctypes.c_longlong,i64p,i32p]; lib.sort_cols.restype=None
lib.col_axpy.argtypes=[ctypes.c_int,ctypes.c_longlong,i64p,i32p,f64p,f64p]; lib.col_axpy.restype=None
lib.col_dot.argtypes=[ctypes.c_longlong,i64p,i32p,f64p,f64p]; lib.col_dot.restype=None
lib.form_M.argtypes=[ctypes.c_int,ctypes.c_longlong,i64p,i32p,f64p,f64p,i32p,ctypes.c_int]; lib.form_M.restype=None
lib.row_cost.argtypes=[ctypes.c_int,ctypes.c_longlong,i64p,i32p,f64p]; lib.row_cost.restype=None
NTHR=int(os.environ.get("OMP_NUM_THREADS",os.cpu_count() or 1))
class IPM:
    """general nonnegative columns = [dense block (rows rowsD, values VD: len(rowsD) x nD) | singleton columns (row rowS, value valS)]"""
    def __init__(self,m,starts,idx,rowsD,VD,cD,rowS,valS,cS,F,b,log=None,sign=None):
        self.sign=None if sign is None else np.ascontiguousarray(sign,dtype=float)      # optional sign (+1/-1) of each unit-entry column
        self.m=m; self.starts=np.ascontiguousarray(starts,dtype=np.int64); self.idx=np.ascontiguousarray(idx,dtype=np.int32); self.nP=len(starts)-1
        self.rowsD=np.asarray(rowsD,dtype=np.int64); self.VD=np.ascontiguousarray(VD,dtype=float); self.nD=self.VD.shape[1]
        self.rowS=np.asarray(rowS,dtype=np.int64); self.valS=np.asarray(valS,dtype=float); self.nS=len(self.rowS)
        self.cG=np.concatenate([np.asarray(cD,dtype=float),np.asarray(cS,dtype=float)]); self.nG=self.nD+self.nS
        self.F=sp.csc_matrix(F); self.nF=self.F.shape[1]; self.b=np.asarray(b,dtype=float); self.log=log
        cost=np.zeros(m); lib.row_cost(m,self.nP,self.starts,self.idx,cost); cs=np.cumsum(cost); tot=cs[-1] if cs[-1]>0 else 1.0
        self.cut=np.array([0]+[int(np.searchsorted(cs,tot*(t+1)/NTHR)) for t in range(NTHR-1)]+[m],dtype=np.int32)
        for t in range(1,NTHR+1): self.cut[t]=max(self.cut[t],self.cut[t-1])
        self.cut[NTHR]=m
    def Ax(self,xP,xG):
        out=np.zeros(self.m); out[self.rowsD]+=self.VD@xG[:self.nD]; np.add.at(out,self.rowS,self.valS*xG[self.nD:])
        lib.col_axpy(self.m,self.nP,self.starts,self.idx,np.ascontiguousarray(xP if self.sign is None else xP*self.sign),out); return out
    def ATy(self,y):
        oP=np.zeros(self.nP); lib.col_dot(self.nP,self.starts,self.idx,np.ascontiguousarray(y),oP)
        if self.sign is not None: oP*=self.sign
        return oP,np.concatenate([self.VD.T@y[self.rowsD],self.valS*y[self.rowS]])
    def factor(self,dP,dG,reg):
        m=self.m; M=np.zeros((m,m)); lib.form_M(m,self.nP,self.starts,self.idx,np.ascontiguousarray(dP),M,self.cut,NTHR)
        if self.nD: M[np.ix_(self.rowsD,self.rowsD)]+=(self.VD*dG[:self.nD])@self.VD.T
        dg=M.diagonal().copy(); np.add.at(dg,self.rowS,self.valS**2*dG[self.nD:]); r=reg*max(1.0,float(dg.max()))
        while True:
            M[np.diag_indices(m)]=dg+r
            try: cf=_chof(M,lower=False,overwrite_a=True,check_finite=False); break
            except sla.LinAlgError:
                r*=100.0; M=np.zeros((m,m)); lib.form_M(m,self.nP,self.starts,self.idx,np.ascontiguousarray(dP),M,self.cut,NTHR)
                if self.nD: M[np.ix_(self.rowsD,self.rowsD)]+=(self.VD*dG[:self.nD])@self.VD.T
        Y=None; SF=None
        if self.nF:
            Y=sla.cho_solve(cf,self.F.toarray(),check_finite=False); S=self.F.T@Y; S=0.5*(S+S.T); S[np.diag_indices(self.nF)]+=1e-14*max(1.0,float(np.abs(S).max()))
            SF=_chof(S,lower=False,check_finite=False)
        return cf,Y,SF
    def kkt_solve(self,fac,h,rf):
        cf,Y,SF=fac; u=sla.cho_solve(cf,h,check_finite=False)
        if self.nF:
            dz=sla.cho_solve(SF,self.F.T@u-rf,check_finite=False); dy=u-Y@dz; return dy,dz
        return u,np.zeros(0)
    ncorr=0; nrefine=2
    def solve(self,cP=None,tol=1e-8,maxit=200,reg=1e-13,x0=None,tolp=1e-6):
        m=self.m; nP=self.nP; nG=self.nG; b=self.b; cP=np.zeros(nP) if cP is None else cP; cG=self.cG; t0=time.time()
        n=nP+nG; nb=1.0+np.linalg.norm(b); nc=1.0+math.sqrt(float(cP@cP+cG@cG))
        # starting point
        fac=self.factor(np.ones(nP),np.ones(nG),reg)
        lam,z=self.kkt_solve(fac,b,np.zeros(self.nF)); xP,xG=self.ATy(lam)
        y,_=self.kkt_solve(fac,self.Ax(cP,cG),np.zeros(self.nF)); aP,aG=self.ATy(y); sP=cP-aP; sG=cG-aG
        dx=max(-1.5*min(xP.min() if nP else 0,xG.min()),0.0); ds=max(-1.5*min(sP.min() if nP else 0,sG.min()),0.0)
        xP=xP+dx; xG=xG+dx; sP=sP+ds; sG=sG+ds
        xs=float(xP@sP+xG@sG); sx=float(xP.sum()+xG.sum()); ss=float(sP.sum()+sG.sum())
        dx=0.5*xs/max(ss,1e-300); ds=0.5*xs/max(sx,1e-300); xP+=dx; xG+=dx; sP+=ds; sG+=ds
        xP=np.maximum(xP,1e-8); xG=np.maximum(xG,1e-8); sP=np.maximum(sP,1e-8); sG=np.maximum(sG,1e-8)
        status="maxit"; mu0=float(xP@sP+xG@sG)/n; best_ep=float("inf")
        for it in range(maxit):
            rp=b-self.Ax(xP,xG)-(self.F@z if self.nF else 0.0); aP,aG=self.ATy(y); rdP=cP-aP-sP; rdG=cG-aG-sG; rf=-(self.F.T@y) if self.nF else np.zeros(0)
            mu=float(xP@sP+xG@sG)/n; pobj=float(cP@xP+cG@xG); dobj=float(b@y)
            ep=np.linalg.norm(rp)/nb; ed=math.sqrt(float(rdP@rdP+rdG@rdG)+float(rf@rf))/nc; eg=abs(pobj-dobj)/(1.0+abs(pobj))
            if self.log: self.log("     ipm %3d: pobj %+.8f dobj %+.8f | pinf %.1e dinf %.1e gap %.1e mu %.1e | ap %.2f ad %.2f sig %.1e | %.0fs"%(it,pobj,dobj,ep,ed,eg,mu,getattr(self,"_ap",0),getattr(self,"_ad",0),getattr(self,"_sig",0),time.time()-t0))
            if ep<max(tol,tolp) and ed<tol and eg<tol: status="optimal"; break
            if mu<1e-13*mu0 or (it>5 and ep>1e3*best_ep and eg<1e-6): status="stalled"; break
            best_ep=min(best_ep,ep)
            dP=xP/sP; dG=xG/sG; fac=self.factor(dP,dG,reg)
            def solve_kkt(h,rf_):
                dy,dz=self.kkt_solve(fac,h,rf_); nh=np.linalg.norm(h)+np.linalg.norm(rf_)+1e-300; last=np.inf
                for _ in range(self.nrefine):
                    aP_,aG_=self.ATy(dy); r1=h-self.Ax(dP*aP_,dG*aG_); r2=rf_.copy()
                    if self.nF: r1-=self.F@dz; r2-=self.F.T@dy
                    rn=(np.linalg.norm(r1)+np.linalg.norm(r2))/nh
                    if rn<1e-12 or rn>=last: break
                    last=rn; ddy,ddz=self.kkt_solve(fac,r1,r2); dy=dy+ddy; dz=dz+ddz
                return dy,dz
            def direction(rcP,rcG,res=True):
                if res: tP=rcP/sP-dP*rdP; tG=rcG/sG-dG*rdG; h=rp-self.Ax(tP,tG); rf_=rf
                else: tP=rcP/sP; tG=rcG/sG; h=-self.Ax(tP,tG); rf_=np.zeros(self.nF)
                dy,dz=solve_kkt(h,rf_); aP_,aG_=self.ATy(dy)
                if res: dsP=rdP-aP_; dsG=rdG-aG_
                else: dsP=-aP_; dsG=-aG_
                dxP=tP+dP*aP_; dxG=tG+dG*aG_
                return [dxP,dxG,dy,dz,dsP,dsG]
            def maxstep(v,dv):
                k=dv<0
                return float((-v[k]/dv[k]).min()) if k.any() else float("inf")
            def steps(D): return min(1.0,0.995*min(maxstep(xP,D[0]),maxstep(xG,D[1]))),min(1.0,0.995*min(maxstep(sP,D[4]),maxstep(sG,D[5])))
            D=direction(-xP*sP,-xG*sG); ap,ad=steps(D)
            mua=float((xP+ap*D[0])@(sP+ad*D[4])+(xG+ap*D[1])@(sG+ad*D[5]))/n; sig=(mua/mu)**3
            D=direction(sig*mu-xP*sP-D[0]*D[4],sig*mu-xG*sG-D[1]*D[5]); ap,ad=steps(D)
            # Gondzio multiple centrality correctors
            mut=max(sig*mu,1e-300)
            for kc in range(self.ncorr):
                if ap>0.9 and ad>0.9: break
                tp=min(1.0,ap+0.2); td=min(1.0,ad+0.2)
                vP=(xP+tp*D[0])*(sP+td*D[4]); vG=(xG+tp*D[1])*(sG+td*D[5])
                kP=np.clip(vP,0.1*mut,10.0*mut)-vP; kG=np.clip(vG,0.1*mut,10.0*mut)-vG
                np.maximum(kP,-10.0*mut,out=kP); np.maximum(kG,-10.0*mut,out=kG)
                Dc=direction(kP,kG,res=False); Dn=[a_+b_ for a_,b_ in zip(D,Dc)]; apn,adn=steps(Dn)
                if apn>=ap+0.01 or adn>=ad+0.01:
                    if apn<ap-1e-3 or adn<ad-1e-3: break
                    D=Dn; ap,ad=apn,adn
                else: break
            dxP,dxG,dy,dz,dsP,dsG=D
            if getattr(self,"info",None) is not None and it%5==0:
                def blk(v,dv,nm):
                    k=dv<0
                    if not k.any(): return nm+":-"
                    r=np.where(k,-v/np.where(k,dv,-1.0),np.inf); j=int(np.argmin(r)); return "%s:%d(%.2f; v=%.1e)"%(nm,j,r[j],v[j])
                self.log("        blocking: "+blk(xP,dxP,"xP")+" "+blk(xG,dxG,"xG")+" | "+blk(sP,dsP,"sP")+" "+blk(sG,dsG,"sG")+"  [nSA %d, radii %d]"%(self.info["nSA"],self.info["nrad"]))
            self._ap=ap; self._ad=ad; self._sig=sig
            xP=xP+ap*dxP; xG=xG+ap*dxG; z=z+ap*dz; y=y+ad*dy; sP=sP+ad*dsP; sG=sG+ad*dsG
        return dict(status=status,xP=xP,xG=xG,z=z,y=y,sP=sP,sG=sG,pobj=pobj,dobj=dobj,iters=it,time=time.time()-t0)
