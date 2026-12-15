#!/usr/bin/env python3
"""
sym.py -- density bound for unit-distance-avoiding planar sets: window LP reduced by the symmetry group of the window.
Variables: X_O >= 0 (total probability of an orbit O of independent sets under the window's symmetry group), nu_t >= 0, rho_c free (3-point classes).
Rows (each summed over an orbit of points / pairs / triples):   sum X = 1;  sum_{v in Q} P(v) = |Q| p;  sum nu (+slack) = p;  f(1) = 0;
      sum_{pairs in Pi} P(a,b) = |Pi| f(d_Pi);   sum_{triples in T} P(a,b,c) = |T| rho_class(T).
Objective: max nu_0;  the density p is excluded if the LP is infeasible or max nu_0 < p^2.
"""
import sys, os, time, math, cmath, ctypes, itertools, numpy as np, scipy.sparse as sp, scipy.linalg as sla
from numpy.ctypeslib import ndpointer
from scipy.special import j0
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import lp3, ipm
from lp3 import TG
i64p=ndpointer(dtype=np.int64,flags="C_CONTIGUOUS"); i32p=ndpointer(dtype=np.int32,flags="C_CONTIGUOUS"); f64p=ndpointer(dtype=np.float64,flags="C_CONTIGUOUS"); f32p=ndpointer(dtype=np.float32,flags="C_CONTIGUOUS")
wl=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),"libwcols.so"))
wl.aggregate.restype=ctypes.c_longlong; wl.aggregate.argtypes=[ctypes.c_longlong,i64p,i32p,i64p,i32p,f32p]
wl.wcol_axpy.argtypes=[ctypes.c_int,ctypes.c_longlong,i64p,i32p,f32p,f64p,f64p]; wl.wcol_dot.argtypes=[ctypes.c_longlong,i64p,i32p,f32p,f64p,f64p]
wl.wform_M.argtypes=[ctypes.c_int,ctypes.c_longlong,i64p,i32p,f32p,f64p,f64p,i32p,ctypes.c_int]
u64p=ndpointer(dtype=np.uint64,flags="C_CONTIGUOUS")
wl.build_cols4.restype=ctypes.c_longlong; wl.build_cols4.argtypes=[ctypes.c_int,ctypes.c_int,u64p,ctypes.c_int,i32p,i32p,i32p,ctypes.c_void_p,i64p,i32p,ctypes.c_longlong]
class IPMW(ipm.IPM):
    def __init__(s,m,starts,idx,val,*a,**k):
        super().__init__(m,starts,idx,*a,**k); s.val=np.ascontiguousarray(val,dtype=np.float32)
    def Ax(s,xP,xG):
        out=np.zeros(s.m); out[s.rowsD]+=s.VD@xG[:s.nD]; np.add.at(out,s.rowS,s.valS*xG[s.nD:]); wl.wcol_axpy(s.m,s.nP,s.starts,s.idx,s.val,np.ascontiguousarray(xP),out); return out
    def ATy(s,y):
        oP=np.zeros(s.nP); wl.wcol_dot(s.nP,s.starts,s.idx,s.val,np.ascontiguousarray(y),oP); return oP,np.concatenate([s.VD.T@y[s.rowsD],s.valS*y[s.rowS]])
    def factor(s,dP,dG,reg):
        m=s.m
        def form():
            M=np.zeros((m,m)); wl.wform_M(m,s.nP,s.starts,s.idx,s.val,np.ascontiguousarray(dP),M,s.cut,ipm.NTHR)
            if s.nD: M[np.ix_(s.rowsD,s.rowsD)]+=(s.VD*dG[:s.nD])@s.VD.T
            return M
        M=form(); dg=M.diagonal().copy(); np.add.at(dg,s.rowS,s.valS**2*dG[s.nD:]); r=reg*max(1.0,float(dg.max()))
        while True:
            M[np.diag_indices(m)]=dg+r
            try: cf=ipm._chof(M,lower=False,overwrite_a=True,check_finite=False); break
            except sla.LinAlgError: r*=100.0; M=form()
        Y=None; SF=None
        if s.nF:
            Y=sla.cho_solve(cf,s.F.toarray(),check_finite=False); S=s.F.T@Y; S=0.5*(S+S.T); S[np.diag_indices(s.nF)]+=1e-14*max(1.0,float(np.abs(S).max())); SF=ipm._chof(S,lower=False,check_finite=False)
        return cf,Y,SF
def key(z): return (round(z.real*1e6),round(z.imag*1e6))
class SymWin:
    def __init__(s,C,tri=True,quad=False,allrows=False,log=print):
        t0=time.time(); C=np.array(C,dtype=complex); n=s.n=len(C); s.C=C; D=s.D=np.abs(C[:,None]-C[None,:]); idx={key(z):i for i,z in enumerate(C)}
        unit=np.abs(D-1)<1e-7
        # symmetry group: linear isometries (fixing the origin) that permute the window
        perms=set(); W6=cmath.exp(1j*math.pi/3)
        def perm_of(f):
            out=[]
            for z in C:
                k_=key(f(z))
                if k_ not in idx: return None
                out.append(idx[k_])
            return tuple(out) if len(set(out))==n else None
        nz=[i for i in range(n) if abs(C[i])>1e-9]; c1=C[nz[0]]
        for q in C:
            if abs(abs(q)-abs(c1))>1e-7: continue
            for f in (lambda z,u=q/c1: u*z, lambda z,u=q/c1.conjugate(): u*z.conjugate()):
                pm=perm_of(f)
                if pm is not None: perms.add(pm)
        G=s.G=np.array(sorted(perms),dtype=np.int64); ng=len(G)
        # orbits of points, non-unit pairs, triples without unit pairs
        def orbits(items,act):
            ids={}; reps=[]; size=[]
            for it in items:
                if it in ids: continue
                orb={act(it,g) for g in G}; oid=len(reps); reps.append(it); size.append(len(orb))
                for o in orb: ids[o]=oid
            return ids,reps,size
        pid,prep,psz=orbits([(i,) for i in range(n)],lambda it,g:(int(g[it[0]]),))
        pairs=[(i,j) for i in range(n) for j in range(i+1,n) if not unit[i,j]]
        qid,qrep,qsz=orbits(pairs,lambda it,g:tuple(sorted((int(g[it[0]]),int(g[it[1]])))))
        s.nQ=len(prep); s.rmass=1+s.nQ; s.runit=2+s.nQ; r0=3+s.nQ; s.npair=len(qrep); s.prow=np.arange(r0,r0+s.npair); s.pd=np.array([D[a,b] for a,b in qrep]); s.psz=np.array(qsz,dtype=float); s.qsz=np.array(psz,dtype=float)
        rpt=np.array([1+pid[(i,)] for i in range(n)],dtype=np.int32); rpair=-np.ones((n,n),dtype=np.int32)
        for (a,b),o in qid.items(): rpair[a,b]=rpair[b,a]=r0+o
        r=r0+s.npair; rtri=-np.ones((n,n,n),dtype=np.int32); Frows=[];Fcols=[];Fvals=[]; ncls=0; s.ntri=0
        if tri:
            tr=[t for t in itertools.combinations(range(n),3) if not (unit[t[0],t[1]] or unit[t[0],t[2]] or unit[t[1],t[2]])]
            tid,trep,tsz=orbits(tr,lambda it,g:tuple(sorted((int(g[it[0]]),int(g[it[1]]),int(g[it[2]])))))
            Dr=np.round(D,6); cls={}
            for o,(a,b,c) in enumerate(trep): cls.setdefault(tuple(sorted((Dr[a,b],Dr[a,c],Dr[b,c]))),[]).append(o)
            orow=-np.ones(len(trep),dtype=np.int64); s.trikeys=[]
            for k_,mem in cls.items():
                if len(mem)<2 and not allrows: continue
                for o in mem: orow[o]=r; Frows.append(r); Fcols.append(ncls); Fvals.append(-float(tsz[o])); s.trikeys.append((r,k_,float(tsz[o]))); r+=1
                ncls+=1
            for (a,b,c),o in tid.items():
                if orow[o]>=0: rtri[c,a,b]=orow[o]
            s.ntri=len(Frows)
        s.rquad=None; s.nquad=0; ncls3=ncls
        if quad:
            import itertools as it_
            qd=[t for t in it_.combinations(range(n),4) if not any(unit[a,b] for a,b in it_.combinations(t,2))]
            uid,urep,usz=orbits(qd,lambda it,g:tuple(sorted(int(g[v]) for v in it)))
            Dr=np.round(D,6); perms4=list(it_.permutations(range(4))); prs=[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]; cls={}
            for o,t in enumerate(urep):
                kk=min(tuple(Dr[t[pm[a]],t[pm[b]]] for a,b in prs) for pm in perms4); cls.setdefault(kk,[]).append(o)
            orow=-np.ones(len(urep),dtype=np.int64)
            for k_,mem in cls.items():
                if len(mem)<2: continue
                for o in mem: orow[o]=r; Frows.append(r); Fcols.append(ncls); Fvals.append(-float(usz[o])); r+=1; s.nquad+=1
                ncls+=1
            rq=-np.ones((n,n,n,n),dtype=np.int32)
            for t,o in uid.items():
                if orow[o]>=0: rq[t[0],t[1],t[2],t[3]]=orow[o]
            s.rquad=np.ascontiguousarray(rq.ravel())
        s.m=r; s.ncls=ncls; s.F=sp.csc_matrix((Fvals,(Frows,Fcols)),shape=(r,ncls)) if ncls else sp.csc_matrix((r,0))
        s.rpt=rpt; s.rpair=np.ascontiguousarray(rpair.ravel()); s.rtri=np.ascontiguousarray(rtri.ravel())
        s.rowsD=np.concatenate([[s.rmass,s.runit],s.prow]).astype(np.int64)
        log("window: %d points, %d unit pairs, symmetry group of order %d | rows %d (point orbits %d, pair orbits %d, triple orbits %d in %d classes, quadruple orbits %d in %d classes)  (%.0fs)"%(n,int(unit.sum()//2),ng,r,s.nQ,s.npair,s.ntri,ncls3,s.nquad,ncls-ncls3,time.time()-t0))
    def patterns(s,log=print,cap=40000000):
        t0=time.time(); W0=lp3.Win(list(s.C),99,tri=False,log=lambda *x:None); masks=W0.all_patterns(cap=cap); n=s.n; nb=(n+7)//8
        # canonical representatives under the group (byte-table bit permutations)
        tabs=[]
        for g in s.G:
            T=np.zeros((nb,256),dtype=np.uint64)
            for bp in range(nb):
                for v in range(256):
                    img=0
                    for bit in range(8):
                        if (v>>bit)&1 and bp*8+bit<n: img|=1<<int(g[bp*8+bit])
                    T[bp,v]=img
            tabs.append(T)
        reps=[]
        for c0 in range(0,len(masks),2000000):
            mk=masks[c0:c0+2000000]; by=[((mk>>np.uint64(8*bp))&np.uint64(255)).astype(np.intp) for bp in range(nb)]; can=mk.copy()
            for T in tabs:
                im=np.zeros(len(mk),dtype=np.uint64)
                for bp in range(nb): im|=T[bp][by[bp]]
                np.minimum(can,im,out=can)
            reps.append(np.unique(can))
        reps=np.unique(np.concatenate(reps)); s.npat=len(masks); log("   %d independent sets, %d orbits  (%.0fs)"%(len(masks),len(reps),time.time()-t0)); del masks
        # columns
        t0=time.time(); S=[np.zeros(1,dtype=np.int64)]; I=[]; V=[]; off=0; CH=20000
        for c0 in range(0,len(reps),CH):
            mk=np.ascontiguousarray(reps[c0:c0+CH]); k=len(mk); maxnz=int(k*(6000 if s.rquad is None else 40000))+1000; st=np.zeros(k+1,dtype=np.int64); ix=np.zeros(maxnz,dtype=np.int32)
            nz=wl.build_cols4(n,k,mk,0,s.rpt,s.rpair,s.rtri,None if s.rquad is None else s.rquad.ctypes.data_as(ctypes.c_void_p),st,ix,maxnz); assert nz>=0
            ix=np.ascontiguousarray(ix[:nz]); lp3.lib.sort_cols(k,st,ix); ns=np.zeros(k+1,dtype=np.int64); ni=np.zeros(nz,dtype=np.int32); nv=np.zeros(nz,dtype=np.float32)
            nz2=wl.aggregate(k,st,ix,ns,ni,nv); I.append(ni[:nz2].copy()); V.append(nv[:nz2].copy()); S.append(ns[1:]+off); off+=nz2
        s.starts=np.concatenate(S); s.idx=np.concatenate(I); s.val=np.concatenate(V); s.reps=reps
        log("   columns built: %d orbits, %d nonzeros  (%.0fs)"%(len(reps),len(s.idx),time.time()-t0)); return s
    def b(s,p):
        b=np.zeros(s.m); b[0]=1.0; b[1:1+s.nQ]=p*s.qsz; b[s.rmass]=p; return b
    def radius_block(s,ts):
        ts=np.asarray(ts,dtype=float); return np.vstack([np.ones(len(ts)),-j0(ts),-s.psz[:,None]*j0(np.outer(s.pd,ts))])
    def rc_radii(s,y,tg):
        return -y[s.rmass]+y[s.runit]*j0(tg)+j0(np.outer(tg,s.pd))@(y[s.prow]*s.psz)
    def solve(s,p,radii,Mbig=1.0,tol=1e-8,maxit=300):
        m=s.m; VD=s.radius_block(radii); cD=np.where(np.asarray(radii)==0.0,-1.0,0.0); rest=np.arange(3+s.nQ,m)
        art_rows=np.concatenate([[0],np.arange(1,1+s.nQ),np.arange(1,1+s.nQ),rest,rest]); art_vals=np.concatenate([[1.0],np.ones(s.nQ),-np.ones(s.nQ),np.ones(len(rest)),-np.ones(len(rest))])
        rowS=np.concatenate([[s.rmass],art_rows]); valS=np.concatenate([[1.0],art_vals]); cS=np.concatenate([[0.0],np.full(len(art_rows),Mbig)])
        S=IPMW(m,s.starts,s.idx,s.val,s.rowsD,VD,cD,rowS,valS,cS,s.F,s.b(p)); res=S.solve(tol=tol,maxit=maxit)
        xG=res["xG"]; nD=len(radii); nu=xG[:nD]; i0=int(np.argmin(np.abs(np.asarray(radii)))); res["nu0"]=float(nu[i0]); res["gap"]=res["nu0"]-p*p; res["art"]=float(xG[nD+1:].sum()); res["nu"]=nu; return res
    def run(s,p,log=print,passes=4):
        t0=time.time(); radii=list(getattr(s,"radii",[0.0]+[round(float(t),6) for t in np.arange(0.1,40.0+1e-9,0.1)]))
        for rr in range(passes):
            res=s.solve(p,radii); rc=s.rc_radii(res["y"],TG); cand=[i for i in range(len(TG)) if rc[i]<-1e-7 and (i==0 or rc[i]<=rc[i-1]) and (i==len(TG)-1 or rc[i]<=rc[i+1])]
            new=[round(float(TG[i]),6) for i in cand if round(float(TG[i]),6) not in radii]
            log("   p=%.5f pass %d: gap %+.6f, artificial %.1e (%s, %d it, %.0fs), min radius reduced cost %.1e, +%d radii"%(p,rr,res["gap"],res["art"],res["status"],res["iters"],res["time"],float(rc.min()),len(new)))
            if not new or float(rc.min())>-2e-6: break
            radii=radii+new
        s.radii=radii
        verdict="FEASIBLE (gap>=0)" if (res["art"]<1e-6 and res["gap"]>=0) else ("infeasible" if res["art"]>=1e-6 else "gap<0")
        log("RESULT p=%.5f: gap %+.6f, artificial %.1e -> %s  (%.0fs)"%(p,res["gap"],res["art"],verdict,time.time()-t0)); return res,verdict
def violation(W,p,radii,nu,rho,tol=1e-6):
    """how badly the window W is violated by a given spectral measure (radii,nu) and 3-point class values rho (dict key->value): minimal total artificial mass"""
    m=W.m; b=np.zeros(m); b[0]=1.0; b[1:1+W.nQ]=p*W.qsz; sup=np.nonzero(nu>1e-13)[0]; r_=np.asarray(radii)[sup]; f=j0(np.outer(W.pd,r_))@nu[sup]; b[W.prow]=W.psz*f
    Fr=[];Fc=[];Fv=[]; nf=0
    for (r,key_,size) in W.trikeys:
        if key_ in rho: b[r]=size*rho[key_]
        else: Fr.append(r); Fc.append(nf); Fv.append(-size); nf+=1          # unknown class: its own free variable per orbit (no information)
    F=sp.csc_matrix((Fv,(Fr,Fc)),shape=(m,nf)) if nf else sp.csc_matrix((m,0))
    rows=np.arange(m); rowS=np.concatenate([rows,rows]); valS=np.concatenate([np.ones(m),-np.ones(m)]); cS=np.ones(2*m)
    S=IPMW(m,W.starts,W.idx,W.val,np.zeros(0,dtype=np.int64),np.zeros((0,0)),np.zeros(0),rowS,valS,cS,F,b); res=S.solve(tol=tol,maxit=150)
    return float(res["xG"].sum())
class MultiWin:
    """several windows sharing the spectral measure nu and the 3-point class variables"""
    def __init__(s,wins,log=print):
        s.wins=wins; off=2; s.maps=[]; clskey={}; Fr=[];Fc=[];Fv=[]; pd=[]; psz=[]; prow=[]; S=[np.zeros(1,dtype=np.int64)]; I=[]; V=[]; nzoff=0; s.normrows=[]; s.ptrows=[]; s.ptsz=[]
        for W in wins:
            mp=-np.ones(W.m,dtype=np.int64); loc=np.array([r for r in range(W.m) if r not in (W.rmass,W.runit)]); mp[loc]=off+np.arange(len(loc)); mp[W.rmass]=0; mp[W.runit]=1; off+=len(loc); s.maps.append(mp)
            prow+=list(mp[W.prow]); pd+=list(W.pd); psz+=list(W.psz); s.normrows.append(int(mp[0])); s.ptrows+=list(mp[1:1+W.nQ]); s.ptsz+=list(W.qsz)
            for (r,key_,size) in getattr(W,"trikeys",[]):
                c=clskey.setdefault(key_,len(clskey)); Fr.append(int(mp[r])); Fc.append(c); Fv.append(-size)
            S.append(W.starts[1:]+nzoff); I.append(mp[W.idx].astype(np.int32)); V.append(W.val); nzoff+=len(W.idx)
        s.clskey=clskey; s.m=off; s.rmass=0; s.runit=1; s.prow=np.array(prow,dtype=np.int64); s.pd=np.array(pd); s.psz=np.array(psz); s.starts=np.concatenate(S); s.idx=np.concatenate(I); s.val=np.concatenate(V)
        s.F=sp.csc_matrix((Fv,(Fr,Fc)),shape=(s.m,len(clskey))) if clskey else sp.csc_matrix((s.m,0)); s.rowsD=np.concatenate([[0,1],s.prow]).astype(np.int64)
        log("multi-window LP: %d windows, %d rows, %d pattern orbits, %d nonzeros, %d shared 3-point classes"%(len(wins),s.m,len(s.starts)-1,len(s.idx),len(clskey)))
    def b(s,p):
        b=np.zeros(s.m); b[s.normrows]=1.0; b[s.ptrows]=p*np.array(s.ptsz); b[0]=p; return b
    def radius_block(s,ts):
        ts=np.asarray(ts,dtype=float); return np.vstack([np.ones(len(ts)),-j0(ts),-s.psz[:,None]*j0(np.outer(s.pd,ts))])
    def rc_radii(s,y,tg): return -y[0]+y[1]*j0(tg)+j0(np.outer(tg,s.pd))@(y[s.prow]*s.psz)
    def solve(s,p,radii,Mbig=1.0,tol=1e-8,maxit=300):
        m=s.m; VD=s.radius_block(radii); cD=np.where(np.asarray(radii)==0.0,-1.0,0.0); rest=np.arange(2,m)
        rowS=np.concatenate([[0],rest,rest]); valS=np.concatenate([[1.0],np.ones(len(rest)),-np.ones(len(rest))]); cS=np.concatenate([[0.0],np.full(2*len(rest),Mbig)])
        S=IPMW(m,s.starts,s.idx,s.val,s.rowsD,VD,cD,rowS,valS,cS,s.F,s.b(p)); res=S.solve(tol=tol,maxit=maxit)
        xG=res["xG"]; nD=len(radii); nu=xG[:nD]; i0=int(np.argmin(np.abs(np.asarray(radii)))); res["nu0"]=float(nu[i0]); res["gap"]=res["nu0"]-p*p; res["art"]=float(xG[nD+1:].sum()); res["nu"]=nu; return res
    run=SymWin.run
    def threshold(s,lo,hi,steps=8,log=print):
        quiet=lambda *x: None
        for it in range(steps):
            mid=(lo+hi)/2; t=time.time(); res,v=s.run(mid,log=quiet); log("   p=%.5f: gap %+.6f artificial %.1e -> %s (%.0fs)"%(mid,res["gap"],res["art"],v,time.time()-t))
            if v.startswith("FEAS"): lo=mid
            else: hi=mid
        return lo,hi
if __name__=="__main__":
    from dens import conf
    name=sys.argv[1]; ps=[float(v) for v in sys.argv[2].split(",")]; log=lambda *x: print(*x,flush=True)
    W=SymWin(conf(name),tri=True,log=log).patterns(log=log)
    for p in ps: W.run(p,log=log)
