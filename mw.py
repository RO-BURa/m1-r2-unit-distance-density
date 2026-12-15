#!/usr/bin/env python3
"""
mw.py -- upper bound for the density of unit-distance-avoiding planar sets: multi-window pattern LP with congruence constraints of all orders.
  One LP whose optimal value is the bound (for any p0 the value is a valid bound; p0 is iterated to the fixed point):
     max p   s.t.  per window w:  X^w >= 0 on orbits of independent sets,  sum X^w = 1,
                   per point orbit Q:   sum_{v in Q} P_w(v in A) = |Q| p
                   per pair orbit:      sum P_w(a,b in A) = |orbit| f(d),   f(d) = sum_t nu_t J0(t d),  nu >= 0,  sum_t nu_t <= p,  f(1) = 0
                   congruent independent k-subsets (k>=3), in the same or in different windows, have the same probability (chain of equalities)
                   nu_0 >= 2 p0 p - p0^2      (tangent of nu_0 = p^2)
"""
import sys, os, time, math, itertools, collections, numpy as np, scipy.sparse as sp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sym import IPMW, j0, TG
from cwin import CWin
class Win(CWin):
    def incidence(s):
        """(col, orbit, count): number of subsets T of the representative of pattern orbit col that lie in the orbit `orbit` (1<=|T|<=kmax)"""
        if hasattr(s,"inc"): return s.inc
        n=s.n; reps=s.reps; pc=s.pc; NO=len(reps); keys=[]; cnts=[]
        for sz in range(1,int(pc.max())+1):
            cols=np.nonzero(pc==sz)[0]
            if not len(cols): continue
            bits=np.array([[i for i in range(n) if (int(reps[c])>>i)&1] for c in cols],dtype=np.uint64)
            for k in range(1,min(sz,s.kmax)+1):
                comb=np.array(list(itertools.combinations(range(sz),k)),dtype=np.intp); CH=max(1,3000000//len(comb))
                for c0 in range(0,len(cols),CH):
                    b_=bits[c0:c0+CH]; mk=np.zeros((len(b_),len(comb)),dtype=np.uint64)
                    for j in range(k): mk|=(np.uint64(1)<<b_[:,comb[:,j]])
                    can=s.canon_masks(mk.ravel()); pos=np.searchsorted(reps,can); cc=np.repeat(cols[c0:c0+CH],len(comb))
                    kk,ct=np.unique(cc*NO+pos,return_counts=True); keys.append(kk); cnts.append(ct)
        kk=np.concatenate(keys); ct=np.concatenate(cnts); order=np.argsort(kk,kind="stable"); kk=kk[order]; ct=ct[order]
        s.inc=(kk//NO,kk%NO,ct.astype(np.float64)); return s.inc
class Model:
    def __init__(s,wins,log=print,Mbig=10.0,keep=None):
        t0=time.time(); s.wins=wins; s.Mbig=Mbig; s.log=log; Lg=1; s.keep=keep
        for W in wins: Lg=Lg*len(W.G)//math.gcd(Lg,len(W.G))
        # global congruence classes
        cls=collections.defaultdict(list)
        for w,W in enumerate(wins):
            for o,k_ in W.okeys.items(): cls[k_].append((w,o))
        r=3; s.norm=[]; rowmaps=s.rowmaps=[]; prow=[];pd=[];psz=[]; ptrow=[];ptsz=[]; coef=[]
        for w,W in enumerate(wins):
            NO=len(W.reps); rm1=-np.ones(NO,dtype=np.int64); rm2=-np.ones(NO,dtype=np.int64); c1=np.zeros(NO); c2=np.zeros(NO)
            s.norm.append(r); r+=1
            o1=np.nonzero(W.pc==1)[0]; rm1[o1]=r+np.arange(len(o1)); c1[o1]=1.0; ptrow+=list(rm1[o1]); ptsz+=list(W.osz[o1]); r+=len(o1)
            o2=np.nonzero(W.pc==2)[0]; rm1[o2]=r+np.arange(len(o2)); c1[o2]=1.0; prow+=list(rm1[o2]); psz+=list(W.osz[o2]); r+=len(o2)
            for o in o2:
                ix=[i for i in range(W.n) if (int(W.reps[o])>>i)&1]; pd.append(W.D[ix[0],ix[1]])
            rowmaps.append([rm1,c1,rm2,c2])
        s.nclass=0; s.nchain=0; s.chain=[]; s.Lg=Lg
        for k_,mem in cls.items():
            if len(mem)<2 or (keep is not None and not keep(k_)): continue
            s.nclass+=1
            for i,(w,o) in enumerate(mem):
                W=wins[w]; rm1,c1,rm2,c2=rowmaps[w]; cf=Lg/W.osz[o]          # Lg * P(T subset A) for one member T of the orbit
                if i<len(mem)-1: rm1[o]=r+i; c1[o]=cf
                if i>0: rm2[o]=r+i-1; c2[o]=-cf
            s.chain.append((r,k_,mem)); r+=len(mem)-1; s.nchain+=len(mem)-1
        s.m=m=r; s.prow=np.array(prow,dtype=np.int64); s.pd=np.array(pd); s.psz=np.array(psz,dtype=float); s.ptrow=np.array(ptrow,dtype=np.int64); s.ptsz=np.array(ptsz,dtype=float)
        # pattern columns (memory-lean: built per size group in chunks; the columns of a window are ordered by the size of the set)
        S=[np.zeros(1,dtype=np.int64)]; I=[]; V=[]; nzoff=0; s.colwin=[]; s.colorder=[]
        for w,W in enumerate(wins):
            rm1,c1,rm2,c2=rowmaps[w]; n=W.n; reps=W.reps; pc=W.pc; NC=len(reps); order=[]
            for sz in range(0,int(pc.max())+1):
                cols=np.nonzero(pc==sz)[0]
                if not len(cols): continue
                order.append(cols)
                if sz==0:
                    S.append(np.array([nzoff+1],dtype=np.int64)); I.append(np.array([s.norm[w]],dtype=np.int32)); V.append(np.ones(1,dtype=np.float32)); nzoff+=1; continue
                bits=np.array([[i for i in range(n) if (int(reps[c])>>i)&1] for c in cols],dtype=np.uint64)
                combs=[np.array(list(itertools.combinations(range(sz),k)),dtype=np.intp) for k in range(1,min(sz,W.kmax)+1)]
                per=sum(len(c_) for c_ in combs); CH=max(1,2000000//per)
                for c0 in range(0,len(cols),CH):
                    b_=bits[c0:c0+CH]; nb_=len(b_); kk=[np.arange(nb_,dtype=np.int64)*m+s.norm[w]]; vv=[np.ones(nb_)]
                    for comb in combs:
                        mk=np.zeros((nb_,len(comb)),dtype=np.uint64)
                        for j in range(comb.shape[1]): mk|=(np.uint64(1)<<b_[:,comb[:,j]])
                        pos=np.searchsorted(reps,W.canon_masks(mk.ravel())); cc=np.repeat(np.arange(nb_,dtype=np.int64),len(comb)); del mk
                        a_=rm1[pos]>=0; kk.append(cc[a_]*m+rm1[pos[a_]]); vv.append(c1[pos[a_]])
                        a_=rm2[pos]>=0; kk.append(cc[a_]*m+rm2[pos[a_]]); vv.append(c2[pos[a_]])
                    kk=np.concatenate(kk); vv=np.concatenate(vv); od=np.argsort(kk,kind="stable"); kk=kk[od]; vv=vv[od]
                    uk,st=np.unique(kk,return_index=True); val=np.add.reduceat(vv,st); nzm=val!=0; uk=uk[nzm]; val=val[nzm]
                    st_=np.zeros(nb_+1,dtype=np.int64); np.add.at(st_,uk//m+1,1); st_=np.cumsum(st_)
                    S.append(st_[1:]+nzoff); I.append((uk%m).astype(np.int32)); V.append(val.astype(np.float32)); nzoff+=len(uk)
            s.colwin.append(NC); s.colorder.append(np.concatenate(order))
        s.starts=np.concatenate(S); s.idx=np.ascontiguousarray(np.concatenate(I)); s.val=np.ascontiguousarray(np.concatenate(V)); del S,I,V
        s.rowsD=np.concatenate([[0,1,2],s.ptrow,s.prow]).astype(np.int64); s.radii=[0.0]+[round(float(t),6) for t in np.arange(0.1,40.0+1e-9,0.1)]
        s.warmfile=os.path.join(os.path.dirname(os.path.abspath(__file__)),"radii_warm.npy")
        if os.path.exists(s.warmfile):
            try: s.radii=sorted(set(s.radii)|set(float(t) for t in np.load(s.warmfile)))
            except Exception: pass
        log("model: %d windows, %d rows (%d point-orbit, %d pair-orbit, %d chain rows from %d shared classes), %d columns, %d nonzeros  (%.0fs)"%(len(wins),m,len(ptrow),len(prow),s.nchain,s.nclass,len(s.starts)-1,len(s.idx),time.time()-t0))
    def solve(s,p0,radii,tol=1e-6,maxit=300):
        m=s.m; ts=np.asarray(radii,dtype=float); nD=1+len(ts); npt=len(s.ptrow); VD=np.zeros((len(s.rowsD),nD))
        VD[0,0]=-2*p0; VD[1,0]=-1.0; VD[3:3+npt,0]=-s.ptsz                                   # the density p
        VD[0,1:]=(ts==0.0); VD[1,1:]=1.0; VD[2,1:]=-j0(ts); VD[3+npt:,1:]=-s.psz[:,None]*j0(np.outer(s.pd,ts))
        cD=np.zeros(nD); cD[0]=-1.0; rest=np.arange(3,m)
        rowS=np.concatenate([[1,0],rest,rest]); valS=np.concatenate([[1.0,-1.0],np.ones(len(rest)),-np.ones(len(rest))]); cS=np.concatenate([[0.0,getattr(s,"tan_cost",0.0)],np.full(2*len(rest),s.Mbig)])
        b=np.zeros(m); b[0]=-p0*p0; b[s.norm]=1.0
        S=IPMW(m,s.starts,s.idx,s.val,s.rowsD,VD,cD,rowS,valS,cS,sp.csc_matrix((m,0)),b); res=S.solve(tol=tol,maxit=maxit)
        xG=res["xG"]; res["p"]=float(xG[0]); res["nu"]=xG[1:nD]; res["nu0"]=float(xG[1+int(np.argmin(np.abs(ts)))]); res["tan_slack"]=float(xG[nD+1]); res["art"]=float(xG[nD+2:].sum()); res["bound"]=-res["dobj"]; return res
    def rc_radii(s,y,tg): return -y[1]+y[2]*j0(tg)+j0(np.outer(tg,s.pd))@(y[s.prow]*s.psz)
    def orbit_probs(s,w,sizes):
        """P(T subset A') for one member T of every orbit of window w with size in `sizes`, under the current primal solution (dict orbit -> probability)"""
        W=s.wins[w]; n=W.n; reps=W.reps; pc=W.pc; off=sum(s.colwin[:w]); X=np.zeros(len(reps)); X[s.colorder[w]]=s.res["xP"][off:off+len(reps)]
        acc=np.zeros(len(reps)); want=np.isin(pc,list(sizes))
        for sz in range(min(sizes),int(pc.max())+1):
            cols=np.nonzero(pc==sz)[0]
            if not len(cols): continue
            bits=np.array([[i for i in range(n) if (int(reps[c])>>i)&1] for c in cols],dtype=np.uint64)
            for k in sizes:
                if k>sz: continue
                comb=np.array(list(itertools.combinations(range(sz),k)),dtype=np.intp); CH=max(1,2000000//len(comb))
                for c0 in range(0,len(cols),CH):
                    b_=bits[c0:c0+CH]; mk=np.zeros((len(b_),len(comb)),dtype=np.uint64)
                    for j in range(k): mk|=(np.uint64(1)<<b_[:,comb[:,j]])
                    pos=np.searchsorted(reps,W.canon_masks(mk.ravel())); acc+=np.bincount(pos,weights=np.repeat(X[cols[c0:c0+CH]],len(comb)),minlength=len(reps))
        return {int(o):acc[o]/W.osz[o] for o in np.nonzero(want)[0]}
    def rc_one(s,y,t): return float(-y[1]+y[2]*j0(t)+(j0(t*s.pd)*(y[s.prow]*s.psz)).sum())
    Tmax=1500.0
    def price(s,y,tol=1e-7):
        """new radii: continuous local minima of the reduced cost (scan with step 0.02 up to Tmax + bounded refinement of every near-active local minimum)"""
        from scipy.optimize import minimize_scalar
        new=[]; worst=0.0; have=np.array(sorted(s.radii)); w_=y[s.prow]*s.psz
        for c0 in np.arange(0.0,s.Tmax,250.0):
            tg=np.arange(c0,c0+250.0+0.03,0.02); tg=tg[tg>0]; rc=-y[1]+y[2]*j0(tg)+j0(np.outer(tg,s.pd))@w_
            for i in np.nonzero((rc[1:-1]<=rc[:-2])&(rc[1:-1]<=rc[2:])&(rc[1:-1]<5e-4))[0]+1:
                r=minimize_scalar(lambda t: s.rc_one(y,t),bounds=(float(tg[i-1]),float(tg[i+1])),method="bounded",options=dict(xatol=1e-10)); t=float(r.x); v=float(r.fun)
                if v<worst: worst=v
                if v<-tol and np.abs(have-t).min()>1e-9: new.append(t)
        return new,worst
    def bound(s,p0=0.25,passes=8,outer=4,log=None):
        log=log or s.log; t0=time.time()
        for oi in range(outer):
            for rr in range(passes):
                res=s.solve(p0,s.radii); new,worst=s.price(res["y"])
                log("   p0=%.6f pass %d: p = %.7f (dual %.7f), artificial %.1e (%s, %d it, %.0fs), min radius reduced cost %.1e, +%d radii"%(p0,rr,res["p"],res["bound"],res["art"],res["status"],res["iters"],res["time"],worst,len(new)))
                try: np.save(s.warmfile,np.array([t for t,v in zip(s.radii,res["nu"]) if v>1e-9 and t>0]+list(new)))
                except Exception: pass
                if not new or worst>-getattr(s,"stop_rc",3e-6): break
                s.radii=s.radii+new
            if abs(res["p"]-p0)<2e-6: break
            p0=res["p"]
        try: np.save(s.warmfile,np.array([t for t,v in zip(s.radii,res["nu"]) if v>1e-9 and t>0]))
        except Exception: pass
        s.res=res; s.p0=p0; log("BOUND %.6f  (p0=%.6f, artificial %.1e, %d radii, %.0fs)"%(res["p"],p0,res["art"],len(s.radii),time.time()-t0)); return res["p"]
if __name__=="__main__":
    import x23
    log=lambda *x: print(*x,flush=True); quiet=lambda *x: None
    for kmax in [int(v) for v in sys.argv[1].split(",")]:
        W=Win(x23.points(),kmax=kmax,log=log); M=Model([W],log=log); M.bound(0.2475,log=log)
