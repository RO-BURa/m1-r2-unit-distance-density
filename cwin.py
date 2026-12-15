#!/usr/bin/env python3
"""
cwin.py -- window LP with congruence constraints of ALL orders (up to kmax) and symmetry reduction.
   variables: X_O >= 0 (probability of an orbit O of independent sets under the window's symmetry group), nu_t >= 0, rho_c free (one per congruence class of k-point subsets, 3<=k<=kmax)
   rows: sum X = 1;  per point orbit Q: sum_{v in Q} P(v in A) = |Q| p;  sum nu = p;  f(1)=0;  per pair orbit: sum P(a,b in A) = |orbit| f(d);
         per orbit T of independent k-subsets whose congruence class is "kept": sum_{T' in orbit} P(T' subset A) = |orbit| rho_class
"""
import sys, os, time, math, cmath, itertools, collections, numpy as np, scipy.sparse as sp
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sym import SymWin, MultiWin, IPMW, key, j0, TG
import lp3
def canon_fast(Z,D):
    k=len(Z); iu=np.triu_indices(k,1); dd=D[iu]; dm=dd.min(); best=None
    for a,b in zip(iu[0][dd<=dm+1e-7],iu[1][dd<=dm+1e-7]):
        for i,j in ((a,b),(b,a)):
            u=(Z[j]-Z[i]); u/=abs(u); Y0=(Z-Z[i])/u
            for Y in (Y0,np.conj(Y0)):
                t=tuple(sorted(zip(np.round(Y.real*1e5).astype(np.int64).tolist(),np.round(Y.imag*1e5).astype(np.int64).tolist())))
                if best is None or t<best: best=t
    return best
def popcount(a):
    return np.unpackbits(np.ascontiguousarray(a).view(np.uint8).reshape(-1,8),axis=1).sum(axis=1)
class CWin(SymWin):
    def __init__(s,C,kmax=3,log=print,cap=40000000):
        t0=time.time(); C=np.array(C,dtype=complex); s.C0=C.copy(); C=C-C.mean(); n=s.n=len(C); s.C=C; s.kmax=kmax; D=s.D=np.abs(C[:,None]-C[None,:]); idx={key(z):i for i,z in enumerate(C)}; unit=np.abs(D-1)<1e-7; s.nunit=int(unit.sum()//2)
        perms=set()
        def perm_of(f):
            out=[]
            for z in C:
                k_=key(f(z))
                if k_ not in idx: return None
                out.append(idx[k_])
            return tuple(out) if len(set(out))==n else None
        i1=int(np.argmax(np.abs(C))); c1=C[i1]
        for q in C:
            if abs(abs(q)-abs(c1))>1e-7: continue
            for f in (lambda z,u=q/c1: u*z, lambda z,u=q/c1.conjugate(): u*z.conjugate()):
                pm=perm_of(f)
                if pm is not None: perms.add(pm)
        G=s.G=np.array(sorted(perms),dtype=np.int64); nb=(n+7)//8; s.tabs=[]
        for g in G:
            T=np.zeros((nb,256),dtype=np.uint64)
            for bp in range(nb):
                for v in range(256):
                    img=0
                    for bit in range(8):
                        if (v>>bit)&1 and bp*8+bit<n: img|=1<<int(g[bp*8+bit])
                    T[bp,v]=img
            s.tabs.append(T)
        W0=lp3.Win(list(C),99,tri=False,log=lambda *x:None); masks=W0.all_patterns(cap=cap); s.npat=len(masks)
        can=np.concatenate([s.canon_masks(masks[c0:c0+2000000]) for c0 in range(0,len(masks),2000000)]); del masks
        s.reps,cnt=np.unique(can,return_counts=True); del can; s.osz=cnt.astype(float); s.pc=popcount(s.reps)
        # congruence-class keys of the orbits of size 3..kmax
        s.okeys={}
        for o in np.nonzero((s.pc>=3)&(s.pc<=kmax))[0]:
            ix=[i for i in range(n) if (int(s.reps[o])>>i)&1]; s.okeys[int(o)]=(len(ix),canon_fast(C[ix],D[np.ix_(ix,ix)]))
        log("window: %d points, %d unit pairs, group order %d, %d independent sets in %d orbits; %d orbits of size 3..%d  (%.0fs)"%(n,s.nunit,len(G),s.npat,len(s.reps),len(s.okeys),kmax,time.time()-t0))
    def canon_masks(s,mk):
        mk=np.ascontiguousarray(mk,dtype=np.uint64); nb=(s.n+7)//8; by=[((mk>>np.uint64(8*bp))&np.uint64(255)).astype(np.intp) for bp in range(nb)]; can=mk.copy()
        for T in s.tabs[1:] if len(s.tabs)>1 else []:
            im=np.zeros(len(mk),dtype=np.uint64)
            for bp in range(nb): im|=T[bp][by[bp]]
            np.minimum(can,im,out=can)
        if len(s.tabs)>=1:      # the identity may not be first in the sorted list: apply all to be safe
            T=s.tabs[0]; im=np.zeros(len(mk),dtype=np.uint64)
            for bp in range(nb): im|=T[bp][by[bp]]
            np.minimum(can,im,out=can)
        return can
    def build(s,keep=None,log=print):
        """keep: set of class keys that get rows (None: classes with at least two orbits inside this window)"""
        t0=time.time(); n=s.n; reps=s.reps; pc=s.pc
        if keep is None:
            c=collections.Counter(s.okeys.values()); keep={k_ for k_,v in c.items() if v>=2}
        o1=np.nonzero(pc==1)[0]; o2=np.nonzero(pc==2)[0]; s.nQ=len(o1); s.rmass=1+s.nQ; s.runit=2+s.nQ; r0=3+s.nQ; s.npair=len(o2)
        orow=-np.ones(len(reps),dtype=np.int64); orow[o1]=1+np.arange(len(o1)); orow[o2]=r0+np.arange(len(o2)); s.qsz=s.osz[o1]; s.psz=s.osz[o2]; s.prow=np.arange(r0,r0+s.npair)
        pd=[]
        for o in o2:
            ix=[i for i in range(n) if (int(reps[o])>>i)&1]; pd.append(s.D[ix[0],ix[1]])
        s.pd=np.array(pd); r=r0+s.npair; s.trikeys=[]; cls={}; Fr=[];Fc=[];Fv=[]
        for o,k_ in s.okeys.items():
            if k_ in keep:
                orow[o]=r; c=cls.setdefault(k_,len(cls)); Fr.append(r); Fc.append(c); Fv.append(-s.osz[o]); s.trikeys.append((r,k_,float(s.osz[o]))); r+=1
        s.m=r; s.ncls=len(cls); s.F=sp.csc_matrix((Fv,(Fr,Fc)),shape=(r,len(cls))) if cls else sp.csc_matrix((r,0)); s.rowsD=np.concatenate([[s.rmass,s.runit],s.prow]).astype(np.int64)
        # columns: for every orbit representative S and every subset T of S with 1<=|T|<=kmax: row of the orbit of T
        keys=[np.arange(len(reps),dtype=np.int64)*s.m]      # norm row (row 0) for every column
        cnts=[np.ones(len(reps),dtype=np.int64)]
        for sz in range(1,int(pc.max())+1):
            cols=np.nonzero(pc==sz)[0]
            if not len(cols): continue
            bits=np.array([[i for i in range(n) if (int(reps[c])>>i)&1] for c in cols],dtype=np.uint64)     # (N,sz)
            for k in range(1,min(sz,s.kmax)+1):
                comb=np.array(list(itertools.combinations(range(sz),k)),dtype=np.intp); CH=max(1,4000000//len(comb))
                for c0 in range(0,len(cols),CH):
                    b_=bits[c0:c0+CH]; mk=np.zeros((len(b_),len(comb)),dtype=np.uint64)
                    for j in range(k): mk|=(np.uint64(1)<<b_[:,comb[:,j]])
                    can=s.canon_masks(mk.ravel()); pos=np.searchsorted(reps,can); rw=orow[pos]; cc=np.repeat(cols[c0:c0+CH],len(comb)); ok=rw>=0
                    kk,ct=np.unique(cc[ok]*s.m+rw[ok],return_counts=True); keys.append(kk); cnts.append(ct)
        kk=np.concatenate(keys); ct=np.concatenate(cnts); order=np.argsort(kk,kind="stable"); kk=kk[order]; ct=ct[order]
        uk,st=np.unique(kk,return_index=True); val=np.add.reduceat(ct,st).astype(np.float32); col=uk//s.m; row=(uk%s.m).astype(np.int32)
        s.starts=np.zeros(len(reps)+1,dtype=np.int64); np.add.at(s.starts,col+1,1); s.starts=np.cumsum(s.starts); s.idx=np.ascontiguousarray(row); s.val=np.ascontiguousarray(val)
        log("   LP: %d rows (%d point orbits, %d pair orbits, %d higher-order orbit rows in %d classes), %d columns, %d nonzeros  (%.0fs)"%(s.m,s.nQ,s.npair,len(s.trikeys),s.ncls,len(reps),len(s.idx),time.time()-t0)); return s
def shared_keys(wins):
    c=collections.Counter()
    for W in wins: c.update(W.okeys.values())
    return {k_ for k_,v in c.items() if v>=2}
def bisect(W,lo,hi,steps=10,log=print):
    quiet=lambda *x: None
    for it in range(steps):
        mid=(lo+hi)/2; t=time.time(); res,v=W.run(mid,log=quiet); log("   p=%.5f: gap %+.6f artificial %.1e -> %s (%.0fs)"%(mid,res["gap"],res["art"],v,time.time()-t))
        if v.startswith("FEAS"): lo=mid
        else: hi=mid
    return lo,hi
if __name__=="__main__":
    import x23
    log=lambda *x: print(*x,flush=True); quiet=lambda *x: None
    for kmax in [int(v) for v in sys.argv[1].split(",")]:
        t=time.time(); W=CWin(x23.points(),kmax=kmax,log=log).build(log=log); lo,hi=bisect(W,0.240,0.254,10,log=quiet); log("X23, orders <= %d: threshold in (%.5f, %.5f)   (%.0fs)"%(kmax,lo,hi,time.time()-t))
