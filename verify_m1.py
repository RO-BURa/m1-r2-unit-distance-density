#!/usr/bin/env python3
"""
verify_m1.py -- rigorous verification of an upper bound for m_1(R^2), the supremum of the upper densities of measurable planar sets
                without two points at distance 1.          Usage: verify_m1.py certificate.json

Setting.  Let A be a periodic measurable 1-avoiding set of density delta (periodic sets suffice for m_1).  Let A' be the image of A under a
uniformly random isometry of the plane (random rotation/reflection, random translation modulo the period lattice).  Then, for finite T:
   rho(T) := P(T subset A')  depends only on the congruence class of T;   rho({v}) = delta;
   rho({u,v}) = F(|u-v|),  F(r) = sum_t kappa_t J0(t r),  kappa_t >= 0,  kappa_0 = delta^2,  sum_t kappa_t = delta,  F(1) = 0
   (F = radial average of the autocorrelation function of A; t runs over 2*pi*|dual lattice vectors|).
   A' meets every finite point set W in an independent set of the unit-distance graph of W.

Certificate.  Windows W_1..W_m (finite subsets of the module Z[w,e], w = exp(i pi/3), e = (5+i sqrt 11)/6, points given by integer coordinates
(n1,n2,n3,n4) <-> n1 + n2 w + n3 e + n4 w e), and for each window integer coefficients g_w(T) (to be divided by `scale`) on some subsets T.
The script checks / computes, in exact integer arithmetic unless stated otherwise:
 (1) mu_w := max over all independent sets S of W_w of  Psi_w(S) = sum_{T subset S} g_w(T)        (all independent sets are enumerated)
 (2) every subset T with |T| >= 3 carries a class label; subsets with the same label have identical matrices of squared distances
     (exact, in Z[sqrt 33]), hence are congruent, and the coefficients of each label sum to 0.   Therefore
         sum_w E Psi_w(A' cap W_w) = G1*delta + sum_d C(d) F(d),     G1 = sum of point coefficients,  C(d) = sum of pair coefficients at distance d.
 (3) with h(t) = sum_d C(d) J0(t d):   h(t) - beta*J0(t) >= gamma  for all t > 0     (rigorous ball arithmetic + derivative bounds + tail bound)
     Hence  sum_d C(d) F(d) = delta^2 h(0) + sum_{t>0} kappa_t h(t) >= delta^2 h(0) + beta*(0 - delta^2) + gamma*(delta - delta^2).
 (4) Combining with (1):   Q(delta) := (h(0)-beta-gamma) delta^2 + (G1+gamma) delta - sum_w mu_w <= 0,
     and if the coefficients q2 = h(0)-beta-gamma >= 0, q1 = G1+gamma > 0 then delta <= (positive root of Q) =: BOUND.
"""
import sys, json, math, time
from fractions import Fraction as Fr
import numpy as np
from flint import arb, ctx
ctx.prec=100
t00=time.time()
def need(cond,msg):
    """explicit check (not an assert statement, so it also runs under python -O)"""
    if not cond: raise SystemExit("FAILED: "+msg)
cert=json.load(open(sys.argv[1])); N=int(cert["scale"]); beta=int(cert["beta"]); gamma=int(cert["gamma"])
def sqd6(a,b):
    """6*|a-b|^2 = A + B*sqrt(33) for module points a,b (integer 4-tuples); returns (A,B)"""
    n1,n2,n3,n4=[x-y for x,y in zip(a,b)]
    return (6*(n1*n1+n2*n2+n3*n3+n4*n4+n1*n2+n3*n4)+10*(n1*n3+n2*n4)+5*(n1*n4+n2*n3), n2*n3-n1*n4)
G1=0; Cd={}; classes={}; mus=[]; nsets_total=0
for wi,W in enumerate(cert["windows"]):
    P=[tuple(int(v) for v in q) for q in W["points"]]; n=len(P); need(len(set(P))==n and n<=62 and all(len(q)==4 for q in P),"window %d: bad point list"%(wi+1))
    Q=[[sqd6(P[i],P[j]) for j in range(n)] for i in range(n)]
    adj=[0]*n; nunit=0
    for i in range(n):
        for j in range(n):
            if i!=j and Q[i][j]==(6,0): adj[i]|=1<<j; nunit+=1
    # terms grouped by their largest index
    byv=[[] for _ in range(n)]; seen=set()
    for T,g,lab in W["terms"]:
        T=[int(v) for v in T]; g=int(g); fs=frozenset(T); need(len(T)>=1 and len(fs)==len(T) and fs not in seen and all(0<=v<n for v in T),"window %d: bad or repeated term %r"%(wi+1,T)); seen.add(fs)
        mask=0
        for v in T: mask|=1<<v
        need(all(not (adj[v]&mask) for v in T),"window %d: term on a non-independent set %r"%(wi+1,T))
        if len(T)==1: G1+=g
        elif len(T)==2: Cd[Q[T[0]][T[1]]]=Cd.get(Q[T[0]][T[1]],0)+g
        else:
            dm=tuple(Q[a][b] for a in T for b in T); classes.setdefault(int(lab),[]).append((len(T),dm,g))
        v=max(T); byv[v].append((mask&~(1<<v),g))
    rest=[np.array([m_ for m_,_ in L],dtype=np.uint64) for L in byv]; coef=[np.array([g_ for _,g_ in L],dtype=np.int64) for L in byv]
    need(sum(sum(abs(g_) for _,g_ in L) for L in byv)<2**62,"possible int64 overflow: lower the scale")
    # (1) enumerate all independent sets by depth-first search (vertices added in increasing order), Psi updated incrementally
    best=0; cnt=0; stack=[(0,0,0,0)]          # (next vertex, set mask, forbidden mask, Psi)
    full=np.uint64((1<<64)-1)
    while stack:
        v0,S,forb,psi=stack.pop(); cnt+=1
        if psi>best: best=psi
        for v in range(v0,n):
            if (forb>>v)&1: continue
            if len(coef[v]): add=int(coef[v][(rest[v]&np.uint64(~S&((1<<64)-1)))==0].sum())
            else: add=0
            stack.append((v+1,S|(1<<v),forb|adj[v],psi+add))
    mus.append(best); nsets_total+=cnt
    print("window %d: %d points, %d unit pairs, %d terms, %d independent sets;  mu = %d/%d = %.10f   (%.0fs)"%(wi+1,n,nunit//2,len(W["terms"]),cnt,best,N,best/N,time.time()-t00),flush=True)
# (2) congruence classes
for lab,mem in classes.items():
    need(lab>=0 and all(m_[0]==mem[0][0] and m_[1]==mem[0][1] for m_ in mem),"class %d: members are not congruent"%lab)
    need(sum(m_[2] for m_ in mem)==0,"class %d: coefficients do not sum to zero"%lab)
print("congruence classes: %d labels, %d subsets, all exactly congruent within a label and with zero coefficient sums"%(len(classes),sum(len(m_) for m_ in classes.values())))
need((6,0) not in Cd and N>0,"pair coefficient on a unit pair, or bad scale")
# (3) Bessel kernel:  Fk(t) = sum_d C(d) J0(t d) - beta J0(t) >= gamma  for all t>0
s33=arb(33).sqrt(); terms=[]
for (A_,B_),c in sorted(Cd.items()):
    if c!=0: terms.append((arb(c)/N,((arb(A_)+arb(B_)*s33)/6).sqrt()))
terms.append((arb(-beta)/N,arb(1)))
cs=[c for c,_ in terms]; ds=[d for _,d in terms]; gam=arb(gamma)/N
L1=sum(abs(c)*d for c,d in terms)*arb("0.5819"); M2=sum(abs(c)*d*d for c,d in terms); tail=sum(abs(c)/d.sqrt() for c,d in terms)*(arb(2)/arb.pi()).sqrt()
h0=Fr(sum(Cd.values()),N)
T=float(((tail/abs(gam))**2).upper())*1.0001+1.0
print("kernel: %d distinct distances, sum|c|d*0.5819 = %.3f, sum|c|d^2 = %.3f, tail constant %.3f, gamma = %.8f, beta = %.8f  ->  T = %.1f"%(len(terms)-1,float(L1.mid()),float(M2.mid()),float(tail.mid()),gamma/N,beta/N,T),flush=True)
need(gamma<0,"gamma must be negative")
def Fk(t):
    ta=arb(t); v=arb(0); dv=arb(0)
    for c,d in terms:
        x=d*ta; v+=c*x.bessel_j(0); dv-=c*d*x.bessel_j(1)
    return v,dv
M2f=float(M2.upper()); a=0.0; wdt=1e-3; nev=0; tmin=None; vmin=None; t1=time.time()
while a<T:
    while True:
        mid=a+wdt/2; v,dv=Fk(mid); nev+=1; hw=arb(wdt)/2
        lb=v-abs(dv)*hw-arb(M2f)*hw*hw/2          # Taylor with Lagrange remainder: |Fk''| <= sum|c| d^2  (|J0''| <= 1)
        if lb>gam: break
        wdt/=2
        if wdt<1e-9: raise SystemExit("FAILED: kernel inequality cannot be verified near t=%.6f (value %s, gamma %.10f)"%(mid,v,gamma/N))
    fv=float(v.mid())
    if vmin is None or fv<vmin: vmin=fv; tmin=mid
    a+=wdt; wdt=min(wdt*1.5,0.25)
    if nev%20000==0: print("   ... t = %.2f / %.1f, %d evaluations, min so far %.8f at t=%.5f  (%.0fs)"%(a,T,nev,vmin,tmin,time.time()-t1),flush=True)
print("kernel inequality verified on [0, %.1f] with %d evaluations (minimum of the kernel about %.9f at t = %.5f; gamma = %.9f); for t >= T: |Fk(t)| <= tail/sqrt(t) <= |gamma|  (%.0fs)"%(T,nev,vmin,tmin,gamma/N,time.time()-t1))
# (4) the bound
q2=h0-Fr(beta,N)-Fr(gamma,N); q1=Fr(G1,N)+Fr(gamma,N); mu=Fr(sum(mus),N)
print("Q(x) = q2 x^2 + q1 x - mu with q2 = %.10f, q1 = %.10f, mu = %.10f"%(float(q2),float(q1),float(mu)))
need(q2>=0 and q1>0 and mu>0,"the quadratic Q does not have the required signs")
# rigorous upper bound for the positive root: find B (rational, 10^-9 grid) with Q(B) > 0  (Q is increasing on [0,inf))
B=Fr(math.ceil(float(mu/q1)*10**9)+2,10**9)
while q2*B*B+q1*B-mu<=0: B+=Fr(1,10**9)
lo=B
while q2*lo*lo+q1*lo-mu>0 and lo>0: lo-=Fr(1,10**9)
B=lo+Fr(1,10**9)
print("RESULT: every measurable planar set avoiding unit distances has upper density <= %.9f   (verified; %d independent sets checked, total time %.0fs)"%(float(B),nsets_total,time.time()-t00))
