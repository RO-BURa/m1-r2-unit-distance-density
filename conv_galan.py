#!/usr/bin/env python3
"""conv_galan.py IN.json OUT.json -- convert a certificate in the format of S. Galan's repository (psi0, psiT, lam, u, wc) into the format of verify_m1.py.
   Their claim:  Q(S) = psiT + sum lam_i + sum u_ij + sum w([I<=S]-[J<=S]) >= 0,   Phi(t) = psi0 J0(t) - sum lam - sum u_ij J0(r_ij t) >= 1.
   Ours:         Psi(S) = sum_{T<=S} g(T) <= mu,   h(t) - beta J0(t) >= gamma  with  g = -(their coefficients),  beta = -psi0,  gamma = 1 + sum lam."""
import sys, json
from fractions import Fraction as Fr
c=json.load(open(sys.argv[1])); N=2**40
def toint(x):
    v=Fr(x)*N; assert v.denominator==1, "not a multiple of 2^-40"; return int(v)
pts=[]
for re_,im_ in c["points"]:
    a,b,cc,d=[Fr(x) for x in re_]; a2,b2,c2,d2=[Fr(x) for x in im_]; assert b==0 and cc==0 and a2==0 and d2==0
    n4=-12*d; n3=6*c2+6*d; n2=2*b2+10*d; n1=a-n2/2-5*n3/6-5*n4/12; q=[n1,n2,n3,n4]; assert all(v.denominator==1 for v in q); pts.append([int(v) for v in q])
g={}; order={}          # frozenset -> coefficient ; frozenset -> ordered tuple (consistent inside a congruence component)
def add(T,val): g[frozenset(T)]=g.get(frozenset(T),0)+val
for i,l in enumerate(c["lam"]): add([i],-toint(l))
for i,j,u in c["u"]: add([i-1,j-1],-toint(u))
parent={}
def find(x):
    while parent.setdefault(x,x)!=x: parent[x]=parent[parent[x]]; x=parent[x]
    return x
edges={}
for I,J,w in c["wc"]:
    I=[v-1 for v in I]; J=[v-1 for v in J]; w=toint(w); add(I,-w); add(J,+w)
    if len(I)>=3:
        fi,fj=frozenset(I),frozenset(J); edges.setdefault(fi,[]).append((tuple(I),tuple(J))); edges.setdefault(fj,[]).append((tuple(J),tuple(I))); parent[find(fi)]=find(fj)
# consistent orderings by breadth-first search in every component
for root in list(edges):
    if root in order: continue
    order[root]=tuple(sorted(root)); queue=[root]
    while queue:
        x=queue.pop(); ox=order[x]
        for Ix,Jx in edges[x]:
            fj=frozenset(Jx)
            if fj in order: continue
            pos={v:k for k,v in enumerate(Ix)}; order[fj]=tuple(Jx[pos[v]] for v in ox); queue.append(fj)
labels={}; terms=[]
for T,val in g.items():
    if val==0: continue
    if len(T)<=2: terms.append([sorted(T),val,-1])
    else: terms.append([list(order[T]),val,labels.setdefault(find(T),len(labels))])
out=dict(scale=N,beta=-toint(c["psi0"]),gamma=N+sum(toint(l) for l in c["lam"]),windows=[dict(points=pts,terms=terms)],source="converted from "+sys.argv[1],psiT=float(Fr(c["psiT"])))
json.dump(out,open(sys.argv[2],"w")); print("converted: %d points, %d terms, %d labels; their psiT = %.10f"%(len(pts),len(terms),len(labels),float(Fr(c["psiT"]))))
