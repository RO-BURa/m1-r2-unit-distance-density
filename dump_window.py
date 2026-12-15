#!/usr/bin/env python3
"""dump_window.py cert.json k out.txt -- write window k (1-based) of a certificate in the text format of mu_check.c.
The unit-distance graph is recomputed here in exact integer arithmetic: for points n1 + n2*w + n3*e + n4*w*e of the module Z[w,e]
(w = exp(i*pi/3), e = (5+i*sqrt(11))/6), 6*|z|^2 = A + B*sqrt(33) with integers A, B; the distance is 1 exactly when (A,B) = (6,0)."""
import sys, json
c=json.load(open(sys.argv[1])); W=c["windows"][int(sys.argv[2])-1]; P=[tuple(int(v) for v in q) for q in W["points"]]; n=len(P)
def sqd6(a,b):
    n1,n2,n3,n4=[x-y for x,y in zip(a,b)]
    return (6*(n1*n1+n2*n2+n3*n3+n4*n4+n1*n2+n3*n4)+10*(n1*n3+n2*n4)+5*(n1*n4+n2*n3), n2*n3-n1*n4)
adj=[sum(1<<j for j in range(n) if j!=i and sqd6(P[i],P[j])==(6,0)) for i in range(n)]
with open(sys.argv[3],"w") as f:
    f.write("%d\n"%n+"\n".join("%x"%a for a in adj)+"\n%d\n"%len(W["terms"]))
    for T,g,lab in W["terms"]: f.write("%x %d\n"%(sum(1<<int(v) for v in T),int(g)))
