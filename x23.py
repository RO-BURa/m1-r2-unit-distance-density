# The 23-point set X_23 of Ambrus-Csiszarik-Matolcsi-Varga-Zsamboki (arXiv:2207.14179, Table 1), as data.
# each point = (a + d*sqrt(33)) + i*(b*sqrt(3) + c*sqrt(11)); entries (a, d, b, c) as fractions
from fractions import Fraction as Fr
import math
T=[ (0,0,0,0), (1,0,0,0), (Fr(1,2),0,Fr(1,2),0), (Fr(3,2),0,Fr(1,2),0), (Fr(5,6),0,0,Fr(1,6)),
 (Fr(5,12),Fr(-1,12),Fr(5,12),Fr(1,12)), (Fr(5,4),Fr(-1,12),Fr(5,12),Fr(1,4)), (Fr(13,12),Fr(1,12),Fr(1,12),Fr(-1,12)),
 (Fr(1,4),Fr(1,12),Fr(1,12),Fr(-1,4)), (Fr(13,12),Fr(-1,12),Fr(-1,12),Fr(-1,12)), (Fr(2,3),0,Fr(1,2),Fr(-1,6)),
 (Fr(7,12),Fr(-1,12),Fr(5,12),Fr(-1,12)), (Fr(5,6),Fr(-1,6),Fr(-1,6),Fr(1,6)), (Fr(7,12),Fr(1,12),Fr(7,12),Fr(-1,12)),
 (Fr(1,12),Fr(-1,12),Fr(-1,12),Fr(-1,12)), (Fr(2,3),Fr(-1,6),Fr(1,3),Fr(-1,6)), (Fr(19,12),Fr(-1,12),Fr(5,12),Fr(-1,12)),
 (Fr(1,3),0,Fr(1,2),Fr(1,6)), (Fr(3,4),Fr(-1,12),Fr(-1,12),Fr(1,4)), (1,Fr(-1,6),Fr(-1,6),0), (Fr(7,6),0,0,Fr(-1,6)),
 (Fr(4,3),Fr(-1,6),Fr(1,3),Fr(1,6)), (Fr(19,12),Fr(-1,4),Fr(1,4),Fr(-1,12)) ]
def module_coords(t):
    """integers (n1,n2,n3,n4) with point = n1 + n2*w + n3*e + n4*w*e,  w=exp(i pi/3), e=(5+i sqrt 11)/6"""
    a,d,b,c=[Fr(x) for x in t]; n4=-12*d; n3=6*c+6*d; n2=2*b+10*d; n1=a-n2/2-5*n3/6-5*n4/12
    return (n1,n2,n3,n4)
def points():
    s3,s11,s33=math.sqrt(3),math.sqrt(11),math.sqrt(33)
    return [complex(float(a)+float(d)*s33, float(b)*s3+float(c)*s11) for a,d,b,c in T]
if __name__=="__main__":
    import numpy as np
    P=np.array(points()); n=len(P); D=np.abs(P[:,None]-P[None,:]); E=[(i,j) for i in range(n) for j in range(i+1,n) if abs(D[i,j]-1)<1e-9]
    print(n,"points;",len(E),"unit pairs; min distance %.4f"%D[np.triu_indices(n,1)].min(),"; distinct distances:",len(set(np.round(D[np.triu_indices(n,1)],7))))
    deg=np.zeros(n,int)
    for i,j in E: deg[i]+=1; deg[j]+=1
    print("degrees:",deg.tolist())
    for k,t in enumerate(T): print(k+1, [str(x) for x in module_coords(t)], "%.5f%+.5fi"%(P[k].real,P[k].imag))
W6=complex(0.5,math.sqrt(3)/2); EE=complex(5/6,math.sqrt(11)/6)
def from_module(c): return c[0]+c[1]*W6+c[2]*EE+c[3]*W6*EE
def coords(): return [tuple(int(v) for v in module_coords(t)) for t in T]
def sym_closure():
    """X23 together with its mirror image under the symmetry (n1,n2,n3,n4) -> (n4,n3,n2,n1) of the Moser spindle (z -> w e conj(z))"""
    C=coords(); out=list(C)
    for c in C:
        r=(c[3],c[2],c[1],c[0])
        if r not in out: out.append(r)
    return out
GALAN8=[(1,-1,-1,2),(1,-1,0,1),(1,0,-1,0),(2,-1,-1,2),(0,1,1,0),(0,-1,0,2),(1,0,0,1),(2,0,-2,1)]      # x24..x31 of S. Galan's X31 (draft of 11 Oct 2026), converted to module coordinates
def x31g(): return coords()+GALAN8
def closure(C):
    out=list(C)
    for c in C:
        r=(c[3],c[2],c[1],c[0])
        if r not in out: out.append(r)
    return out
def x36(): return closure(x31g())
