import sys, time, math, cmath, pickle, numpy as np
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from sym import *
W6=cmath.exp(1j*math.pi/3); E=cmath.exp(1j*math.acos(5/6))
def hexpatch(R): return [a+b*W6 for a in range(-R,R+1) for b in range(-R,R+1) if abs(a+b)<=R]
def kz(z): return (round(z.real*1e6),round(z.imag*1e6))
def candidates(H=3,Rmax=1.75):
    seen={}
    for a in hexpatch(H):
        for b in hexpatch(H):
            z=a+b*E
            if abs(z)<=Rmax+1e-9: seen.setdefault(kz(z),(z,max(abs(a),abs(b))))
    return seen
def orbit(z):
    out={}; q=z
    for k in range(6):
        for w in (q, E*q.conjugate()): out[kz(w)]=w
        q=q*W6
    return out
def orbits_of(seen):
    done=set(); orbs=[]
    for k,(z,h) in sorted(seen.items(),key=lambda t:(round(abs(t[1][0]),6),t[0])):
        if k in done: continue
        o=orbit(z); done.update(o.keys()); orbs.append(list(o.values()))
    return orbs
def unitdeg(P,Q):
    """for each point of Q: number of points of P+Q at unit distance"""
    A=np.array(P+Q); B=np.array(Q); D=np.abs(B[:,None]-A[None,:]); return (np.abs(D-1)<1e-7).sum(axis=1)
if __name__=="__main__":
    seen=candidates(); orbs=orbits_of(seen); print(len(seen),"module points within radius 1.75,",len(orbs),"orbits under the dihedral group")
    for i,o in enumerate(orbs[:40]):
        print("orbit %2d: radius %.4f, size %2d, internal unit pairs %d"%(i,abs(o[0]),len(o),int((np.abs(np.abs(np.array(o)[:,None]-np.array(o)[None,:])-1)<1e-7).sum()//2)))
