# window library: lattice points (a,b) -> a + b*omega
import math, cmath
W6=cmath.exp(1j*math.pi/3)
def pts(ab): 
    ab=sorted(set(ab),key=lambda t:(t[1],t[0])); return [a+b*W6 for a,b in ab]
def hstrip(R,L,a0=0,b0=0): return [(a0+i,b0+r) for r in range(R) for i in range(L)]
def wstrip(R,L,a0=0,b0=0): return [(a0+r,b0+i) for r in range(R) for i in range(L)]          # strip in direction omega (R columns wide)
def dstrip(R,L,a0=0,b0=0): return [(a0-i+r,b0+i) for r in range(R) for i in range(L)]        # strip in direction omega-1
def window(name):
    if name.startswith("strip"):            # strip:R,L
        R,L=map(int,name.split(":")[1].split(",")); return pts(hstrip(R,L))
    if name.startswith("comb"):             # comb:R,L,c1,c2,..  = RxL strip plus full omega-columns (8 points, rows -3..4) at the listed a
        v=list(map(int,name.split(":")[1].split(","))); R,L=v[0],v[1]; S=hstrip(R,L)
        for c in v[2:]: S+=[(c,b) for b in range(R-8+ (8-R)//2, R-8+(8-R)//2+8)]
        return pts(S)
    if name.startswith("cross") or name.startswith("star"):            # cross:R,L (two strips, directions 1 and omega) / star:R,L (three strips), through a common centre
        R,L=map(int,name.split(":")[1].split(",")); U=[(1,0),(0,1),(-1,1)]; V=[(0,1),(-1,1),(-1,0)]; S=[]
        for d in range(2 if name.startswith("cross") else 3):
            u=U[d]; v=V[d]
            for j in range(L):
                for r in range(R):
                    jj=j-(L-1)//2; rr=r-(R-1)//2; S.append((jj*u[0]+rr*v[0],jj*u[1]+rr*v[1]))
        return pts(S)
    if name.startswith("pts:"):             # explicit list a,b;a,b;...
        return pts([tuple(map(int,t.split(","))) for t in name[4:].split(";")])
    raise KeyError(name)
def show(C):
    import numpy as np
    ys=sorted(set(round(z.imag,6) for z in C),reverse=True); x0=min(z.real for z in C)
    for y in ys:
        row=[" "]*int(2*(max(z.real for z in C)-x0)+2)
        for z in C:
            if abs(z.imag-y)<1e-6: row[int(round(2*(z.real-x0)))]="o"
        print("".join(row))
_window0=window
def window(name):
    # "rot:<base window>|<a,b centre in lattice coords>|<angle name or cos value>[|<second angle>...]" : union of the base window and its rotations about the centre
    if name.startswith("rot:"):
        base,cen,*angs=name[4:].split("|"); C=_window0(base); a,b=map(float,cen.split(",")); c=a+b*W6; out=list(C)
        keys={(round(z.real*1e6),round(z.imag*1e6)) for z in out}
        for ang in angs:
            th={"spindle":math.acos(5/6),"m":math.acos(-1/10) ,"r":math.acos(13/14)}.get(ang,None)
            if th is None: th=math.acos(float(ang)) if not ang.startswith("deg") else math.radians(float(ang[3:]))
            rot=cmath.exp(1j*th)
            for z in C:
                q=c+(z-c)*rot; k=(round(q.real*1e6),round(q.imag*1e6))
                if k not in keys: keys.add(k); out.append(q)
        return out
    return _window0(name)
