import sys, time, pickle, numpy as np
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from mw import *
from wfam import modwin
import x23, explore
log=lambda *x: print(*x,flush=True)
_orbs=None
def pts(sp_):
    global _orbs
    if sp_=="x23": return x23.points()
    if sp_=="x23s": return [x23.from_module(c) for c in x23.sym_closure()]
    if sp_=="x36": return [x23.from_module(c) for c in x23.x36()]
    if sp_=="x31g": return [x23.from_module(c) for c in x23.x31g()]
    if sp_.startswith("c["): return [x23.from_module(c) for c in eval(sp_[1:])]
    if sp_.startswith("m"):
        A,B,r=sp_[1:].split("_"); return modwin(int(A),int(B),float(r))
    if _orbs is None: _orbs=explore.orbits_of(explore.candidates())
    return [z for i in sp_[1:].split(",") for z in _orbs[int(i)]]
if __name__=="__main__":
    spec=sys.argv[1]; kmax=int(sys.argv[2]); p0=float(sys.argv[3]) if len(sys.argv)>3 else 0.2465
    wins=[Win(pts(sp_.split(":")[0]),kmax=(int(sp_.split(":")[1]) if ":" in sp_ else kmax),log=log) for sp_ in spec.split(";")]
    M=Model(wins,log=log); M.bound(p0,log=log)
