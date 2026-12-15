# soundness smoke tests for verify_m1.py: (1) exact squared-distance formula, (2) perturbed certificates must never give a bound below the LP optimum
import sys, json, random, subprocess, math, copy
sys.path.insert(0,__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import x23
random.seed(1); s33=math.sqrt(33); bad=0
def sqd6(a,b):
    n1,n2,n3,n4=[x-y for x,y in zip(a,b)]
    return (6*(n1*n1+n2*n2+n3*n3+n4*n4+n1*n2+n3*n4)+10*(n1*n3+n2*n4)+5*(n1*n4+n2*n3), n2*n3-n1*n4)
for _ in range(20000):
    a=[random.randint(-6,6) for _ in range(4)]; b=[random.randint(-6,6) for _ in range(4)]; A,B=sqd6(a,b); d2=abs(x23.from_module(a)-x23.from_module(b))**2
    if abs((A+B*s33)/6-d2)>1e-9: bad+=1
print("squared-distance formula: %d mismatches in 20000 random pairs"%bad)
cert=json.load(open(sys.argv[1])); N=cert["scale"]; lp=cert["lp_bound"]
def run(c,name):
    json.dump(c,open("/tmp/pert.json","w")); out=subprocess.run([sys.executable,__import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)),"verify_m1.py"),"/tmp/pert.json"],capture_output=True,text=True).stdout.strip().split("\n")
    last=out[-1] if out else ""; print("%-55s -> %s"%(name,last[:140] if last.startswith("RESULT") or "FAILED" in last else "ABORTED: "+last[-120:]),flush=True)
tests=sys.argv[2].split(",")
for tname in tests:
    c=copy.deepcopy(cert); T=c["windows"][0]["terms"]
    if tname=="pairs":
        for t in T:
            if len(t[0])==2: t[1]+=int(random.uniform(-1,1)*2e-4*N)
    elif tname=="points":
        for t in T:
            if len(t[0])==1: t[1]+=int(random.uniform(-1,1)*2e-4*N)
    elif tname=="classes":
        bylab={}
        for i,t in enumerate(T):
            if len(t[0])>=3: bylab.setdefault(t[2],[]).append(i)
        for lab,ix in bylab.items():
            if len(ix)>=2 and random.random()<0.5:
                x=int(random.uniform(-1,1)*5e-4*N); T[ix[0]][1]+=x; T[ix[1]][1]-=x
    elif tname=="beta": c["beta"]+=int(1e-3*N)
    elif tname=="gamma": c["gamma"]-=int(1e-3*N)
    elif tname=="scale2":
        for t in T: t[1]*=2
        c["beta"]*=2; c["gamma"]*=2
    elif tname=="gamma_up": c["gamma"]+=int(1e-4*N)       # must FAIL (kernel inequality false)
    elif tname=="class_break":
        i=[i for i,t in enumerate(T) if len(t[0])>=3][0]; T[i][1]+=1    # must ABORT (class sum nonzero)
    run(c,"perturbation '%s' (LP optimum %.7f)"%(tname,lp))
