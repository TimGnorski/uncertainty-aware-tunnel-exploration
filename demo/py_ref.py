import sys, json; sys.path.insert(0,'.')
from sim import make_graph, run, POLICIES
SETS=[("chain","chain",0.0),("tree","maze",0.0),("sparse","maze",0.1),("some","maze",0.25),("many","maze",0.5),("grid","maze",1.0)]
P={"nearest":("Nearest frontier",{}),"threshold":("Threshold closure",{"var_trigger":2.0}),"ours":("Uncertainty-aware (ours)",{"gamma":0.1,"lam":0.02})}
out=[]
for key,kind,rho in SETS:
  seeds=[22,0,1,2,3,4,5,6] if key=="some" else list(range(8))
  for sd in seeds:
    G,s=make_graph(kind,rho=rho,seed=sd)
    for q in [0.05,0.2]:
      for pk,(pn,kw) in P.items():
        sim=run(G,s,POLICIES[pn],q=q,noise_seed=1000+sd,**kw)
        out.append(dict(set=key,seed=sd,q=q,pol=pk,err=sim.map_error(),dist=sim.dist,ok=sim.closures_ok,rej=sim.closures_rejected))
json.dump(out,open("demo/py_ref.json","w"))
print(len(out))
