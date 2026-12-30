"""Test 32 seed 7, 500K: Q of lifting vs the actor action, and n lifts then actor / pi_H.

    PYTHONPATH=.:scripts .venv/bin/python scripts/jam_critic.py
"""
from jam_escape import *
e,m=mk(500000); g=G**np.arange(50); rows=[]
for i in range(10):
    O,U,R,ok=ro(e,m,50000+i); s=torch.as_tensor(O[T])[None]
    q=lambda a:m.critic.q1_forward(s,torch.as_tensor(np.asarray(a,np.float32))[None]).item()
    r=[]
    with torch.no_grad():
        for a in (U[T],(0,0,0),(0,0,.5),(0,0,1)): r+= [q(a), q(a)-np.square(a).mean()]
    for n in (1,2,3,5):   # n lifts then back to the actor / then pi_H
        for after in ("actor","hand"):
            x=ro(e,m,50000+i,lambda k,o,u:np.array([0,0,1.]) if k<n else (u if after=="actor" else np.zeros(3)))
            r+=[(g*x[2][T:]).sum(),x[3]]
    rows.append(r)
a=np.mean(rows,0).round(2)
print("Q, Q-L2: actor",a[0:2],"zero",a[2:4],"up.5",a[4:6],"up1",a[6:8])
print("critic up1>actor in",sum(r[6]>r[0] for r in rows),"of 10")
j=8
for n in (1,2,3,5):
    for w in ("actor","hand"): print("lift",n,"then",w,"ret,ok",a[j:j+2]); j+=2
