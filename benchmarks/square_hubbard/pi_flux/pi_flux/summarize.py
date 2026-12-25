import csv,json
from pathlib import Path
import numpy as np
from measure import orbitals

root=Path(__file__).resolve().parents[1]/"results"
groups={}
for f in sorted((root/"production").glob("*.json")):
    data=json.loads(f.read_text());groups.setdefault((data["L"],data["shell"]),[]).append(data)
rows=[]
for (L,shell),ds in sorted(groups.items()):
    n=L**2; vals=np.concatenate([d["m2_chain"] for d in ds])
    mean=vals.mean()
    def energy(m):return -2*m/(n*(24+np.sqrt(576+4*m)))
    se=(len(vals)-1)**.5*energy((vals.sum()-vals)/(len(vals)-1)).std()
    alpha=2/(24+np.sqrt(576+4*mean))
    row=dict(L=L,shell=shell,bare=ds[0]["bare_energy"],single=0.,alpha=alpha,energy=energy(mean),se=se,
             chains=len(vals),first_half=np.mean([d["half_energies"][0] for d in ds]),second_half=np.mean([d["half_energies"][1] for d in ds]))
    R,_,_,_=orbitals(L,shell)
    K=np.fft.fft2(R.reshape(L,L,n//2),axes=(0,1),norm="ortho").reshape(n,n//2)
    np.testing.assert_allclose(K.conj().T@K,np.eye(n//2),atol=1e-12)
    xy=np.array(np.divmod(np.arange(n),L)).T
    ck=np.cos(2*np.pi*xy/L)
    eps=-2*ck.sum(1)-np.sqrt(8)*ck.prod(1)
    np.testing.assert_allclose(6+2*(eps[:,None]*abs(K)**2).sum()/n,row["bare"],atol=1e-12)
    np.savez_compressed(root/"states"/f"L{L}_{shell}.npz",orbitals_k=K,k_indices=xy,alpha=alpha,
        U=24.,t2=2**-.5,t=1.,L=L,ansatz="(1-alpha*T) P_single |Phi_pi>",shell=shell)
    print(row);rows.append(row)
with (root/"pi_flux.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
