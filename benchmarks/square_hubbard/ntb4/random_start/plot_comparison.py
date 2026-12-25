import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
p=Path(__file__).resolve().parent
read=lambda f: json.loads((p/f).read_text(encoding="utf-8-sig"))
raw=read("scores.json")["states"]; e=read("projected_energy.json");f=read("projected_fidelity.json")
audit=read("projected_385_audit.json"); f[str(audit["step"])]=audit["fidelity"]
phys=read("../network4_trace.json");ref=read("../network4_audit.json")["ed_energy_per_site"]
fig,ax=plt.subplots(1,3,figsize=(11.8,3.85),layout="constrained")
datasets=[([int(k) for k in raw],[r["energy"] for r in raw.values()],"Random start | 64 determinants","VMC update"),
          ([r["iteration"] for r in e],[r["energy"] for r in e],"After projection | same run","Projected update"),
          ([r["round"] for r in phys],[r["energy_per_site"] for r in phys],"Physical seed | 256 determinants","Optimization round")]
for a,(x,y,title,xlabel) in zip(ax,datasets):
    a.plot(x,np.array(y)-ref,color="#15677a",lw=2,marker="o" if len(x)<20 else None,ms=3)
    a.set(yscale="log",ylabel="Energy above ED per site (t)",xlabel=xlabel,title=title)
    a.grid(axis="y",alpha=.25,which="both")
fig.savefig(p/"comparison.png",dpi=165)
