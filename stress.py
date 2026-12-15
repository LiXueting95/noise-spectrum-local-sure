"""Cheap calibration stress tests on the eight non-neural candidates."""
from pathlib import Path
import csv
import numpy as np
from experiment import FIELDS, FILES, calibration, observation, maps
from metrics import coarsen, evaluate


def stress(i,r,field,sigma):
    x,y,p = observation(i,r,field,sigma)
    a = p[-1]
    # Independent of every target, identical across the 80 photographs for a repetition.
    fixed = calibration(np.random.default_rng([4771,r,FIELDS.index(field),sigma]),field,sigma)
    g = np.random.default_rng([8821,i,r,FIELDS.index(field),sigma])
    extra = [calibration(g,field,sigma) for _ in range(3)]
    z = np.stack([p[0],a,*extra,fixed,.75*a,1.25*a,np.roll(a,32,axis=1),
                  np.roll(a,64,axis=1),p[2],p[3]])
    f,score = maps(y,z)
    t = coarsen((f-x)**2,32)
    s = coarsen(score,32)
    choices = dict(white=s[0],pair=s[1],two=s[1:3].mean(0),four=s[1:5].mean(0),
                   reuse=s[5],low=s[6],high=s[7],roll32=s[8],roll64=s[9],
                   globalFFT=s[10],blockFFT=s[11])
    for h in (.001,.1):
        _,v = maps(y,a[None],step=h)
        choices[f'step{h}'] = coarsen(v[0],32)
    return {k:round(evaluate(t,v)[0],7) for k,v in choices.items()}


if __name__=='__main__':
    target = Path('results/stress.csv')
    with target.open('w',newline='') as f:
        writer = None
        for field in ('horizontal','isotropic','quadrants','ramp','white'):
            for sigma in (15,25,40):
                for r in range(3):
                    for i,file in enumerate(FILES):
                        row = dict(field=field,sigma=sigma,rep=r,image=i)
                        row.update(stress(i,r,field,sigma))
                        if writer is None:
                            writer = csv.DictWriter(f,fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                f.flush()
                print(field,sigma,flush=True)
