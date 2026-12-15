"""Post-plan check with one common calibration per field and repetition."""
import csv
import numpy as np
from experiment import FIELDS, FILES, calibration, observation, get_model, maps, phase, noise
from analyze import ROOT, get_map
from metrics import coarsen, evaluate


def run():
    net = get_model()
    rows = []
    for field in ('quadrants','ramp'):
        for r in range(3):
            rng = np.random.default_rng([4771,r,FIELDS.index(field),25])
            p = calibration(rng,field,25)
            w = noise(rng,'white')
            probes = np.stack([p,phase(p,w,128),phase(p,w,32),np.roll(p,64,axis=1)])
            previous = get_map(field,r)
            for i in range(len(FILES)):
                x,y,_ = observation(i,r,field)
                f,score = maps(y,probes,net)
                t = coarsen((f-x)**2,32)
                # Numerical tolerance allows different batch layouts.
                np.testing.assert_allclose(t,coarsen(previous[i,0],2),rtol=1e-4,atol=.02)
                row = dict(field=field,rep=r,image=i)
                for k,s in zip(('pair','globalFFT','blockFFT','roll64'),coarsen(score,32)):
                    row[k]=evaluate(t,s)[0]
                rows.append(row)
            print(field,r,len(rows),flush=True)
    with (ROOT/'reuse.csv').open('w',newline='') as fh:
        w = csv.DictWriter(fh,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    run()
