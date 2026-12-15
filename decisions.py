"""Inspect which strengths are selected and summarize the shared-pair check."""
import numpy as np
import pandas as pd
from experiment import blocks, BANK, PROBES
from analyze import ROOT, get_map
from metrics import coarsen
from tables import save, vals


def summarize():
    z = np.concatenate([get_map('quadrants',r) for r in range(3)])
    k = coarsen(z,2).argmin(axis=2)
    counts = []
    for name,a in zip(('oracle',*PROBES),k.transpose(1,0,2,3)):
        u = blocks(a,2).transpose(1,2,0,3,4).reshape(4,-1)
        for field,indices in zip(('W','H','V','I'),u):
            assert len(indices)==960
            counts.append([name,field,*np.bincount(indices,minlength=len(BANK))])
    df = pd.DataFrame(counts,columns=['probe','region',*BANK])
    df.to_csv(ROOT/'decisions.csv',index=False)
    sub = pd.read_csv(ROOT/'reuse.csv')
    rows = []
    for name,g in sub.groupby('field'):
        for j,a in g.groupby('rep'):
            rows.append([name.capitalize() if not j else '',str(j)]+
                vals(a.mean(numeric_only=True),['globalFFT','blockFFT','pair','roll64'],3))
    save('reuse',rows)


if __name__=='__main__':
    summarize()
