"""Check the result schema, oracle, critical signs, and out-of-sample files."""
import numpy as np
import pandas as pd
from analyze import ROOT, PROBES, FIELDS, BANK, get_map
from metrics import psnr


def verify():
    main = pd.read_csv(ROOT/'main.csv')
    fixed = pd.read_csv(ROOT/'fixed.csv')
    stress = pd.read_csv(ROOT/'stress.csv')
    reuse = pd.read_csv(ROOT/'reuse.csv')
    for df,n,keys in [(main,1200,[]),(fixed,1200,[]),(stress,3600,['sigma']),(reuse,480,[])]:
        assert len(df)==n and not df.isna().any().any()
        assert not df.duplicated(['image','rep','field']+keys).any()
    assert main.groupby('field').size().eq(240).all()
    assert (main.dataset=='BSD68').sum()==1020
    assert reuse.groupby(['field','rep']).size().eq(80).all()
    assert set(reuse.field)=={'quadrants','ramp'}
    # Direct re-aggregation without calling the selection/tiling functions.
    for f in FIELDS:
        for rep in range(3):
            st = get_map(f,rep)
            truth = st[:,0].reshape(80,len(BANK),4,2,4,2).mean((3,5))
            vals = {'oracle': psnr(truth.min(axis=1).mean((1,2)))}
            for j,key in enumerate(PROBES):
                score = st[:,j+1].reshape(80,len(BANK),4,2,4,2).mean((3,5))
                ids = np.argmin(score,axis=1)
                mse = sum(truth[:,k]*(ids==k) for k in range(len(BANK))).mean((1,2))
                vals[key] = psnr(mse)
            data = main[(main.field==f)&(main.rep==rep)].sort_values('image')
            for k,v in vals.items():
                np.testing.assert_allclose(data[k],v,rtol=0,atol=1.e-7)
    assert (main.oracle>=main.ffd25-1.e-7).all()
    assert (main.oracle>=main[list(PROBES)].max(axis=1)-1.e-7).all()
    for f in ('quadrants','ramp'):
        z=main[main.field==f].groupby('image').mean(numeric_only=True)
        print(f,'Pair - Global',round((z.pair-z.globalFFT).mean(),5),'dB, wins',sum(z.pair>z.globalFFT))
    print('PASS: row counts, unique keys, subset sizes, re-aggregated PSNR, oracle bounds')


if __name__=='__main__':
    verify()
