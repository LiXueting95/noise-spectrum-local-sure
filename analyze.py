"""Reduce the saved maps. Does not use photographs, torch or a model."""
import numpy as np
import pandas as pd
from pathlib import Path
from experiment import BANK, FIELDS, PROBES
from metrics import coarsen, evaluate, psnr

ROOT = Path('results')
BANKS = {'all':slice(None),'classical':slice(0,8),'neural':slice(8,None)}
LABELS = ['White','Horizontal','Isotropic','Quadrants','Ramp']


def get_map(field,rep):
    with np.load(ROOT/f'{field}_{rep}.npz',allow_pickle=False) as a:
        assert tuple(a['bank'])==BANK and tuple(a['probes'])==PROBES
        z = a['stats']
        assert z.shape==(80,6,13,8,8) and np.isfinite(z).all()
        assert sum('BSD68' in s for s in a['files'][:68])==68
        return z.astype(float)


def compute(fields=FIELDS):
    records, errors, fixed = [], [], []
    for field in fields:
        for r in range(3):
            for i,d in enumerate(get_map(field,r)):
                tag = dict(field=field,rep=r,image=i,dataset='BSD68' if i<68 else 'Set12')
                fixed.append(dict(**tag,**dict(zip(BANK,psnr(d[0].mean((-2,-1)))))))
                for bank,which in BANKS.items():
                    for side in ([16,32,64,128] if bank=='all' else [32]):
                        grouped = coarsen(d[:,which],side//16)
                        truth = grouped[0]
                        row = dict(**tag,bank=bank,side=side,oracle=psnr(truth.min(0).mean()))
                        for p,score in zip(PROBES,grouped[1:]):
                            val,regret,match = evaluate(truth,score)
                            row.update({p:val,p+'_gap':regret,p+'_hit':100*match})
                            if bank=='all' and side==32:
                                # Bias of the contrast to identity. Constants cancel.
                                diff = (score-score[0])-(truth-truth[0])
                                for key,j in [('g125',2),('ffd25',9)]:
                                    errors.append(dict(**tag,probe=p,candidate=key,
                                        bias=diff[j].mean(),mae=np.abs(diff[j]).mean()))
                        records.append(row)
    return pd.DataFrame(records),pd.DataFrame(errors),pd.DataFrame(fixed)


def paired(df):
    rows = []
    for f,rows_f in df.groupby('field',sort=False):
        by_image = rows_f.groupby('image')[list(PROBES)].mean()
        assert len(by_image)==80
        rng = np.random.default_rng(271828)
        samples = rng.integers(0,80,size=(10000,80))
        for p in PROBES[:-1]:
            delta = (by_image.pair-by_image[p]).to_numpy()
            lo,hi = np.quantile(delta[samples].mean(1),[.025,.975])
            rows.append(dict(field=f,vs=p,gain=delta.mean(),low=lo,high=hi,
                             wins=(delta>0).sum(),losses=(delta<0).sum()))
    return pd.DataFrame(rows)


def main():
    allruns,bias,fixed = compute()
    stress = pd.read_csv(ROOT/'stress.csv')
    assert len(stress)==3600 and not stress.isna().any().any()
    assert not stress.duplicated(['field','sigma','image','rep']).any()
    primary = allruns.query("bank=='all' and side==32").copy()
    assert len(primary)==1200
    assert all((primary[p+'_gap']>=-1e-8).all() for p in PROBES)
    cross = allruns.query("bank=='classical'").merge(stress.query('sigma==25'),
        on=['field','image','rep'],suffixes=('_main','_rerun'),validate='one_to_one')
    for name in ('white','pair','globalFFT','blockFFT'):
        assert np.max(np.abs(cross[name+'_main']-cross[name+'_rerun']))<1e-4
    primary['ffd25'] = fixed['ffd25'].to_numpy()
    ci = paired(primary)
    items = {'runs':allruns,'fixed':fixed,'score_errors':bias,'contrasts':ci,
             'main':primary,'seed_means':primary.groupby(['field','rep'],sort=False).mean(numeric_only=True).reset_index(),
             'sensitivity':stress.drop(columns=['rep','image']).groupby(['field','sigma']).mean().reset_index()}
    for name,df in items.items():
        df.to_csv(ROOT/f'{name}.csv',index=False,float_format='%.8f')
    print(primary.groupby('field',sort=False)[['ffd25',*PROBES,'oracle','pair_hit']].mean().round(4))
    print(ci.round(4).to_string(index=False))
    print('Cross-checked 1200 classical-only runs against the separate sensitivity sweep.')


if __name__=='__main__':
    main()
