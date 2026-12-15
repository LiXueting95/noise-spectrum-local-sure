"""Regenerate every numeric table body from the CSV files."""
from pathlib import Path
import pandas as pd
from analyze import FIELDS, LABELS, ROOT, PROBES, BANK

TARGET = Path('tables')


def save(name,rows):
    lines = [' & '.join(row)+r' \\' for row in rows]
    (TARGET/(name+'.tex')).write_text('\n'.join(lines)+'\n')


def vals(a,cols,n=2):
    return [f'{a[k]:.{n}f}' for k in cols]


def create():
    TARGET.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT/'main.csv')
    fixed = pd.read_csv(ROOT/'fixed.csv').groupby('field')[list(BANK)].mean()
    m = df.groupby('field').mean(numeric_only=True)
    r = pd.read_csv(ROOT/'runs.csv').groupby(['field','bank','side']).mean(numeric_only=True)
    d = df.groupby(['field','dataset']).mean(numeric_only=True)
    ss = df.groupby(['field','rep']).mean(numeric_only=True).groupby('field').std()
    c = pd.read_csv(ROOT/'contrasts.csv').set_index(['field','vs'])
    u = pd.read_csv(ROOT/'sensitivity.csv').set_index(['field','sigma'])
    a,b,s,t,v,w,q,extra,sub = [[] for _ in range(9)]
    for k,(f,l) in enumerate(zip(FIELDS,LABELS)):
        z = m.loc[f]
        a.append([l,f'{z.ffd25:.2f}',f'{fixed.loc[f].max():.2f}']+
                 vals(z,['white','globalFFT','blockFFT','simulator'],3)+
                 [r'\textbf{%.3f}'%z.pair,f'{z.oracle:.3f}',f'{z.pair_gap:.3f}',f'{z.pair_hit:.1f}'])
        b.append([l]+[r'%.3f $[%.3f, %.3f]$'%(g.gain,g.low,g.high)
                      for g in [c.loc[(f,n)] for n in ('white','globalFFT','blockFFT','simulator')]])
        s.append([l]+[f'{z[p]:.3f}'+r'$\pm$'+f'{ss.loc[f,p]:.3f}' for p in PROBES])
        t.append([l]+vals(r.loc[(f,'classical',32)],['globalFFT','pair'],3)
                     +vals(r.loc[(f,'neural',32)],['globalFFT','pair'],3))
        v.append([l]+[f'{r.loc[(f,"all",side)].pair:.3f}' for side in [16,32,64,128]])
        for sig in (15,25,40):
            w.append([l if sig==15 else '',str(sig)]+vals(u.loc[(f,sig)],
                 ['white','pair','two','four','reuse','low','high','roll32','roll64','globalFFT','blockFFT','step0.001','step0.1']))
        for ds in ('BSD68','Set12'):
            q.append([l if ds=='BSD68' else '',ds]+vals(d.loc[(f,ds)],['ffd25',*PROBES,'oracle'],3))
        for side in (16,32,64,128):
            extra.append([l if side==16 else '',str(side)]+vals(r.loc[(f,'all',side)],[*PROBES,'oracle'],3))
        for bank in ['classical','neural']:
            sub.append([l if bank=='classical' else '',bank.capitalize()]+vals(r.loc[(f,bank,32)],[*PROBES,'oracle'],3))
    for key,rows in zip(('main','ci','sd','banks','sizes','stress','dataset','extra','sub'),[a,b,s,t,v,w,q,extra,sub]):
        save(key,rows)
    labels=['Input','$G_{0.65}$','$G_{1.25}$','$G_{2.25}$','$G_x$','$G_y$','$L_{18}$','$L_{35}$']+['F'+str(n) for n in (15,25,40,60,75)]
    save('fixed',[[l]+[f'{fixed.loc[f,p]:.2f}' for f in FIELDS] for p,l in zip(BANK,labels)])
    save('hits',[[l]+vals(m.loc[f],[p+'_hit' for p in PROBES],1) for f,l in zip(FIELDS,LABELS)])


if __name__=='__main__':
    create()
