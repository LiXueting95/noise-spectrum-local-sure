"""Display every photo-level paired difference and how calibration affects decisions."""
from figures import *


def plot():
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.08,2.23),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(wspace=.37)
    main=pd.read_csv(ROOT/'main.csv')
    for j,f in enumerate(FIELDS):
        a=main[main.field==f].groupby('image').mean(numeric_only=True)
        v=(a.pair-a.globalFFT).to_numpy()
        y=j+np.random.default_rng(864).uniform(-.21,.21,len(v))
        ax.scatter(v,y,s=8,alpha=.5,color=GREEN if j>=3 else BLUE,linewidths=0)
        ax.plot([v.mean()],[j],marker='D',ms=4.5,color=INK,mec='white',mew=.55)
        print(f,'median, range',np.median(v),np.min(v),np.max(v))
    ax.set_yticks(range(5),LABELS)
    ax.invert_yaxis()
    ax.axvline(0,color=INK,ls=':',lw=.65,zorder=0)
    ax.set_xlabel('Pair minus Global (dB)')
    ax.set_title('(a) Difference per photograph',pad=8,weight='bold')
    ax.grid(axis='x',color='#d6dcdf',lw=.4)
    df=pd.read_csv(ROOT/'decisions.csv')
    for j,(name,c,label) in enumerate([('globalFFT',RED,'Global'),('pair',GREEN,'Pair'),('oracle',MUTE,'Oracle')]):
        freq=df[df.probe==name].ffd25/9.6
        bx.bar(np.arange(4)+(j-1)*.255,freq,width=.232,color=c,label=label)
    bx.set_xticks(np.arange(4),['White','Horiz.','Vert.','Isotropic'])
    bx.set_ylabel('Tiles selecting F25 (%)')
    bx.set_title('(b) Choice by quadrant',pad=8,weight='bold')
    bx.grid(axis='y',color='#d6dcdf',lw=.4)
    bx.set_axisbelow(True)
    bx.set_ylim(0,101)
    bx.legend(frameon=False,ncol=1,fontsize=7.3,loc='upper right',handlelength=1.2,borderpad=.1)
    FIG.mkdir(exist_ok=True)
    save(fig,'distribution')


if __name__=='__main__':
    plot()
