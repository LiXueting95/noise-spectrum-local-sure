"""Create the vector plots and the reproducibly selected visual examples."""
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR',str(Path('.mpl').resolve()))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from experiment import observation, maps, FILES, get_model, reduce_maps, PROBES, FIELDS
from metrics import psnr
from analyze import LABELS, ROOT

FIG = Path('figures')
BLUE = '#234E7A'
GREEN = '#007E73'
RED = '#BC4D23'
INK = '#17293A'
MUTE = '#587085'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':8.7,
    'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':MUTE,
    'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,
    'xtick.color':INK,'ytick.color':INK,'xtick.major.width':.5,'ytick.major.width':.5,
    'xtick.major.size':2,'ytick.major.size':2,'pdf.fonttype':42,'ps.fonttype':42})


def save(fig,name):
    fig.savefig(FIG/(name+'.pdf'),dpi=300,bbox_inches='tight',pad_inches=.025,
                metadata={'CreationDate':None,'Creator':'Matplotlib'})
    plt.close(fig)


def hero():
    # Measure the average of one-step horizontal and vertical products,
    # normalized by the known variance. Omit wraparound edges.
    z = np.stack([observation(i,r,'quadrants')[2][[4,2,3]] for i in range(80) for r in range(3)])
    h = (z[:,:,:-1,:-1]*(z[:,:,1:,:-1]+z[:,:,:-1,1:])/(2*625)).mean(0)
    cm = LinearSegmentedColormap.from_list('teal',['#FAF8EF','#A6DCD4','#288C89','#083850'])
    fig = plt.figure(figsize=(3.35,2.55))
    g=fig.add_gridspec(2,3,wspace=.06,hspace=.09,left=0,right=1,top=.92,bottom=.075)
    for i,label in enumerate(['Pair','Global','Block']):
        ax=fig.add_subplot(g[0,i])
        ax.imshow(z[0,i],vmin=-65,vmax=65,cmap='gray',interpolation='nearest')
        ax.axis('off')
        ax.set_title(label,pad=3,weight='bold')
        ax=fig.add_subplot(g[1,i])
        im=ax.imshow(h[i],vmin=0,vmax=.7,cmap=cm,interpolation='nearest')
        ax.axis('off')
    bar=fig.colorbar(im,cax=fig.add_axes([.50,-.005,.485,.031]),orientation='horizontal',ticks=[0,.35,.70])
    bar.ax.tick_params(labelsize=7,pad=1.5)
    bar.outline.set_visible(False)
    fig.text(.012,-.008,'Neighbor correlation',fontsize=7.6)
    save(fig,'spectrum')


def mechanism():
    df=pd.read_csv(ROOT/'projection.csv')
    fig,ax=plt.subplots(figsize=(3.35,1.85))
    ax.axhline(0,color='#8DA1AC',lw=.7)
    for j,(name,c,label) in enumerate([('white',BLUE,'White'),('globalFFT',RED,'Global'),('pair',GREEN,'Pair')]):
        u=df[df.probe==name]
        xx=np.arange(4)+(j-1)*.23
        ax.bar(xx,u.expected,width=.207,color=c,alpha=.75,label=label)
        ax.scatter(xx,u.measured,marker='o',s=13,edgecolor=INK,linewidth=.8,facecolor='white',zorder=5)
    ax.set_xticks(range(4),['White','Horiz.','Vert.','Isotropic'])
    ax.set_ylabel('Contrast bias (intensity²)')
    ax.set_yticks([-400,-200,0,200])
    ax.set_ylim(-460,225)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.38,color='#CAD7DC')
    h,l=ax.get_legend_handles_labels()
    ax.legend(h+[Line2D([0],[0],marker='o',markersize=4,color=INK,markerfacecolor='white',ls='')],
              l+['Measured'],ncol=4,loc='lower center',bbox_to_anchor=(.50,1.01),fontsize=7.2,
              columnspacing=.9,handlelength=1,handletextpad=.3,frameon=False)
    save(fig,'mechanism')


def scales():
    df=pd.read_csv(ROOT/'runs.csv').query("bank=='all'")
    fig,axes=plt.subplots(1,2,figsize=(3.5,1.76),sharey=True)
    for ax,field in zip(axes,['quadrants','ramp']):
        v=df[df.field==field].groupby('side').mean(numeric_only=True)
        for k,c,m,s,label in [('oracle',INK,'','--','Oracle'),('pair',GREEN,'o','-','Pair'),
                              ('globalFFT',RED,'s','-','Global'),('white',BLUE,'^','-','White')]:
            ax.plot(np.arange(4),v[k],color=c,marker=m,lw=1.25,ms=3.1,ls=s,label=label)
        ax.set_xticks(np.arange(4),[16,32,64,128])
        ax.set_xlabel('Tile side (px)',labelpad=2)
        ax.set_title(field.capitalize(),pad=4,weight='bold',fontsize=8)
        ax.grid(axis='y',color='#CAD7DC',lw=.4)
    axes[0].set_ylabel('PSNR (dB)',labelpad=2)
    axes[0].legend(ncol=4,loc='lower left',bbox_to_anchor=(-.27,1.09),
                   handlelength=1.35,columnspacing=.85,handletextpad=.35,frameon=False,fontsize=7.4)
    save(fig,'tiles')


def examples():
    df=pd.read_csv(ROOT/'main.csv')
    net=get_model()
    fig,axes=plt.subplots(2,5,figsize=(7.05,3.15))
    fig.subplots_adjust(left=.025,right=1,top=.93,bottom=.05,wspace=.038,hspace=.21)
    for row,(field,ref) in enumerate([('quadrants','globalFFT'),('white','ffd25')]):
        sub=df[df.field==field].copy()
        delta=sub.pair-sub[ref]
        # Closest observation to median gain or the single largest white-field loss.
        idx=(delta-delta.median()).abs().idxmin() if row==0 else delta.idxmin()
        a=sub.loc[idx]
        i,r=int(a.image),int(a.rep)
        x,y,p=observation(i,r,field)
        outputs,s=maps(y,p,net)
        def select(probe):
            tile=reduce_maps(s[PROBES.index(probe)],32).argmin(0)
            ids=tile.repeat(32,axis=0).repeat(32,axis=1)
            return np.take_along_axis(outputs,ids[None],axis=0)[0]
        zs=[x,y,outputs[9],select('globalFFT'),select('pair')]
        print(field,FILES[i],r,delta.loc[idx],delta.median(),flush=True)
        for col,(k,label,z) in enumerate(zip(['clean','raw','ffd25','globalFFT','pair'],
                                          ['Reference','Noisy','Fixed 25','Global','Pair'],zs)):
            ax=axes[row,col]
            ax.imshow(z,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row==0:
                ax.set_title(label,weight='bold',pad=3,color=GREEN if col==4 else INK)
            if col==0:
                desc=field.capitalize()
            else:
                value=psnr(np.mean((z-x)**2,dtype=np.float64))
                if col>=2:
                    assert abs(value-a[k])<.001
                desc=f'{value:.2f} dB'
            ax.set_xlabel(desc,labelpad=2.8,fontsize=8)
    save(fig,'examples')


if __name__=='__main__':
    FIG.mkdir(exist_ok=True)
    hero()
    mechanism()
    scales()
    examples()
