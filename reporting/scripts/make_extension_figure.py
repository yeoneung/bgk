"""Saved-data figure for independent composition and Fourier energy prediction."""
from pathlib import Path
import json,os
os.environ.setdefault('SOURCE_DATE_EPOCH','1796342400')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
def main():
    d=ROOT/'data/extension';p=json.loads((d/'report.json').read_text());cc=p['cells']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':180})
    fig,ax=plt.subplots(figsize=(6.5,3.5),layout='constrained')
    for mode,color in [('plain','#aa4433'),('anchored','#227755')]:
        for fit in range(3):
            xx=[];yy=[]
            for t in [1,2,5,10]:
                rr=[q for q in cc if q['role']=='composition' and q['rate']==20 and q['time']==t and q['mode']==mode and q['fit']==fit]
                xx.append(t);yy.append(max(q['law'] for q in rr) if all(q['finite'] for q in rr) else np.nan)
            ax.plot(xx,yy,marker=['o','s','^'][fit],lw=1,alpha=.85,color=color,label=(mode.capitalize()+' composition') if fit==0 else None)
    ax.axhline(1,color='.4',lw=.8,ls='--');ax.set(xlabel='Physical time',ylabel='Max. normalized distributional distance',title='Temporal reuse, rate 20',xticks=[1,2,5,10]);ax.legend(frameon=False)
    fig.savefig(ROOT/'assets/fig07_anchored_composition.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(ROOT/'assets/fig07_anchored_composition.png');plt.close(fig)
    with np.load(d/'figure-energy-input.npz') as z:
        ref=z['reference'];a=z['A'];dd=z['D20']
    grid=np.linspace(0,1,250);modes=np.array([(1,0,0),(0,1,0),(0,0,1),(2,0,0),(0,2,0),(0,0,2),(1,1,0),(1,0,1),(0,1,1)])
    phase=2*np.pi*grid[:,None]*modes[:,0][None,:];keep=(modes[:,1:]==0).all(1)
    basis=np.column_stack([np.ones(len(grid)),np.sqrt(2)*np.cos(phase)*keep,-np.sqrt(2)*np.sin(phase)*keep])
    fig,ax=plt.subplots(figsize=(6.5,3.5),layout='constrained')
    for coeff,label,color in [(ref,'Reference','black'),(a,'A','#5577aa'),(dd,'D','#227755')]:ax.plot(grid,basis@(coeff*np.sqrt(19)),label=label,color=color,lw=1.6)
    ax.set(xlabel='Slab coordinate',ylabel='Dimensionless energy projection',title='Mean energy, collision lag 2');ax.legend(frameon=False)
    fig.savefig(ROOT/'assets/fig08_field_means.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(ROOT/'assets/fig08_field_means.png');plt.close(fig)
if __name__=='__main__':main()
