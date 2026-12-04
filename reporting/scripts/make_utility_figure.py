"""Saved-array vector figure for physical uncertainty and clean query timings."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def main():
    u=json.loads((ROOT/'data/utility-results.json').read_text());cases=json.loads((ROOT/'data/utility/cases.json').read_text())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),gridspec_kw={'width_ratios':[1.2,1]})
    ax=axes[0];cc=[c for c in cases if c['regime']=='joint_transfer'];ax.axhline(1,color='black',ls='--',lw=.8,label='Reference')
    for sd,color in enumerate(['#2166ac','#56B4E9','#4d9221']):
        rr=[next(q for q in u['calibration'] if q['case']==c['id'] and q['model']==f'A_seed{sd}' and q['metric']=='energy_drift') for c in cc];y=np.array([q['ratio'] for q in rr])
        ax.errorbar(np.arange(9)+(sd-1)*.16,y,yerr=np.array([[q['ratio']-q['lower05'] for q in rr],[q['upper95']-q['ratio'] for q in rr]]),fmt='o',ms=3,color=color,elinewidth=.7,label=f'A model {sd+1}')
    rr=[next(q for q in u['calibration'] if q['case']==c['id'] and q['model']=='GC_exact' and q['metric']=='energy_drift') for c in cc]
    ax.plot(np.arange(9),[q['ratio'] for q in rr],'s',ms=3.5,color='#b2182b',label='Exact GC');ax.axhline(0,color='#888888',ls=':',label='Fixed moments')
    ax.set_xticks(np.arange(9),['F1','F2','F3','C1','C2','C3','S1','S2','S3']);ax.set_ylabel(r'$\mathbb{E}[(K_t-K_0)^2]$: model / reference');ax.set_title('(a) Physical energy uncertainty\n'+r'$N=1024$, $\lambda=10$',fontsize=11);ax.grid(axis='y',alpha=.15);ax.legend(ncol=3,fontsize=8.5,loc='upper center',bbox_to_anchor=(.5,-.24));ax.set_ylim(-.08,max(1.6,ax.get_ylim()[1]))
    ax=axes[1];methods=['CPU1','CPU8','CPU16','GPU64'];colors=['#bbbbbb','#999999','#666666','#2166ac']
    for i,method in enumerate(methods):
        ys=[];low=[];high=[]
        for regime in ['joint_transfer','composed_lambda5']:
            tt=[q['median_seconds'] for q in u['timings'] if q['regime']==regime and q['method']==method];med=float(np.median(tt));ys.append(med);low.append(med-min(tt));high.append(max(tt)-med)
        ax.bar(np.arange(2)+(i-1.5)*.19,ys,.18,color=colors[i],label={'CPU1':'CPU: 1 worker','CPU8':'CPU: 8 workers','CPU16':'CPU: 16 workers','GPU64':'GPU: operator'}[method],yerr=np.array([low,high]),error_kw={'lw':.7,'capsize':2})
    ax.set_yscale('log');ax.set_ylabel('Complete query time (s)');ax.set_xticks([0,1],['N=1024, rate 10\nOne transition','N=256, rate 5\n15 transitions']);ax.set_title('(b) Complete query cost',fontsize=11);ax.grid(axis='y',alpha=.15);ax.legend(fontsize=8.5,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.24))
    fig.tight_layout();(ROOT/'assets').mkdir(exist_ok=True)
    fig.savefig(ROOT/'assets/fig06_query_value.pdf',bbox_inches='tight',metadata={'CreationDate':None});fig.savefig(ROOT/'assets/fig06_query_value.png',bbox_inches='tight',dpi=220);plt.close(fig)
    print('Independent physical-observable/query-value figure generated.',flush=True)

if __name__=='__main__':main()
