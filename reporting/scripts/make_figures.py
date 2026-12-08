"""Vector figures drawn from the archived cells and the exact recorded field priors."""
from pathlib import Path
import json, hashlib, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/consolidated';ASSETS=ROOT/'assets'
BLUE='#2166ac';RED='#b2182b';GREEN='#4d9221';GRAY='#777777'
plt.rcParams.update({'font.size':10.5,'axes.titlesize':11,'axes.labelsize':10.5,'legend.fontsize':9,'xtick.labelsize':9,'ytick.labelsize':9,
                     'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42})


def read(name):return json.loads((DATA/name).read_text(encoding='utf-8'))


def save(fig,name):
    fig.savefig(ASSETS/(name+'.pdf'),bbox_inches='tight',metadata={'CreationDate':None})
    fig.savefig(ASSETS/(name+'.png'),bbox_inches='tight',dpi=220)
    plt.close(fig)


def architecture():
    fig,ax=plt.subplots(figsize=(11.2,3.15));ax.set_xlim(-.1,12.1);ax.set_ylim(0,3.6);ax.axis('off')
    def box(x,y,w,h,text,color='#eef3f8'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.06',facecolor=color,edgecolor='#345',lw=.9))
        label=ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=12)
        fig.canvas.draw()
        width=ax.transData.transform((x+w-.06,y))[0]-ax.transData.transform((x+.06,y))[0]
        while label.get_window_extent().width>width:
            label.set_fontsize(label.get_fontsize()-.25)
            assert label.get_fontsize()>=10
            fig.canvas.draw()
    def arrow(a,b,style='-',color='#345'):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,color=color,lw=1.1,linestyle=style))
    box(.05,1.3,1.65,1.05,'Input cloud $Z$\n$N,\\lambda,h$')
    box(2.25,1.2,2.15,1.25,'Cloud encoder\nlocal moments\nmean pooling')
    box(5.1,1.2,2.1,1.25,'Conditional flow\nparticle state $p$\nshared state $q$')
    box(7.9,1.2,2.15,1.25,'Transport residual\nstochastic mean\nand velocity scale')
    box(10.65,1.3,1.25,1.05,'Sampled\ncloud $Z^+$','#e8f1e4')
    for a,b in [((1.76,1.85),(2.19,1.85)),((4.46,1.85),(5.04,1.85)),((7.26,1.85),(7.84,1.85)),((10.11,1.85),(10.59,1.85))]:arrow(a,b)
    box(4.95,2.9,2.4,.48,'Gaussian noise','#f6f0e3');arrow((6.15,2.84),(6.15,2.51))
    ax.text(6.15,.83,'One parameter set across particle counts, rates and composition steps',ha='center',fontsize=11)
    ax.plot([11.25,11.25,.85,.85],[1.24,.42,.42,1.24],color=BLUE,lw=1.1)
    arrow((.85,.42),(.85,1.24),color=BLUE)
    ax.text(6,.12,'Reuse the generated cloud as the next input; draw new noise',ha='center',va='center',color=BLUE,fontsize=11)
    save(fig,'fig01_operator')

def field_priors():
    import importlib.util
    spec=importlib.util.spec_from_file_location('frozen_prior',DATA/'common.py');prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
    families=['fourier3d','bumps','anisotropic','sinusoidalT','checkerT','checker3d','shell','slabsT']
    labels=['Fourier','Gaussian bumps','Anisotropic','Sinusoidal T','Checker T','Checker 3D*','Shell*','Slabs T*']
    fig=plt.figure(figsize=(9.2,6.7),layout='constrained')
    gs=fig.add_gridspec(4,5,width_ratios=[1,1,1,1,.065])
    axes=np.array([[fig.add_subplot(gs[i,j]) for j in range(4)] for i in range(4)])
    density_bar=fig.add_subplot(gs[:2,4]);temperature_bar=fig.add_subplot(gs[2:,4]);meta=[];ims={}
    for j,(fam,label) in enumerate(zip(families,labels)):
        role='illustration';p=prior.field_parameters(fam,role,0);pair=[p['axis'],(p['axis']+1)%3] if fam=='anisotropic' else [0,1]
        fixed=next(k for k in range(3) if k not in pair);value=float(p['centers'][0,fixed]);grid=np.arange(110)/110;xx,yy=np.meshgrid(grid,grid)
        x=np.full((xx.size,3),value);x[:,pair[0]]=xx.ravel();x[:,pair[1]]=yy.ravel();lr,T=prior.fields(fam,x,p)
        for row,a in enumerate([lr,np.log(T)]):
            i=2*(j//4)+row;ax=axes[i,j%4];im=ax.imshow(a.reshape(xx.shape),origin='lower',extent=(0,1,0,1),cmap='RdBu_r',vmin=-1.5 if row==0 else -3,vmax=1.5,rasterized=True);ims[row]=im
            ax.set_xticks([0,1]);ax.set_yticks([0,1]);ax.tick_params(labelsize=9)
            if row==0:ax.set_title(label,fontsize=11)
            if row==1:ax.set_xlabel('$x_'+str(pair[0]+1)+'$')
            if j%4==0:ax.set_ylabel(('Log density' if row==0 else 'Log temperature')+'\n$x_'+str(pair[1]+1)+'$')
            else:ax.set_yticklabels([])
        meta.append(dict(family=fam,role=role,ic=0,slice_axes=pair,fixed_axis=fixed,fixed_value=value,analytic_amplitude=p['a'] if fam.endswith('T') else None))
    fig.colorbar(ims[0],cax=density_bar,label='Log relative density')
    fig.colorbar(ims[1],cax=temperature_bar,label='Log temperature')
    (ROOT/'data/field-slices.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8');save(fig,'fig02_fields')

def transfer(core):
    a=[r for r in core if r['role']=='test' and r['track'].startswith('A_')];gc=[r for r in core if r['role']=='test' and r['track']=='GC'];ns=[64,128,256,512,1024]
    fig,axes=plt.subplots(1,3,figsize=(9.5,3.8),layout='constrained',gridspec_kw={'width_ratios':[1,1.12,1]})
    ax=axes[0]
    for rr,c,label in [(a,BLUE,'Operator: three runs'),(gc,GREEN,'Global collision')]:ax.plot(ns,[max(r['law_ratio'] for r in rr if r['N']==n and r['finite']) for n in ns],'o-',color=c,label=label,ms=4,lw=1.4)
    ax.axhline(1,color='black',ls='--',lw=.8);ax.set_xscale('log',base=2);ax.set_xticks(ns,[str(n)+('*' if n in [128,1024] else '') for n in ns],rotation=25)
    ax.set_xlabel('Particle count (* excluded)');ax.set_ylabel('Worst normalized energy distance');ax.set_title('(a) Transfer across counts');ax.legend(fontsize=8)
    fs=['fourier3d','bumps','sinusoidalT','checker3d','shell','slabsT'];rates=[1,10,20];mat=np.array([[max(r['law_ratio'] for r in a if r['family']==f and r['rate']==rate and r['finite']) for rate in rates] for f in fs])
    ax=axes[1];ax.imshow(mat,cmap='Blues',vmin=0,vmax=max(1,float(mat.max())),aspect='auto')
    for i in range(6):
        for j in range(3):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=10,color='white' if mat[i,j]>.6*max(1,mat.max()) else 'black')
    ax.set_xticks(range(3),['1','10*','20']);ax.set_yticks(range(6),['Fourier','Bumps','Sinusoidal T','Checker 3D*','Shell*','Slabs T*']);ax.set_xlabel('Collision rate (* excluded)');ax.set_title('(b) Worst ratio by class')
    xs=[];ys=[]
    for r in gc:
        rr=[q['law_ratio'] for q in a if q['finite'] and all(q[k]==r[k] for k in ['N','family','rate','time'])];xs.append(r['law_ratio']);ys.append(max(rr))
    ax=axes[2];ax.scatter(xs,ys,c=[GREEN if x>1 else BLUE for x in xs],s=13,alpha=.65,linewidths=0)
    hi=max(1.12,max(xs)*1.05,max(ys)*1.05);ax.plot([0,hi],[0,hi],color=GRAY,ls=':',lw=.8);ax.axhline(1,color='black',ls='--',lw=.8);ax.axvline(1,color='black',ls='--',lw=.8)
    ax.set_xlim(min(-.05,min(xs)-.03),max(1.2,max(xs)*1.05));ax.set_ylim(min(-.05,min(ys)-.03),max(1.12,max(ys)*1.1));ax.set_xlabel('Global-collision distance');ax.set_ylabel('Operator, worst of three runs');ax.set_title('(c) Same 270 conditions')
    summary=json.loads((ROOT/'data/paper-results.json').read_text());ax.text(.04,.96,f"Below GC: {summary['beats_controls_all_fits']['GC']}/270",transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',alpha=.85,edgecolor='none',pad=2))
    save(fig,'fig03_transfer')

def composition(core):
    fig,axes=plt.subplots(1,3,figsize=(9.5,3.7),sharey=True,layout='constrained');times=[1,2,5,10]
    for ax,rate in zip(axes,[1,5,20]):
        for prefix,c,label in [('composed_A_',BLUE,'Plain composition'),('direct_A_',GRAY,'Direct extrapolation'),('GC',GREEN,'Global collision')]:
            vals=[]
            for t in times:
                rr=[r['law_ratio'] for r in core if r['role']=='long' and r['rate']==rate and r['time']==t and r['finite'] and (r['track'].startswith(prefix) if prefix!='GC' else r['track']=='GC')];vals.append(np.quantile(rr,[0,.5,1]) if rr else [np.nan]*3)
            v=np.array(vals);ax.plot(times,v[:,1],'o-',color=c,label=label,ms=3.5);ax.fill_between(times,v[:,0],v[:,2],color=c,alpha=.12)
        ax.axhline(1,color='black',ls='--',lw=.8);ax.set_yscale('symlog',linthresh=.25,linscale=.8);ax.set_xticks(times);ax.set_xlabel('Physical forecast time');ax.set_title('$\\lambda='+str(rate)+'$');ax.grid(axis='y',alpha=.15)
    axes[0].set_ylabel('Normalized energy distance');axes[1].legend(fontsize=8);save(fig,'fig05_composition')

def components(core,moments):
    fig,axes=plt.subplots(1,3,figsize=(9.5,3.7),layout='constrained');ns=[64,128,256,512,1024]
    for arm,c,label in [('A',BLUE,'Stochastic moments'),('B',GRAY,'Absolute positions'),('C',GREEN,'Fixed physical moments')]:
        rr=[r for r in core if r['role']=='test' and r['track'].startswith(arm+'_') and r['finite']];mm=[r for r in moments if r['role']=='test' and r['track'].startswith(arm+'_')]
        for ax,source,key in [(axes[0],rr,'law_ratio'),(axes[1],mm,'mean_variance_trace_ratio'),(axes[2],rr,'density_variance_ratio')]:
            q=np.array([np.quantile([r[key] for r in source if r['N']==n],[.25,.5,.75]) for n in ns]);ax.plot(ns,q[:,1],'o-',color=c,label=label,ms=3.5,lw=1.3);ax.fill_between(ns,q[:,0],q[:,2],color=c,alpha=.1)
    for ax in axes:
        ax.set_xscale('log',base=2);ax.set_xticks(ns,[str(n) for n in ns],rotation=25);ax.set_xlabel('Particle count $N$');ax.grid(axis='y',alpha=.15);ax.axhline(1,color='black',ls='--',lw=.8)
    axes[0].set_title('(a) Matched component comparison');axes[0].set_ylabel('Normalized energy distance');axes[0].legend(fontsize=7.5)
    axes[1].set_title('(b) Velocity-mean fluctuations');axes[1].set_ylabel('Model / reference variance')
    axes[2].set_title('(c) Density-mode fluctuations');axes[2].set_ylabel('Model / reference variance')
    save(fig,'fig04_fluctuations')

def main():
    core=json.loads((ROOT/'data/consolidated-cells.json').read_text());moments=json.loads((ROOT/'data/consolidated-moments.json').read_text());ASSETS.mkdir(exist_ok=True)
    architecture();field_priors();transfer(core);composition(core);components(core,moments);print('Five consolidated figures generated.',flush=True)
if __name__=='__main__':main()

