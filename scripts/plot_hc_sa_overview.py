"""Compact HC/SA figures, excluding short debugging sequences.

Curves/runtime: mean of 10 sequence means; sample SD of five seed-wise
macro means. Delta panels: paired differences, mean and sample SD of 5 seeds.
"""
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src import visualization as viz
import matplotlib.pyplot as plt
import numpy as np

OUT=Path('figures/hc_sa_overview');OUT.mkdir(parents=True,exist_ok=True)
MODES=('generations','evaluations');ALGOS=('baldwinian','lamarckian')
NAMES={'baldwinian':'Baldwinian','lamarckian':'Lamarckian'}
COLORS={'baldwinian':'#3274a1','lamarckian':'#218c64'}
rows=[r for r in csv.DictReader(open('results/sa/paired_runs.csv')) if r['benchmark'].startswith('hp48')]
ids=sorted({r['benchmark'] for r in rows});seeds=sorted({int(r['seed']) for r in rows})
assert len(ids)==10 and len(seeds)==5 and len(rows)==200
runs={}
for search,folder in [('HC','baseline'),('SA','sa')]:
    for p in Path('results',folder).glob('*/result.json'):
        r=json.loads(p.read_text())
        if r['benchmark']['id'] not in ids or r['algorithm'] not in ALGOS:continue
        runs[(search,r['config']['budget_mode'],r['algorithm'],r['benchmark']['id'],r['seed'])]=r

fig,axes=plt.subplots(1,2,figsize=(12.5,4.7),layout='constrained')
for ax,mode in zip(axes,MODES):
    xkey='generation' if mode=='generations' else 'evaluations'
    xx=np.arange(41) if mode=='generations' else np.linspace(1,12000,241)
    for algo in ALGOS:
        for search in ('HC','SA'):
            seed_means=np.array([np.mean([viz.step_values(runs[(search,mode,algo,bid,seed)]['trace'],xkey,xx)
                                          for bid in ids],axis=0) for seed in seeds])
            mean=seed_means.mean(0);sd=seed_means.std(0,ddof=1)
            ax.plot(xx,mean,color=COLORS[algo],ls='--' if search=='HC' else '-',lw=2,
                    label=f'{NAMES[algo]} / {search}')
            ax.fill_between(xx,mean-sd,mean+sd,color=COLORS[algo],alpha=.1)
    ax.set(title='Fixed generations: 40' if mode=='generations' else 'Fixed energy evaluations: 12,000',
           xlabel='Generation' if mode=='generations' else 'Energy evaluations',
           ylabel='Mean best energy so far (lower is better)')
    ax.grid(alpha=.18);ax.set_ylim(-27,.5)
axes[0].legend(fontsize=9,loc='lower left')
fig.suptitle('Hill Climbing vs Simulated Annealing | ten 48-mer sequences',fontsize=14)
fig.supxlabel('Mean over 10 sequences; shading = sample SD of 5 seed-wise macro means. Dashed: HC; solid: SA.',fontsize=9)
viz.save(fig,OUT,'convergence')

fig,axes=plt.subplots(2,2,figsize=(12,8.8),layout='constrained')
extent=0
for mode in MODES:
    for algo in ALGOS:
        for bid in ids:
            d=np.array([float(r['delta_energy_sa_minus_hc']) for r in rows if r['mode']==mode and r['algorithm']==algo and r['benchmark']==bid])
            extent=max(extent,abs(d.mean())+d.std(ddof=1))
extent=np.ceil(extent)+.5
for i,mode in enumerate(MODES):
    for j,algo in enumerate(ALGOS):
        ax=axes[i,j]
        for y,bid in enumerate(ids):
            d=np.array([float(r['delta_energy_sa_minus_hc']) for r in rows if r['mode']==mode and r['algorithm']==algo and r['benchmark']==bid])
            mean=d.mean();sd=d.std(ddof=1)
            ax.errorbar(mean,y,xerr=sd,fmt='o',color='#16815d' if mean<0 else '#d78222' if mean>0 else '#666666',
                        ecolor='#adb4bc',capsize=3,ms=6,lw=1.2)
        rr=[r for r in rows if r['mode']==mode and r['algorithm']==algo]
        overall=np.mean([float(r['delta_energy_sa_minus_hc']) for r in rr])
        ax.axvline(0,color='0.3',lw=1,ls='--');ax.axvline(overall,color='#334155',ls=':',lw=1.2)
        ax.set_yticks(range(10),[f'HP{k}' for k in range(1,11)]);ax.invert_yaxis()
        ax.set_xlim(-extent,extent);ax.grid(axis='x',alpha=.15)
        ax.set(title=f'{NAMES[algo]} | '+('40 generations' if mode=='generations' else '12,000 evaluations')+f' | mean ΔE = {overall:+.2f}',
               xlabel='SA minus HC energy (negative favors SA)')
fig.suptitle('Paired final-energy differences | mean ± sample SD across 5 seeds',fontsize=14)
fig.supxlabel('Each point: mean of 5 paired seed differences for one sequence. Dotted line: mean over 10 sequences.',fontsize=9)
viz.save(fig,OUT,'paired_energy_differences')

fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained')
for ax,mode in zip(axes,MODES):
    for j,algo in enumerate(ALGOS):
        for k,(search,color) in enumerate([('HC','#3979a8'),('SA','#e28c31')]):
            seed_means=np.array([np.mean([float(r[f'{search.lower()}_seconds']) for r in rows
                                    if r['mode']==mode and r['algorithm']==algo and int(r['seed'])==seed]) for seed in seeds])
            mean=seed_means.mean();sd=seed_means.std(ddof=1);x=j+(-.19 if k==0 else .19)
            ax.bar(x,mean,width=.34,yerr=sd,capsize=4,color=color,label=search if j==0 else None,alpha=.9)
            ax.text(x,mean+sd+(.15 if mode=='generations' else .025),f'{mean:.2f}',ha='center',fontsize=10)
    ax.set_xticks((0,1),('Baldwinian','Lamarckian'));ax.set_ylabel('Mean wall-clock time per run (s)')
    ax.set_title('40 generations' if mode=='generations' else '12,000 energy evaluations')
    ax.grid(axis='y',alpha=.15);ax.set_ylim(0,ax.get_ylim()[1]*1.13)
axes[0].legend()
fig.suptitle('Runtime: Hill Climbing vs Simulated Annealing',fontsize=14)
fig.supxlabel('10 sequences × 5 seeds per bar; whiskers = SD of 5 seed-wise macro means. Runs executed serially.',fontsize=9)
viz.save(fig,OUT,'runtime')

print('Saved 3 PNG/PDF figure pairs to',OUT)
for mode in MODES:
    for algo in ALGOS:
        rr=[r for r in rows if r['mode']==mode and r['algorithm']==algo]
        print(mode,algo,'HC',round(np.mean([float(r['hc_energy']) for r in rr]),2),
              'SA',round(np.mean([float(r['sa_energy']) for r in rr]),2))
