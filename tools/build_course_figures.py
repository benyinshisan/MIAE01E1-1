"""Generate report figures from versioned numerical evidence. 陈博文 2260031814."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/report-figures'


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    rows=list(csv.DictReader((ROOT/'docs/evidence/issue-28/learning_curve_per_seed.csv').open()))
    fig,ax=plt.subplots(figsize=(7.2,3.3),layout='constrained')
    for seed,color in zip((1,2,3),('#176d9b','#d76b34','#33825f')):
        selected=[r for r in rows if int(r['seed'])==seed]
        ax.plot([float(r['frame'])/4e6 for r in selected],[float(r['mean']) for r in selected],
                'o-',label=f'Seed {seed}',color=color,markersize=3)
    ax.axhline(9.3,color='#545454',linestyle='--',linewidth=1,label='Published human 9.3')
    ax.set(xlabel='Training decisions (millions)',ylabel='Mean raw score (30 games)',ylim=(-22,22))
    ax.legend(ncol=2,frameon=False,loc='upper left',fontsize=8)
    ax.grid(axis='y',alpha=.18)
    fig.savefig(OUT/'main-learning.png',dpi=240)
    plt.close(fig)
    rows=list(csv.DictReader((ROOT/'docs/evidence/issue-41/training_budget_comparison.csv').open()))
    fig,ax=plt.subplots(figsize=(7.2,3.2),layout='constrained')
    for row,color,offset in zip(rows,('#176d9b','#d76b34','#33825f'),(-.025,0,.025)):
        x=np.asarray([2.5,5])+offset
        ax.plot(x,[float(row['first_mean']),float(row['second_mean'])],'o-',color=color,label=f"Seed {row['seed']}")
    ax.axhline(9.3,color='#545454',linestyle='--',linewidth=1,label='Published human')
    ax.set(xlabel='Training decisions (millions)',ylabel='Mean raw score (30 games)',xticks=[2.5,5],xlim=(2.1,5.4),ylim=(-22,22))
    ax.legend(frameon=False,ncol=2,fontsize=8,loc='lower right')
    ax.grid(axis='y',alpha=.18)
    fig.savefig(OUT/'budget-pairs.png',dpi=240)
    plt.close(fig)
    data=json.loads((ROOT/'docs/evidence/issue-56/causal-study-v1/summary.json').read_text())['mechanisms']
    keys=['hold','up','down','alternating_up','alternating_down','blocked_up','blocked_down','alternating_vs_blocked_up','alternating_vs_blocked_down']
    names=['Hold vs base','UP vs base','DOWN vs base','Alternate UP first vs base','Alternate DOWN first vs base',
           'Blocked UP first vs base','Blocked DOWN first vs base','Alternate vs blocked (UP first)','Alternate vs blocked (DOWN first)']
    value=np.array([data[k]['mean_paired_effect'] for k in keys])*100
    ci=np.array([data[k]['family_bootstrap_95'] for k in keys])*100
    fig,ax=plt.subplots(figsize=(7.2,4.1),layout='constrained')
    ax.errorbar(value,np.arange(len(keys)),xerr=np.vstack((value-ci[:,0],ci[:,1]-value)),fmt='o',color='#176d9b',capsize=3)
    ax.axvline(0,color='#555',linewidth=1)
    ax.set(yticks=np.arange(len(keys)),yticklabels=names,xlabel='Paired next-point win change (percentage points)')
    ax.invert_yaxis()
    ax.grid(axis='x',alpha=.18)
    fig.savefig(OUT/'causal-effects.png',dpi=240)
    plt.close(fig)


if __name__=='__main__':main()
