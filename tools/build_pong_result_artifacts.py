"""Generate research result tables and figures from the audited formal matrix.

Author: 陈博文 2260031814.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'docs/evidence/issue-57/formal'
FIGURES=ROOT/'docs/report-figures'


def main():
    a=json.loads((EVIDENCE/'analysis/analysis.json').read_text())
    label={'ordinary':'Ordinary','random':'Random-assisted','hc':'Indago-assisted',
           'ordinary-cost-random':'Ordinary, random-matched cost','ordinary-cost-hc':'Ordinary, Indago-matched cost'}
    table=['| Training / comparison | Target 1 | Target 2 | Target 3 |','|---|---:|---:|---:|']
    for arm in label:
        cells=[]
        for target in (1,2,3):
            r=next(x for x in a['outcomes'] if x['target']==target and x['arm']==arm)
            cells.append(f"{100*r['win_rate']:.1f}% [{100*r['crossed_95'][0]:.1f}, {100*r['crossed_95'][1]:.1f}]")
        table.append('| '+label[arm]+' | '+' | '.join(cells)+' |')
    effect=['| Assisted minus equal-cost ordinary | Target 1 | Target 2 | Target 3 |','|---|---:|---:|---:|']
    for arm in ('random','hc'):
        cells=[]
        for target in (1,2,3):
            r=next(x for x in a['contrasts'] if x['target']==target and x['comparison']==arm+' minus ordinary-cost-'+arm)
            cells.append(f"{100*r['difference']:+.1f} [{100*r['crossed_95'][0]:.1f}, {100*r['crossed_95'][1]:.1f}]")
        effect.append('| '+label[arm]+' | '+' | '.join(cells)+' |')
    search=['| Target | Random beneficial / harmful | Sampling beneficial / harmful | HC beneficial / harmful |','|---|---:|---:|---:|']
    for target in (1,2,3):
        cells=[]
        for method in ('random','sampling','hc'):
            rows=[r for r in a['search'] if r['target']==target and r['method']==method]
            cells.append(f"{sum(r['improved'] for r in rows)} / {sum(r['degraded'] for r in rows)}")
        search.append(f'| {target} | '+' | '.join(cells)+' |')
    allnatural=sum(r['naturally_completed'] for r in a['outcomes'])
    text=f'''### 6.1 Complete-match outcomes

All {allnatural:,} planned learned-policy games naturally completed. There were zero timeouts, zero ambiguous scoring events and zero left-side serve penalties. Each cell below aggregates three method seeds on the same 100 families; brackets are 95% crossed-bootstrap intervals. All nine main-arm win-rate lower bounds exceed 50%, meeting the predefined criterion for beating each fixed target.

{chr(10).join(table)}

The unchanged student wins 88/100 games against each target on these same families. The rule teacher wins 80/100, 94/100 and 91/100 against targets 1, 2 and 3 respectively. Thus a successful challenger already transfers across the targets before the new search or adaptation. For target 3, ordinary, random-assisted and Indago-assisted learning improve on the unchanged student's win rate by 8.7, 9.0 and 9.7 percentage points, with supplementary paired intervals [1.7, 16.0], [2.0, 16.3] and [3.0, 17.0]. This supports adaptation on that target, rather than an exclusive benefit of Indago.

![Figure 4. Complete-match win rates across fixed targets. Error bars resample method seeds and common opening families. The dashed line marks the unchanged student's 88% rate.](report-figures/cross-target-wins.png)

### 6.2 Equal-total-cost comparison

The following differences are percentage points. Ordinary controls receive the same actual frame budget as the corresponding assisted training plus full standalone search. Boundary overshoot is at most three frames.

{chr(10).join(effect)}

No Indago-assisted contrast against equal-cost ordinary learning excludes zero. Random assistance on target 2 gives +9.7 points [3.0, 16.7], an exploratory target-specific result. These intervals are unadjusted for the set of comparisons, and only three method seeds were run. The experiment establishes executable winning policies across the fixed targets, while an overall efficiency advantage for the Indago-style method is not established.

### 6.3 Local discovery and search concentration

Each cell below includes 192 matched confirmations (three method seeds × 64 families). Beneficial means the intervention changes a loss to a win; harmful means the reverse. These are local next-point effects, not match wins.

{chr(10).join(search)}

Sampling and HC select exactly the same macro in 574/576 paired candidate decisions, and their aggregate beneficial/harmful counts coincide. The space has only 31 legal macros, so Sampling evaluates the entire space. HC therefore has little opportunity to improve the surrogate optimum. Guided selections use only 1-5 distinct macros per run, compared with 25-28 for random selection. This concentration and the weak gain on targets 2 and 3 motivate diversity-aware or uncertainty-aware discovery in a larger action space. They do not establish that such an extension would improve performance.

At the common actual-frame cutoff within each run, beneficial discoveries total random/guided 37/48 for target 1, 28/26 for target 2, and 32/30 for target 3. Full per-run costs, query counts, Brier diagnostics, high-prediction errors and cumulative discovery curves are archived. The physical search costs 2,319,652 frames; actual training costs 29,013,570, learned-policy evaluation 47,390,644, reference-policy evaluation 6,397,233, and sealed-opening preparation 4,800. The formal study and reference evaluations together use 85,125,899 actual frames. The seed-1 pilot, causal study and legacy single-player study are separate budget lines.

![Figure 5. Cumulative beneficial discoveries against actual standalone search cost. Each thin line is a method seed; shared cold-start and fork preparation are charged before confirmation.](report-figures/search-cost-curves.png)

The option learner's recorded training scores appear in the evidence figures. They sample every tenth training episode with exploration enabled, including a budget-ended episode when present; they are descriptive training records, not a checkpoint-selection criterion.

### 6.4 Legacy single-player opening search

Using the original 2.5M laptop checkpoint with epsilon zero, a separate bounded study collects 100 unique development openings and a 200-opening holdout pool. All prefixes preserve score 0:0. Random and surrogate ranking each choose 64 cases before their outcomes are evaluated. The development set has no negative full-game score (range +2 to +21), and both selected sets contain zero negative scores. Five representative replays match exactly. The study consumes 2,053,772 frames including preparation and replays. With one-class development labels and no failed holdout cases, failure-ranking value and cross-seed failure transfer remain untested in this legacy protocol. The complete negative result is archived under Issue #25 rather than replaced by dual-player point-loss labels.
'''
    report=ROOT/'docs/course-report.md';raw=report.read_text(encoding='utf-8')
    start='<!-- formal-results:begin -->';end='<!-- formal-results:end -->'
    raw=raw[:raw.index(start)+len(start)]+'\n'+text+'\n'+raw[raw.index(end):]
    raw=raw.replace('and a cross-target search-and-learning protocol.',
       'and a completed 4,500-game cross-target study. Indago-assisted challengers win 90.7%, 88.7% and 97.7% against the three frozen targets, but their gain over equal-cost ordinary learning remains inconclusive.')
    report.write_text(raw,encoding='utf-8')
    standalone='# Cross-target Pong study: audited results\n\nPrepared by **陈博文 2260031814**. 2026-12-06.\n\n'+text
    standalone=standalone.replace('(report-figures/','(../../../report-figures/')
    (EVIDENCE/'results.md').write_text(standalone,encoding='utf-8')
    FIGURES.mkdir(exist_ok=True)
    colors={'ordinary':'#536674','random':'#ce6d36','hc':'#176d9b','sampling':'#33825f'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(9,3.5),layout='constrained',sharey=True)
    for target,ax in enumerate(axes,1):
        for i,arm in enumerate(('ordinary','random','hc')):
            r=next(x for x in a['outcomes'] if x['target']==target and x['arm']==arm)
            v=100*r['win_rate'];lo,hi=np.asarray(r['crossed_95'])*100
            ax.errorbar(i,v,yerr=[[v-lo],[hi-v]],fmt='o',capsize=4,color=colors[arm],markersize=7)
        ax.axhline(88,color='#888',linestyle='--',linewidth=1)
        ax.set(title=f'Frozen target {target}',xticks=range(3),xticklabels=['Ordinary','Random','Indago'],ylim=(70,102))
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Complete-match win rate (%)')
    fig.savefig(FIGURES/'cross-target-wins.png',dpi=240);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(9,3.2),layout='constrained',sharey=True)
    import csv
    curves=list(csv.DictReader((EVIDENCE/'analysis/search-curves.csv').open()))
    for target,ax in enumerate(axes,1):
        for method in ('random','sampling','hc'):
            for index,seed in enumerate((1301,1302,1303)):
                rows=[r for r in curves if int(r['target'])==target and int(r['seed'])==seed and r['method']==method]
                ax.step([int(r['frames'])/1000 for r in rows],[int(r['improvements']) for r in rows],where='post',
                    color=colors[method],alpha=.7,linestyle=('-','--',':')[index],label=method if index==0 else None)
        ax.set(title=f'Target {target}',xlabel='Standalone frames (thousands)')
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Beneficial paired confirmations');axes[-1].legend(frameon=False,fontsize=8)
    fig.savefig(FIGURES/'search-cost-curves.png',dpi=240);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(9,3.2),layout='constrained',sharey=True)
    for target,ax in enumerate(axes,1):
        for arm in ('ordinary','random','hc'):
            for index,seed in enumerate((1301,1302,1303)):
                record=json.loads((EVIDENCE/f'behaviour-formal-v1/target-{target}/run-{seed}/{arm}/training.json').read_text())
                rows=[r for r in record['history'] if 'last_score_right_left' in r and r['steps']<=250000]
                ax.plot([r['steps']/1000 for r in rows],[r['last_score_right_left'][1]-r['last_score_right_left'][0] for r in rows],
                    color=colors[arm],alpha=.55,linestyle=('-','--',':')[index],label=label[arm] if index==0 else None)
        ax.set(title=f'Target {target}',xlabel='Training decisions (thousands)',ylim=(-22,22));ax.grid(alpha=.15)
    axes[0].set_ylabel('Sampled training score difference');axes[-1].legend(frameon=False,fontsize=7)
    fig.savefig(FIGURES/'option-training-scores.png',dpi=240);plt.close(fig)
    print('Result text and three evidence figures generated.')


if __name__=='__main__':main()
