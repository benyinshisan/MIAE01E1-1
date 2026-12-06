"""Audit and summarize the frozen cross-target matrix from raw game records.

No checkpoint selection or reruns. Crossed resampling preserves paired methods.
Author: 陈博文 2260031814.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

LABELS=('ordinary','random','hc','ordinary-cost-random','ordinary-cost-hc')
SEEDS=(1301,1302,1303)


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,data):path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def crossed_interval(matrix,seed=1257,reps=20000):
    a=np.asarray(matrix,dtype=float);rng=np.random.default_rng(seed)
    rows=rng.integers(a.shape[0],size=(reps,a.shape[0],1))
    cols=rng.integers(a.shape[1],size=(reps,1,a.shape[1]))
    means=a[rows,cols].mean(axis=(1,2))
    return np.quantile(means,[.025,.975]).tolist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--references',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    root=args.root;freeze=read(root/'evaluation-freeze.json');matrix=read(root/'matrix.json')
    assert freeze['protocol_sha256']==matrix['protocol_sha256']==sha(root/'protocol.json')
    frozen={(r['target'],r['seed'],r['label']):r for r in freeze['models']}
    assert len(frozen)==45 and len(matrix['results'])==45
    openings=read(root/'sealed/openings.json')['cases'];ids=[r['id'] for r in openings]
    opening_sha=sha(root/'sealed/openings.json')
    reports=[];comparisons=[];search_rows=[];search_contrasts=[];curve_rows=[];cost_rows=[];bytarget={};agreement=[]
    frames={'search_physical':0,'training_physical':0,'evaluation':0,'sealed_preparation':read(root/'sealed/preparation.json')['frames'],'reference_evaluation':0}
    for target in (1,2,3):
        outcomes={};game_records={}
        for label in LABELS:
            grouped=[];records=[]
            for seed in SEEDS:
                path=root/f'target-{target}'/f'run-{seed}'/f'evaluation-{label}.json'
                data=read(path);games=data['games']
                assert data['selector_sha256']==frozen[target,seed,label]['sha256']
                assert data['opening_sha256']==opening_sha and [g['case_id'] for g in games]==ids
                assert len(games)==100 and data['wins']==sum(g['won'] for g in games)
                for g,opening in zip(games,openings):
                    assert g['start_obs_sha256']==opening['obs_sha256']
                    assert g['won']==bool(g['terminated'] and not g['truncated'] and g['challenger_score']>g['target_score'])
                    assert g['frames']<=18000 and g['ambiguous']==0
                assert next(r['wins'] for r in matrix['results'] if (r['target_seed'],r['run_seed'],r['label'])==(target,seed,label))==data['wins']
                grouped.append([g['won'] for g in games]);records.extend(games)
                frames['evaluation']+=sum(g['frames'] for g in games)
            outcomes[label]=np.asarray(grouped,dtype=float);game_records[label]=records
            reports.append({'target':target,'arm':label,'wins_by_method_seed':outcomes[label].sum(axis=1).astype(int).tolist(),
                'games':len(records),'win_rate':float(outcomes[label].mean()),'crossed_95':crossed_interval(outcomes[label]),
                'mean_ordinary_point_difference':float(np.mean([g['ordinary_points_left']-g['ordinary_points_right'] for g in records])),
                'naturally_completed':sum(g['terminated'] and not g['truncated'] for g in records),
                'timeouts':sum(g['timeout'] for g in records),
                'serve_penalties_left':sum(g['serve_penalties_left'] for g in records),
                'serve_penalties_right':sum(g['serve_penalties_right'] for g in records)})
        for a,b in [('random','ordinary'),('hc','ordinary'),('hc','random'),('random','ordinary-cost-random'),('hc','ordinary-cost-hc')]:
            difference=outcomes[a]-outcomes[b]
            comparisons.append({'target':target,'comparison':a+' minus '+b,'difference':float(difference.mean()),
                                'crossed_95':crossed_interval(difference),
                                'paired_wins_gained':int((difference>0).sum()),'paired_wins_lost':int((difference<0).sum())})
        bytarget[target]=outcomes
        paired_search={m:[] for m in ('random','sampling','hc')}
        for seed in SEEDS:
            run=root/f'target-{target}'/f'run-{seed}';search=read(run/'search.json')
            frames['search_physical']+=search['physical_total_frames']
            common=search['preparation_frames']+search['cold_frames']+search['fork_frames']
            common_budget=min(search['standalone_method_frames'].values())
            ranked=[r for r in search['confirmed'] if r['method']=='sampling']
            climbed=[r for r in search['confirmed'] if r['method']=='hc']
            agreement.append({'target':target,'seed':seed,'families':len(ranked),
                'identical_selected_macro':sum(a['macro']==b['macro'] for a,b in zip(ranked,climbed)),
                'identical_pair_outcomes':sum((a['base'],a['intervention'])==(b['base'],b['intervention']) for a,b in zip(ranked,climbed))})
            for method in paired_search:
                rows=[r for r in search['confirmed'] if r['method']==method]
                assert len(rows)==64
                eligible=[r for r in rows if r['eligible']]
                macro_counts=Counter(json.dumps(r['macro'],sort_keys=True) for r in rows)
                p=np.asarray(list(macro_counts.values()),dtype=float)/len(rows)
                cumulative=0
                for index,r in enumerate(rows):
                    cumulative+=int(r['improved'])
                    curve_rows.append({'target':target,'seed':seed,'method':method,'confirmations':index+1,
                        'frames':common+r['continuation_cumulative_frames'],'improvements':cumulative})
                affordable=[r for r in rows if common+r['continuation_cumulative_frames']<=common_budget]
                high_risk=[r for r in rows if r['selection']['predicted_improvement'] is not None and r['selection']['predicted_improvement']>=.5]
                paired_search[method].append([float(r['improved']) for r in rows])
                search_rows.append({'target':target,'seed':seed,'method':method,'confirmed':len(rows),'eligible':len(eligible),
                    'improved':sum(r['improved'] for r in rows),'degraded':sum(r['degraded'] for r in rows),
                    'standalone_frames':search['standalone_method_frames'][method],
                    'shared_cost_cutoff':common_budget,'confirmed_at_cost_cutoff':len(affordable),
                    'improved_at_cost_cutoff':sum(r['improved'] for r in affordable),
                    'unique_macros':len(macro_counts),'macro_entropy_bits':float(-(p*np.log2(p)).sum()),
                    'distinct_improved_terminal_images':len({r['intervention']['end_obs_sha256'] for r in rows if r['improved']}),
                    'predicted_at_least_half':len(high_risk),
                    'high_prediction_without_improvement':sum(not r['improved'] for r in high_risk),
                    'surrogate_queries':sum(r['selection']['queries'] for r in rows),
                    'gradient_queries':sum(r['selection']['gradient_queries'] for r in rows),
                    'query_seconds':sum(r['query_seconds'] for r in rows),
                    'fitting_seconds':search['fitting_seconds'],'validation_brier':search['validation']['brier'],
                    'validation_prior_brier':search['validation']['constant_prior_brier']})
            for arm in ('ordinary','random','hc'):
                train=read(run/arm/'training.json');frames['training_physical']+=train['frames']
                base=next(r for r in train['history'] if r['steps']==250000)
                cost_rows.append({'target':target,'seed':seed,'arm':arm,'steps':250000,'training_frames':base['frames'],
                                 'search_frames':train['search_frames'],'total_frames':base['frames']+train['search_frames'],
                                 'updates':base['updates'],'seconds_complete_process':train['seconds'],'overshoot_frames':0})
                for method,point in train['frame_checkpoints'].items():
                    assisted=read(run/method/'training.json')
                    assert point['target_frames']==assisted['frames']+search['standalone_method_frames'][method]
                    assert 0<=point['overshoot_frames']<=51
                    cost_rows.append({'target':target,'seed':seed,'arm':'ordinary-cost-'+method,'steps':point['steps'],
                        'training_frames':point['frames'],'search_frames':0,'total_frames':point['frames'],
                        'updates':point['updates'],'seconds_complete_process':train['seconds'],'overshoot_frames':point['overshoot_frames']})
        for a,b in [('sampling','random'),('hc','random'),('hc','sampling')]:
            delta=np.asarray(paired_search[a])-np.asarray(paired_search[b])
            # Search families differ between method seeds: hierarchical rows,
            # then within-row families, unlike shared final evaluation families.
            rng=np.random.default_rng(1258);samples=[]
            for _ in range(20000):
                rows=rng.integers(3,size=3)
                cols=rng.integers(64,size=(3,64))
                samples.append(delta[rows[:,None],cols].mean())
            search_contrasts.append({'target':target,'comparison':a+' minus '+b,'paired_improvement_rate_difference':float(delta.mean()),
                                    'hierarchical_95':np.quantile(samples,[.025,.975]).tolist()})
    refs=[]
    if args.references:
        for target in (1,2,3):
            for name in ('student','teacher'):
                data=read(args.references/f'target-{target}-{name}.json');games=data['games']
                assert data['opening_sha256']==opening_sha and [g['case_id'] for g in games]==ids
                refs.append({'target':target,'policy':name,'wins':sum(g['won'] for g in games),'games':100,
                             'timeouts':sum(g['timeout'] for g in games),'mean_ordinary_point_difference':float(np.mean([g['ordinary_points_left']-g['ordinary_points_right'] for g in games]))})
                frames['reference_evaluation']+=sum(g['frames'] for g in games)
                if name=='student':
                    for arm in ('ordinary','random','hc'):
                        delta=bytarget[target][arm]-np.asarray([g['won'] for g in games])[None,:]
                        comparisons.append({'target':target,'comparison':arm+' minus unchanged-student',
                            'difference':float(delta.mean()),'crossed_95':crossed_interval(delta),
                            'paired_wins_gained':int((delta>0).sum()),'paired_wins_lost':int((delta<0).sum())})
    summary={'author':'陈博文 2260031814','bootstrap_replicates':20000,
        'uncertainty':'Shared test: crossed resampling of three method seeds and100 opening families. Search: hierarchical seed/family bootstrap. Fixed three target policies; exploratory contrasts, no multiplicity correction.',
        'audit':{'evaluation_files':45,'games':4500,'model_freeze_matches':True,'opening_matches':True,'ambiguous_events':0},
        'outcomes':reports,'contrasts':comparisons,'search':search_rows,'search_contrasts':search_contrasts,'costs':cost_rows,
        'references':refs,'search_method_agreement':agreement,'actual_frames':frames,'physical_total_frames':sum(frames.values())}
    write(args.out/'analysis.json',summary)
    for name,rows in [('outcomes',reports),('contrasts',comparisons),('search',search_rows),('search-curves',curve_rows),('costs',cost_rows)]:
        with (args.out/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(json.dumps({'audit':summary['audit'],'outcomes':[(r['target'],r['arm'],r['wins_by_method_seed']) for r in reports],
                      'physical_frames':summary['physical_total_frames']},indent=2))


if __name__=='__main__':main()
