"""Predeclared seed-1 whole-game and same-state legal-action comparisons (#56).

Author: 陈博文 2260031814. The fixed video is diagnostic; 100 new opening
families supply the independent whole-game comparison, the first 64 the forks.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from miae01_dqn.pong_arena import PongArena, ball_tracker
from miae01_dqn.pong_challenger import generate_normal_holdout, load_holdout_cases
from miae01_dqn.pong_intervention import Macro, branch_rollout
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file
from tools.pong_imitation_eval import _rollout_case, collect_excluded_observations
from tools.run_pong_behaviour_pilot import policies, fork, save_snapshot

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {'base': Macro('base'), 'hold': Macro('hold'), 'up': Macro('constant', direction=2),
            'down': Macro('constant', direction=3), 'alternating_up': Macro('alternating', direction=2),
            'alternating_down': Macro('alternating', direction=3),
            'blocked_up': Macro('blocked', direction=2), 'blocked_down': Macro('blocked', direction=3)}


def intervention_summary(base, changed):
    action_diff = q_diff = ball_diff = None
    for a,b in zip(base['trace'], changed['trace']):
        step = a['step']
        if action_diff is None and a['right_action'] != b['right_action']:
            action_diff = step
        if q_diff is None and a['q'] != b['q']:
            q_diff = step
        if ball_diff is None and (a['geometry'][:2]+a['geometry'][4:]) != (b['geometry'][:2]+b['geometry'][4:]):
            ball_diff = step
    resolved = base['next_point'] is not None and changed['next_point'] is not None
    return {'first_right_action_difference': action_diff, 'first_q_difference': q_diff,
            'first_ball_difference': ball_diff,
            'right_action_changes_before_ball_path': action_diff is not None and (ball_diff is None or action_diff < ball_diff),
            'paired_next_point_effect': int(changed['next_point']=='left')-int(base['next_point']=='left') if resolved else None}


def case_job(task):
    position, case_id, weights, out_raw = task
    torch.set_num_threads(1)
    out = Path(out_raw)
    case = next(c for c in load_holdout_cases(out/'openings.json') if c.id==case_id)
    target, student = policies(weights)
    started = time.perf_counter()
    full = {}
    for kind in ('student','teacher'):
        full[kind] = _rollout_case(case, target_policy=target, challenger_policy=student,
                                  teacher=kind=='teacher', ball_tracker=ball_tracker,
                                  arena_factory=PongArena, max_frames=18000)
    result = {'family':case.id, 'games': full, 'fork':None, 'frames': sum(x['frames'] for x in full.values())}
    if position < 64:
        with PongArena() as arena:
            snapshot, _ = fork(arena, case, target, student)
            result['frames'] += arena.frames
            if snapshot is not None:
                save_snapshot(out/'snapshots'/f'{case.id}.npz', snapshot)
                branches = {name:branch_rollout(arena, snapshot, target, student, macro, trace=True)
                            for name,macro in VARIANTS.items()}
                result['frames'] += sum(b['frames'] for b in branches.values())
                diagnostics = {name:intervention_summary(branches['base'], branch) for name,branch in branches.items() if name!='base'}
                for direction in ('up','down'):
                    diagnostics[f'alternating_vs_blocked_{direction}'] = intervention_summary(branches[f'blocked_{direction}'], branches[f'alternating_{direction}'])
                result['fork'] = {'frame':snapshot.frames, 'fingerprint':snapshot.fingerprint(),
                                  'snapshot_sha256':sha256_file(out/'snapshots'/f'{case.id}.npz'),
                                  'branches':branches, 'comparisons':diagnostics}
    result['seconds'] = time.perf_counter()-started
    atomic_write_json(out/'cases'/f'{case.id}.json', result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    args=parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=False)
    for name in ('cases','snapshots'): (args.out/name).mkdir()
    protocol={'date':'2026-12-06','author':'陈博文 2260031814','target_seed':1,'student':29102,
              'epsilon_target':.05,'epsilon_student':0.,'opening_seeds':[90000,90099],
              'paired_games':100,'fork_families':64,'fork_rule':'first outgoing ball after first ordinary point',
              'variants':{k:asdict(v) for k,v in VARIANTS.items()}, 'branch_horizon_decisions':600,
              'primary_game_metric':'student minus teacher in right-player ordinary-point share, mean of per-family differences',
              'zero_point_games':'undefined share; omit only from this paired share statistic and report count',
              'wins':'natural completion only; timeouts remain in denominator as non-wins',
              'interval':'family bootstrap, 20000 replicates, seed 1256',
              'frame_cap':6000000,'video_diagnostic':'formal-70304, immediately after first normal point; excluded from independent families',
              'mechanism':'alternating versus blocked controls match duration and requested direction counts; saturation/trajectory effects recorded',
              'source_sha256':sha256_file(Path(__file__))}
    atomic_write_json(args.out/'protocol.json',protocol)
    excluded,_ = collect_excluded_observations({'prior':ROOT/'docs/evidence/pong-imitation', 'pilot':args.pilot})
    openings=generate_normal_holdout(range(90000,90100),id_prefix='causal',excluded_observations=excluded)
    atomic_write_json(args.out/'openings.json',{'cases':[c.as_dict() for c in openings.cases]})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(case_job,[(i,c.id,str(args.weights),str(args.out)) for i,c in enumerate(openings.cases)]))
    differences=[]
    for row in results:
        games=row['games']
        shares={k:g['ordinary_points_right']/g['ordinary_points'] if g['ordinary_points'] else None for k,g in games.items()}
        if all(x is not None for x in shares.values()): differences.append(shares['student']-shares['teacher'])
    rng=np.random.default_rng(1256)
    boot=np.mean(rng.choice(differences,(20000,len(differences)),replace=True),axis=1) if differences else np.array([np.nan])
    mechanisms={}
    for name in list(VARIANTS)[1:]+['alternating_vs_blocked_up','alternating_vs_blocked_down']:
        comparisons=[r['fork']['comparisons'][name] for r in results if r['fork'] is not None]
        effects=[r['paired_next_point_effect'] for r in comparisons if r['paired_next_point_effect'] is not None]
        mechanisms[name]={'pairs':len(comparisons),'resolved':len(effects),'positive':effects.count(1),'negative':effects.count(-1),
                          'unchanged':effects.count(0),'visual_response_before_ball_path':sum(r['right_action_changes_before_ball_path'] for r in comparisons)}
        if effects:
            effect_boot=np.mean(rng.choice(effects,(20000,len(effects)),replace=True),axis=1)
            mechanisms[name]['mean_paired_effect']=float(np.mean(effects))
            mechanisms[name]['family_bootstrap_95']=np.quantile(effect_boot,[.025,.975]).tolist()
    target,student=policies(args.weights)
    demo_case=next(c for c in load_holdout_cases(ROOT/'docs/evidence/pong-imitation/formal/openings/formal-openings.json') if c.id=='formal-70304')
    with PongArena() as arena:
        snapshot,_=fork(arena,demo_case,target,student,video_demo=True)
        if snapshot is None: raise RuntimeError('Video fork not reached')
        demo={'case_id':demo_case.id,'fork_frame':snapshot.frames,'fork_score':list(arena.score),'fingerprint':snapshot.fingerprint(),
              'branches':{name:branch_rollout(arena,snapshot,target,student,macro,trace=True) for name,macro in VARIANTS.items()}}
        demo_frames=snapshot.frames+sum(b['frames'] for b in demo['branches'].values())
        atomic_write_json(args.out/'video-diagnostic.json',demo)
    total_frames=openings.candidates_tried*48+sum(r['frames'] for r in results)+demo_frames
    if total_frames>protocol['frame_cap']: raise RuntimeError('Declared cap exceeded')
    summary={'families':len(results),'game_primary_pairs':len(differences),'zero_point_pairs_excluded':len(results)-len(differences),
             'right_share_student_minus_teacher':float(np.mean(differences)),'family_bootstrap_95':np.quantile(boot,[.025,.975]).tolist(),
             'wins':{k:sum(r['games'][k]['won'] for r in results) for k in ('student','teacher')},
             'timeouts':{k:sum(r['games'][k]['timeout'] for r in results) for k in ('student','teacher')},
             'mechanisms':mechanisms,'total_frames':total_frames,'frame_cap':protocol['frame_cap']}
    atomic_write_json(args.out/'summary.json',summary)
    print(json.dumps(summary),flush=True)


if __name__=='__main__': main()
