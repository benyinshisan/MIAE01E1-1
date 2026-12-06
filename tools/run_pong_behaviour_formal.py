"""Frozen cross-target search, option learning and paired full-game evaluation.

Run after the seed-1 engineering pilot. Author: 陈博文 2260031814.
Mondayindago/src must be on PYTHONPATH. Heavy outputs remain outside Git.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import time
import platform
from datetime import datetime, timezone

import numpy as np
import torch

from indago_lite.pong_behaviour import candidates, fit, select
from miae01_dqn.pong_arena import PongArena, load_pong_policy, ball_tracker
from miae01_dqn.pong_challenger import generate_normal_holdout, load_holdout_cases, _derive_seed
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file
from miae01_dqn.pong_intervention import Macro, branch_rollout, visible_geometry
from miae01_dqn.pong_option_learning import OptionValues, OptionPolicy, option_space, replay_samples, train_selector
from tools.import_challenger_weights import expected_weights
from tools.pong_imitation_native import load_imitation_policy
from tools.pong_imitation_eval import _rollout_case, collect_excluded_observations
from tools.run_pong_behaviour_pilot import fork

ROOT=Path(__file__).resolve().parents[1]
METHODS=('random','sampling','hc')
RUN_SEEDS=(1301,1302,1303)
TRAIN_STEPS=250000


def load_models(weights, target_seed):
    hashes=expected_weights(ROOT)
    name=f'agent-pong-5m-seed{target_seed}.pt'
    return (load_pong_policy(Path(weights)/name, hashes[name], epsilon=.05),
            load_imitation_policy(Path(weights)/'agent-29102.pt',hashes['agent-29102.pt'],architecture='pixel-geometry'))


def search_job(task):
    target_seed,run_seed,weights,out_raw=task
    torch.set_num_threads(1)
    out=Path(out_raw)/f'target-{target_seed}'/f'run-{run_seed}'
    out.mkdir(parents=True)
    target,student=load_models(weights,target_seed)
    rng=np.random.default_rng(run_seed)
    # Prefix families are outcome-blind and disjoint by both seed and image hash.
    excluded,_=collect_excluded_observations({'past':ROOT/'docs/evidence/pong-imitation',
        'sealed':Path(out_raw)/'sealed', 'pilot':Path(out_raw)/'pilot-exclusions'})
    first=1_000_000+target_seed*100_000+(run_seed-1301)*10_000
    openings=generate_normal_holdout(range(first,first+128),id_prefix=f'search-t{target_seed}-r{run_seed}',excluded_observations=excluded)
    atomic_write_json(out/'search-openings.json',{'cases':[c.as_dict() for c in openings.cases]})
    preparation_frames=openings.candidates_tried*48
    cold=[]
    cold_frames=0
    method_frames={m:0 for m in METHODS}
    confirmed=[]
    missed=[]
    begin=time.perf_counter()
    with PongArena() as arena:
        for case in openings.cases[:64]:
            if preparation_frames+cold_frames+3600+4*4800>500000:
                missed.extend(c.id for c in openings.cases[:64] if c.seed>=case.seed)
                break
            snapshot,_=fork(arena,case,target,student)
            cold_frames+=arena.frames
            if snapshot is None:
                missed.append(case.id)
                continue
            context=visible_geometry(np.stack(snapshot.stack)).tolist()
            space=candidates()
            for index in rng.choice(len(space),4,replace=False):
                macro=space[index]
                base=branch_rollout(arena,snapshot,target,student,Macro('base'))
                changed=branch_rollout(arena,snapshot,target,student,Macro(**macro))
                cold_frames+=base['frames']+changed['frames']
                eligible=base['next_point'] is not None and changed['next_point'] is not None
                cold.append({'family':case.id,'context':context,'macro':macro,'method':'cold','eligible':eligible,
                    'base':base,'intervention':changed,'improved':eligible and base['next_point']=='right' and changed['next_point']=='left',
                    'degraded':eligible and base['next_point']=='left' and changed['next_point']=='right',
                    'fork_fingerprint':snapshot.fingerprint()})
        fitting_started=time.perf_counter()
        model,validation=fit([r for r in cold if r['eligible']],seed=run_seed)
        fitting_seconds=time.perf_counter()-fitting_started
        torch.save(model.state_dict(),out/'surrogate.pt')
        seeds=[r['macro'] for r in cold if r['improved']]
        common_candidate_frames=0
        for case in openings.cases[64:]:
            if preparation_frames+cold_frames+common_candidate_frames+max(method_frames.values())+3600+4800>1_000_000:
                missed.extend(c.id for c in openings.cases[64:] if c.seed>=case.seed)
                break
            snapshot,_=fork(arena,case,target,student)
            common_candidate_frames+=arena.frames
            if snapshot is None:
                missed.append(case.id)
                continue
            context=visible_geometry(np.stack(snapshot.stack)).tolist()
            for method in METHODS:
                method_rng=np.random.default_rng(_derive_seed(case.seed,f'{run_seed}-{method}'))
                query_start=time.perf_counter()
                choice=select(method,context,model,method_rng,budget=64,seeds=seeds)
                query_seconds=time.perf_counter()-query_start
                # At most 64 trials; hard per-method cap includes the full
                # standalone cold-start and common fork cost, not a third of it.
                reserved=preparation_frames+cold_frames+common_candidate_frames+method_frames[method]+4800
                if reserved>1_000_000:
                    continue
                base=branch_rollout(arena,snapshot,target,student,Macro('base'))
                changed=branch_rollout(arena,snapshot,target,student,Macro(**choice.macro))
                method_frames[method]+=base['frames']+changed['frames']
                eligible=base['next_point'] is not None and changed['next_point'] is not None
                confirmed.append({'family':case.id,'context':context,'macro':choice.macro,'method':method,'eligible':eligible,
                    'selection':asdict(choice),'query_seconds':query_seconds,'base':base,'intervention':changed,
                    'improved':eligible and base['next_point']=='right' and changed['next_point']=='left',
                    'degraded':eligible and base['next_point']=='left' and changed['next_point']=='right',
                    'fork_fingerprint':snapshot.fingerprint(),
                    'continuation_cumulative_frames':method_frames[method]})
    common=preparation_frames+cold_frames+common_candidate_frames
    costs={m:common+method_frames[m] for m in METHODS}
    if max(costs.values())>1_000_000: raise RuntimeError('Search frame cap exceeded')
    result={'target_seed':target_seed,'run_seed':run_seed,'cold':cold,'confirmed':confirmed,'missed_families':missed,
            'preparation_frames':preparation_frames,'cold_frames':cold_frames,'fork_frames':common_candidate_frames,
            'method_continuation_frames':method_frames,'standalone_method_frames':costs,
            'physical_total_frames':common+sum(method_frames.values()),'validation':validation,
            'fitting_seconds':fitting_seconds,'seconds':time.perf_counter()-begin}
    atomic_write_json(out/'search.json',result)
    print(f'search target={target_seed} run={run_seed} pairs={len(confirmed)} frames={result["physical_total_frames"]}',flush=True)
    return target_seed,run_seed,costs


def train_job(task):
    target_seed,run_seed,arm,weights,out_raw=task
    torch.set_num_threads(1)
    run=Path(out_raw)/f'target-{target_seed}'/f'run-{run_seed}'
    out=run/arm
    out.mkdir()
    search=json.loads((run/'search.json').read_text())
    auxiliary=[]
    if arm!='ordinary':
        auxiliary=replay_samples(search['cold']+[r for r in search['confirmed'] if r['method']==arm])
    # Continue ordinary learning to the assisted arm's actual training+search
    # frame count. Save at the first decision boundary reaching that count.
    checkpoints={TRAIN_STEPS}
    matches={}
    if arm=='ordinary':
        for method in ('random','hc'):
            trained=json.loads((run/method/'training.json').read_text())
            matches[method]=trained['frames']+search['standalone_method_frames'][method]
    target,student=load_models(weights,target_seed)
    begin=time.perf_counter()
    excluded={c.obs_sha256 for c in load_holdout_cases(Path(out_raw)/'sealed/openings.json')}
    network,result=train_selector(target,student,seed=run_seed,decisions=TRAIN_STEPS,
        opening_seed_start=2_000_000+target_seed*100_000+(run_seed-1301)*10_000,
        auxiliary=auxiliary,checkpoint_steps=checkpoints,frame_targets=matches,excluded_observations=excluded,out=out)
    result.update({'target_seed':target_seed,'run_seed':run_seed,'arm':arm,'cost_matched_frame_targets':matches,
                   'seconds':time.perf_counter()-begin,'search_frames':0 if arm=='ordinary' else search['standalone_method_frames'][arm]})
    atomic_write_json(out/'training.json',result)
    print(f'train target={target_seed} run={run_seed} arm={arm} steps={result["decisions"]}',flush=True)
    return target_seed,run_seed,arm,{m:v['steps'] for m,v in result['frame_checkpoints'].items()}


def model_path(run,arm,steps,label):
    return run/arm/(f'selector-cost-{label.removeprefix("ordinary-cost-")}.pt' if label.startswith('ordinary-cost-') else f'selector-{steps}.pt')


def evaluate_job(task):
    target_seed,run_seed,arm,steps,label,weights,out_raw=task
    torch.set_num_threads(1)
    root=Path(out_raw)
    run=root/f'target-{target_seed}'/f'run-{run_seed}'
    target,student=load_models(weights,target_seed)
    path=model_path(run,arm,steps,label)
    payload=torch.load(path,weights_only=True)
    if payload['options']!=option_space() or payload['steps']!=steps: raise RuntimeError('Selector manifest mismatch')
    network=OptionValues(len(option_space()))
    network.load_state_dict(payload['network'])
    network.eval()
    actor=OptionPolicy(student,network,seed=run_seed)
    class ObservedArena(PongArena):
        def step(self,right,left):
            result=super().step(right,left)
            actor.observe(result[1],result[2])
            return result
    games=[]
    begin=time.perf_counter()
    for case in load_holdout_cases(root/'sealed/openings.json'):
        actor.reset()
        games.append(_rollout_case(case,target_policy=target,challenger_policy=actor,teacher=False,
                                   ball_tracker=ball_tracker,arena_factory=ObservedArena,max_frames=18000))
    result={'target_seed':target_seed,'run_seed':run_seed,'arm':arm,'steps':steps,'label':label,
            'selector_sha256':sha256_file(path),'opening_sha256':sha256_file(root/'sealed/openings.json'),
            'games':games,'wins':sum(g['won'] for g in games),'seconds':time.perf_counter()-begin}
    atomic_write_json(run/f'evaluation-{label}.json',result)
    print(f'eval target={target_seed} run={run_seed} arm={label} wins={result["wins"]}/100',flush=True)
    return {'target_seed':target_seed,'run_seed':run_seed,'label':label,'wins':result['wins']}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--pilot',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=12)
    args=parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=False)
    atomic_write_json(args.out/'environment.json', {'started_utc':datetime.now(timezone.utc).isoformat(),
        'python':platform.python_version(),'platform':platform.platform(),'torch':torch.__version__,
        'numpy':np.__version__,'device':'cpu','workers':args.workers,'torch_threads':1})
    (args.out/'sealed').mkdir()
    (args.out/'pilot-exclusions').mkdir()
    (args.out/'pilot-exclusions/openings.json').write_bytes((args.pilot/'openings.json').read_bytes())
    protocol={'version':'cross-target-option-study-v1','date':'2026-12-06','author':'陈博文 2260031814',
        'model_sha256':expected_weights(ROOT),
        'development':'seed1 pilot completed before method freeze; no seed2/3 performance inspected',
        'targets':[1,2,3],'method_seeds':list(RUN_SEEDS),'searches':list(METHODS),'learning_arms':['ordinary','random','hc'],
        'target_epsilon':.05,'base_student':29102,'base_epsilon':0.,'device':'cpu','torch_threads_per_worker':1,
        'cold_families_per_run':64,'cold_candidates_per_family':4,'confirmation_families_per_run':64,
        'search_standalone_frame_cap_per_method':1000000,'surrogate_queries_per_selection':64,
        'learner_decisions':TRAIN_STEPS,'learner':'contextual action-value regression over base + 31 legal macros',
        'actor_context':'seven current/previous pixel geometry features and own past reward event flag',
        'replay_capacity':20000,'optimizer':'Adam lr .001','batch':64,'update_every_decisions':64,'learning_starts':1024,
        'exploration':'.30 to .05 linearly over 250k decisions; final evaluation greedy',
        'selection':'final checkpoint, no test-based selection','evaluation_opening_seeds':[950000,950099],
        'evaluation_families':100,'games_per_policy':100,'paired_family_rng':True,'maximum_game_frames':18000,
        'cost_matched_control':'ordinary continues until actual training frames reach assisted training frames plus full standalone search frames; decision-boundary overshoot is reported',
        'matrix_revision':'27 training processes with 45 checkpoint evaluations (4500 games), adding 18 ordinary cost-matched checkpoints to the original 2700-game plan before opening tests',
        'cost_scope':'all real opening/prefix/fork/continuation frames; shared physical spend and standalone method cost both reported',
        'policy_version':'base student fixed for search; auxiliary labels are identified as base-policy labels, then mixed with online actor experience',
        'confidence':'crossed bootstrap over method seeds and opening families; per-target win and paired differences',
        'success':'win-rate 95% lower bound >.5 per target; method gain separately compared against controls',
        'source_sha256':{str(p.relative_to(ROOT)):sha256_file(p) for p in
            [Path(__file__),ROOT/'miae01_dqn/pong_option_learning.py',ROOT/'miae01_dqn/pong_intervention.py']}}
    atomic_write_json(args.out/'protocol.json',protocol)
    import indago_lite.pong_behaviour as method_module
    atomic_write_json(args.out/'source-dependencies.json', {'Mondayindago/src/indago_lite/pong_behaviour.py':sha256_file(Path(method_module.__file__)),
        'tools/run_pong_behaviour_pilot.py':sha256_file(ROOT/'tools/run_pong_behaviour_pilot.py')})
    excluded,_=collect_excluded_observations({'past':ROOT/'docs/evidence/pong-imitation','pilot':args.pilot})
    openings=generate_normal_holdout(range(950000,950100),id_prefix='sealed-option',excluded_observations=excluded)
    atomic_write_json(args.out/'sealed/openings.json',{'cases':[c.as_dict() for c in openings.cases]})
    # Holdout generation inspects only legality and image uniqueness, no outcomes.
    atomic_write_json(args.out/'sealed/preparation.json',{'frames':openings.candidates_tried*48,
                      'sha256':sha256_file(args.out/'sealed/openings.json')})
    tasks=[(t,s,str(args.weights),str(args.out)) for t in (1,2,3) for s in RUN_SEEDS]
    with ProcessPoolExecutor(max_workers=min(args.workers,9)) as pool: searches=list(pool.map(search_job,tasks))
    train_tasks=[(t,s,a,str(args.weights),str(args.out)) for t,s,_ in searches for a in ('random','hc')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool: trained=list(pool.map(train_job,train_tasks))
    ordinary_tasks=[(t,s,'ordinary',str(args.weights),str(args.out)) for t,s,_ in searches]
    with ProcessPoolExecutor(max_workers=args.workers) as pool: trained+=list(pool.map(train_job,ordinary_tasks))
    eval_tasks=[]
    for t,s,a,matches in trained:
        eval_tasks.append((t,s,a,TRAIN_STEPS,a,str(args.weights),str(args.out)))
        for method,steps in matches.items():
            eval_tasks.append((t,s,a,steps,f'ordinary-cost-{method}',str(args.weights),str(args.out)))
    # All models are frozen before any sealed-game outcome is observed.
    atomic_write_json(args.out/'evaluation-freeze.json',{'protocol_sha256':sha256_file(args.out/'protocol.json'),
        'models':[{'target':t,'seed':s,'arm':a,'steps':steps,'label':label,
                   'sha256':sha256_file(model_path(args.out/f'target-{t}'/f'run-{s}',a,steps,label))}
                  for t,s,a,steps,label,_,_ in eval_tasks]})
    with ProcessPoolExecutor(max_workers=args.workers) as pool: evaluated=list(pool.map(evaluate_job,eval_tasks))
    atomic_write_json(args.out/'matrix.json',{'protocol_sha256':sha256_file(args.out/'protocol.json'),'results':evaluated})


if __name__=='__main__':main()
