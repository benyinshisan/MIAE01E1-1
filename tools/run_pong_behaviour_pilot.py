"""Bounded seed-1 pilot for linked MIAE01 #57 / Mondayindago #17.

Uses Mondayindago's indago_lite.pong_behaviour on PYTHONPATH. All outputs live
outside Git until audited. Author: 陈博文 2260031814.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from indago_lite.pong_behaviour import candidates, fit, select
from miae01_dqn.pong_arena import PongArena, load_pong_policy
from miae01_dqn.pong_challenger import generate_normal_holdout, load_holdout_cases, _derive_seed
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file
from miae01_dqn.pong_intervention import Macro, capture, branch_rollout, outgoing_trigger, visible_geometry
from tools.import_challenger_weights import expected_weights
from tools.pong_imitation_eval import collect_excluded_observations
from tools.pong_imitation_native import load_imitation_policy

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('random', 'sampling', 'hc')
PROTOCOL = {
    'version': 'paired-behaviour-pilot-v1', 'author': '陈博文 2260031814',
    'date': '2026-12-06', 'target_seed': 1, 'target_epsilon': 0.05,
    'student': 29102, 'student_epsilon': 0.0,
    'cold_families': [88000, 88031], 'confirmation_families': [88032, 88047],
    'candidate_confirmations': 48, 'cold_candidates_per_family': 4,
    'family_frame_cap': 18000, 'demo_frame_cap': 20000,
    'total_frame_cap': 1_000_000, 'seek_decisions': 900, 'branch_horizon': 600,
    'trigger': 'first right-going ball in x=[0.14,0.45] after first ordinary point',
    'feature_source': 'current and previous observed grayscale frames only',
    'surrogate_queries_per_selection': 64, 'methods': list(METHODS),
    'surrogate_training': {'epochs': 200, 'lr': .001, 'hidden': [32, 32], 'family_validation_fraction': .25},
    'success_label': 'candidate wins next normal point and paired base does not; both resolve normally',
    'censored_pairs': 'recorded separately, excluded from binary-label fitting',
    'formal_test_openings': 'not generated or evaluated in this pilot',
    'cost_scope': 'opening generation, prefix, fork acquisition and every continuation; fitting/query/time separate',
}


def write(path, payload):
    atomic_write_json(path, payload)


def policies(weights):
    hashes = expected_weights(ROOT)
    target = load_pong_policy(Path(weights)/'agent-pong-5m-seed1.pt', hashes['agent-pong-5m-seed1.pt'], epsilon=.05)
    student = load_imitation_policy(Path(weights)/'agent-29102.pt', hashes['agent-29102.pt'], architecture='pixel-geometry')
    return target, student


def fork(arena, case, target, student, *, video_demo=False):
    target.rng = np.random.default_rng(_derive_seed(case.seed, 'target'))
    student.rng = np.random.default_rng(_derive_seed(case.seed, 'challenger'))
    obs = arena.reset(case.seed, case.prefix_list())
    if hashlib.sha256(obs.tobytes()).hexdigest() != case.obs_sha256:
        raise RuntimeError('Opening observation changed')
    point_seen = False
    for index in range(PROTOCOL['seek_decisions']):
        obs, _, _, term, trunc, info = arena.step(target(obs), student(obs))
        if info['event'] == 'normal_point':
            point_seen = True
            if video_demo:
                return capture(arena, target, student), index+1
        if point_seen and outgoing_trigger(obs):
            return capture(arena, target, student), index+1
        if term or trunc:
            break
    return None, index+1


def save_snapshot(path, snapshot):
    np.savez_compressed(path, ale=snapshot.ale, stack=np.stack(snapshot.stack), rgb=snapshot.rgb,
                        ram=snapshot.ram, metadata=np.asarray(json.dumps({k:v for k,v in asdict(snapshot).items()
                            if k not in ('ale','stack','rgb','ram')}, sort_keys=True)))


def family_job(task):
    torch.set_num_threads(1)
    case_raw, weights, out_raw, stage, model_path = task
    out = Path(out_raw)
    # Parse through the project's existing manifest contract.
    case_path = out/'openings.json'
    case = next(c for c in load_holdout_cases(case_path) if c.id == case_raw['id'])
    target, student = policies(weights)
    rng = np.random.default_rng(_derive_seed(case.seed, 'behaviour-pilot'))
    begin = time.perf_counter()
    with PongArena() as arena:
        snapshot, seek_steps = fork(arena, case, target, student)
        spent = arena.frames
        if snapshot is None:
            result = {'family': case.id, 'status': 'trigger_not_reached', 'frames': spent, 'rows': []}
        else:
            save_snapshot(out/'snapshots'/f'{case.id}.npz', snapshot)
            context = visible_geometry(np.stack(snapshot.stack)).tolist()
            if stage == 'cold':
                space = candidates()
                selected = [('cold', space[i], None) for i in rng.choice(len(space), 4, replace=False)]
            else:
                from indago_lite.pong_behaviour import PairedSurrogate
                surrogate = PairedSurrogate()
                surrogate.load_state_dict(torch.load(model_path, weights_only=True))
                surrogate.eval()
                cold = json.loads((out/'cold.json').read_text())
                seeds = [r['macro'] for f in cold['families'] for r in f['rows'] if r['eligible'] and r['improved']]
                selected = []
                for method in METHODS:
                    choice = select(method, context, surrogate, rng, seeds=seeds)
                    selected.append((method, choice.macro, asdict(choice)))
            rows = []
            for method, macro, selection in selected:
                if spent + 2*PROTOCOL['branch_horizon']*4 > PROTOCOL['family_frame_cap']:
                    break
                # Each candidate receives a fresh matched base continuation;
                # both real continuation costs are charged, including duplicates.
                base = branch_rollout(arena, snapshot, target, student, Macro('base'))
                intervention = branch_rollout(arena, snapshot, target, student, Macro(**macro))
                spent += base['frames']+intervention['frames']
                eligible = base['next_point'] is not None and intervention['next_point'] is not None
                improved = eligible and base['next_point']=='right' and intervention['next_point']=='left'
                degraded = eligible and base['next_point']=='left' and intervention['next_point']=='right'
                rows.append({'family': case.id, 'context': context, 'macro': macro, 'method': method,
                             'selection': selection, 'base': base, 'intervention': intervention,
                             'eligible': eligible, 'improved': bool(improved), 'degraded': bool(degraded),
                             'paired_effect': int(improved)-int(degraded) if eligible else None})
            result = {'family': case.id, 'status': 'complete' if len(rows)==len(selected) else 'budget_exhausted',
                      'frames': spent, 'fork_frame': snapshot.frames, 'seek_decisions': seek_steps,
                      'fork_fingerprint': snapshot.fingerprint(), 'start_obs_sha256': case.obs_sha256,
                      'snapshot_sha256': sha256_file(out/'snapshots'/f'{case.id}.npz'), 'rows': rows}
    result['seconds'] = time.perf_counter()-begin
    write(out/stage/f'{case.id}.json', result)
    return result


def run_stage(stage, cases, args, model=None):
    tasks = [(c.as_dict(), str(args.weights), str(args.out), stage, str(model) if model else None) for c in cases]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = list(pool.map(family_job, tasks))
    payload = {'families': result, 'frames': sum(r['frames'] for r in result),
               'trials': sum(len(r['rows']) for r in result)}
    write(args.out/f'{stage}.json', payload)
    print(stage, payload['trials'], 'trials', payload['frames'], 'frames', flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.out.exists():
        raise SystemExit('Use a new output directory; existing results are immutable')
    args.out.mkdir(parents=True)
    for name in ('snapshots','cold','confirmation'):
        (args.out/name).mkdir()
    write(args.out/'protocol.json', PROTOCOL)
    # Freeze exact source fingerprints before observing any new outcome.
    import indago_lite.pong_behaviour as method_module
    write(args.out/'source-freeze.json', {'protocol_sha256': sha256_file(args.out/'protocol.json'),
        'files': {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else 'Mondayindago/src/indago_lite/pong_behaviour.py': sha256_file(path)
                  for path in (Path(__file__).resolve(), ROOT/'miae01_dqn/pong_intervention.py', Path(method_module.__file__).resolve())}})
    excluded, _ = collect_excluded_observations({'prior': ROOT/'docs/evidence/pong-imitation'})
    openings = generate_normal_holdout(range(88000,88048), id_prefix='behaviour-pilot', excluded_observations=excluded)
    write(args.out/'openings.json', {'cases': [case.as_dict() for case in openings.cases]})
    preparation_frames = openings.candidates_tried*openings.prefix_length*4
    cold = run_stage('cold', openings.cases[:32], args)
    rows = [r for f in cold['families'] for r in f['rows'] if r['eligible']]
    model, metrics = fit(rows, seed=1206)
    torch.save(model.state_dict(), args.out/'surrogate.pt')
    write(args.out/'surrogate-validation.json', metrics)
    confirmed = run_stage('confirmation', openings.cases[32:], args, args.out/'surrogate.pt')
    total = preparation_frames+cold['frames']+confirmed['frames']
    if total > PROTOCOL['total_frame_cap']:
        raise RuntimeError('Pilot frame cap exceeded')
    summary = {'preparation_frames': preparation_frames, 'cold_frames': cold['frames'],
               'confirmation_frames': confirmed['frames'], 'total_frames': total, 'cap': PROTOCOL['total_frame_cap'],
               'cold_pairs': cold['trials'], 'confirmation_pairs': confirmed['trials'], 'methods': {}}
    for method in METHODS:
        rows = [r for f in confirmed['families'] for r in f['rows'] if r['method']==method]
        summary['methods'][method] = {'pairs': len(rows), 'eligible': sum(r['eligible'] for r in rows),
            'improved': sum(r['improved'] for r in rows), 'degraded': sum(r['degraded'] for r in rows),
            'unresolved': sum(not r['eligible'] for r in rows),
            'surrogate_queries': sum(r['selection']['queries'] for r in rows),
            'gradient_queries': sum(r['selection']['gradient_queries'] for r in rows)}
    write(args.out/'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
