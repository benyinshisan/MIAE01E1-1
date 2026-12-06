"""Evaluate the unchanged student and rule teacher on the frozen test families.

Supplementary descriptive baselines, never used to select or update a model.
Author: 陈博文 2260031814.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import time
import torch

from miae01_dqn.pong_arena import PongArena, ball_tracker
from miae01_dqn.pong_challenger import load_holdout_cases
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file
from tools.pong_imitation_eval import _rollout_case
from tools.run_pong_behaviour_formal import load_models


def evaluate(task):
    target_seed, kind, weights, openings, output = task
    torch.set_num_threads(1)
    target, student = load_models(weights, target_seed)
    begin = time.perf_counter()
    games = [_rollout_case(case, target_policy=target, challenger_policy=student,
                          teacher=kind == 'teacher', ball_tracker=ball_tracker,
                          arena_factory=PongArena, max_frames=18000)
             for case in load_holdout_cases(openings)]
    result = {'target_seed':target_seed, 'policy':kind, 'games':games,
              'wins':sum(game['won'] for game in games),
              'seconds':time.perf_counter()-begin,
              'opening_sha256':sha256_file(openings)}
    atomic_write_json(Path(output)/f'target-{target_seed}-{kind}.json', result)
    print(f'reference target={target_seed} policy={kind} wins={result["wins"]}/100', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--openings', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    atomic_write_json(args.out/'protocol.json', {
        'recorded_utc':datetime.now(timezone.utc).isoformat(),
        'author':'陈博文 2260031814', 'source_sha256':sha256_file(Path(__file__)),
        'targets':[1,2,3], 'policies':['student-29102','rule-teacher'],
        'families':100, 'games':600, 'maximum_game_frames':18000,
        'maximum_actual_frames':10800000,
        'target_epsilon':.05, 'student_epsilon':0., 'device':'cpu',
        'opening_sha256':sha256_file(args.openings),
        'role':'Descriptive unchanged-policy references on the same sealed families; no training or model selection.',
        'matrix_scope':'Separate from the 4500-game learned-policy comparison; additional cost reported.'})
    tasks = [(t,k,str(args.weights),str(args.openings),str(args.out))
             for t in (1,2,3) for k in ('student','teacher')]
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(evaluate,tasks))


if __name__ == '__main__':
    main()
