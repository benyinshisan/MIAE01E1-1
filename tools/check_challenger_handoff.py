"""Check supplied models and replay student 29102 without changing archived protocols.

Author: 陈博文 2260031814. Run from the repository root with python -m tools.check_challenger_handoff.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from miae01_dqn.pong_arena import PongArena, load_pong_policy
from miae01_dqn.pong_challenger import evaluate_cases, load_holdout_cases
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file
from tools.import_challenger_weights import expected_weights
from tools.pong_imitation_native import load_imitation_policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--disable-tf32', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    root = Path(__file__).resolve().parents[1]
    expected = expected_weights(root)
    formal = root / 'docs/evidence/pong-imitation/formal'
    freeze = json.loads((formal / 'formal-freeze.json').read_text())
    opening_path = formal / 'openings/formal-openings.json'
    assert sha256_file(opening_path) == freeze['opening_sha256']
    assert sha256_file(formal / 'formal-protocol.json') == freeze['protocol_sha256']
    rows = []
    with PongArena() as arena:
        observation = arena.reset(seed=70304)
        for name, sha in expected.items():
            if name == 'agent-29102.pt':
                policy = load_imitation_policy(args.weights / name, sha, architecture='pixel-geometry', device=args.device)
            else:
                policy = load_pong_policy(args.weights / name, sha, device=args.device, epsilon=0.05)
            tensors = list(policy.network.parameters())
            assert all(torch.isfinite(tensor).all() for tensor in tensors)
            q = policy.q_values(observation)
            assert q.shape == (6,) and np.isfinite(q).all()
            rows.append({'name': name, 'sha256': sha, 'parameters': sum(t.numel() for t in tensors),
                         'finite_parameters': True, 'output': q.tolist()})
    target = load_pong_policy(args.weights / 'agent-pong-5m-seed1.pt', expected['agent-pong-5m-seed1.pt'], device=args.device, epsilon=0.05)
    student = load_imitation_policy(args.weights / 'agent-29102.pt', expected['agent-29102.pt'], architecture='pixel-geometry', device=args.device)
    all_cases = load_holdout_cases(opening_path)
    positions = (0, 4, 49, 99)
    original = json.loads((formal / 'formal-seed-29102.json').read_text())['games']
    comparisons = []
    start = time.perf_counter()
    for position in positions:
        observed = evaluate_cases([all_cases[position]], target_policy=target, challenger_policy=student).as_dict()['records'][0]
        keys = ('case_id', 'start_obs_sha256', 'challenger_score', 'target_score', 'terminated', 'truncated',
                'frames', 'decisions', 'ordinary_points', 'serve_penalties')
        differences = {key: {'archived': original[position][key], 'observed': observed[key]}
                       for key in keys if observed[key] != original[position][key]}
        comparisons.append({'position': position, 'matched': not differences, 'differences': differences, 'record': observed})
        print(json.dumps({'case_id': observed['case_id'], 'matched': not differences,
                          'score_left_right': [observed['challenger_score'], observed['target_score']]}), flush=True)
    report = {'author': '陈博文 2260031814', 'date': '2026-12-06', 'device': args.device,
              'python': platform.python_version(), 'platform': platform.platform(),
              'torch': torch.__version__, 'numpy': np.__version__, 'models': rows,
              'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
              'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
              'cudnn_version': torch.backends.cudnn.version(),
              'opening_sha256': freeze['opening_sha256'], 'replays': comparisons,
              'seconds': time.perf_counter() - start, 'all_replays_match': all(row['matched'] for row in comparisons)}
    atomic_write_json(args.out, report)
    if not report['all_replays_match']:
        raise SystemExit('Replay differences recorded; diagnose before using these results as reproduction evidence.')


if __name__ == '__main__':
    main()
