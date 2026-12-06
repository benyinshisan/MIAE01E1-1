"""Three 16k-decision engineering checks (48k total) on seed 1 only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import torch
from miae01_dqn.pong_option_learning import replay_samples, train_selector
from miae01_dqn.pong_failure_search import atomic_write_json
from tools.run_pong_behaviour_pilot import policies


def job(task):
    arm, weights, pilot, out = task
    torch.set_num_threads(1)
    target, student = policies(weights)
    cold = json.loads((Path(pilot)/'cold.json').read_text())
    confirm = json.loads((Path(pilot)/'confirmation.json').read_text())
    rows = [] if arm=='ordinary' else [r for f in cold['families'] for r in f['rows']]
    if arm!='ordinary':
        rows += [r for f in confirm['families'] for r in f['rows'] if r['method']==arm]
    start = time.perf_counter()
    directory = Path(out)/arm
    directory.mkdir()
    model, result = train_selector(target, student, seed=1210, decisions=16000, opening_seed_start=89000,
                                   auxiliary=replay_samples(rows), checkpoint_steps=(16000,), out=directory)
    result['seconds'] = time.perf_counter()-start
    atomic_write_json(directory/'training.json', result)
    return arm, result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--pilot', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args=p.parse_args()
    args.out.mkdir(exist_ok=False)
    atomic_write_json(args.out/'protocol.json', {'version':'option-learning-engineering-v1', 'target_seed':1,
        'arms':['ordinary','random','hc'], 'decisions_per_arm':16000, 'total_decisions':48000,
        'selector':'7-64-64-32 contextual action-value regression', 'batch':64, 'update_every_decisions':64,
        'learning_starts':1024, 'lr':.001, 'replay_capacity':20000, 'seed':1210,
        'training_opening_seed_start':89000, 'label':'next ordinary point, left=+1 right=-1',
        'checkpoint_selection':'final', 'author':'陈博文 2260031814'})
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = dict(pool.map(job, [(a,str(args.weights),str(args.pilot),str(args.out)) for a in ('ordinary','random','hc')]))
    atomic_write_json(args.out/'summary.json', results)
    print(json.dumps({a: {k:r[k] for k in ('decisions','frames','updates','seconds')} for a,r in results.items()}), flush=True)


if __name__=='__main__':
    main()
