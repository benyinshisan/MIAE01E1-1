"""Recompute archived capacity outcomes without retraining. 陈博文 2260031814."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev, pstdev


def flatten(d, prefix=''):
    out = {}
    for key, value in d.items():
        name = prefix + key
        if isinstance(value, dict):
            out.update(flatten(value, name + '.'))
        else:
            out[name] = value
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for capacity in (50000, 100000, 200000):
        for seed in (1, 2, 3):
            run = args.root / f'runs/seed{seed}_cap{capacity//1000}k_complete'
            def read(name):
                return json.loads((run / name).read_text(encoding='utf-8'))
            result = read('result.json')
            ev = read('evaluations.json')
            rounds = ev if isinstance(ev, list) else ev.get('evaluations', ev.get('rounds'))
            assert len(rounds) == 10, run
            scores = result['evaluation']['scores']
            assert len(scores) == 30 and rounds[-1]['scores'] == scores, run
            assert math.isclose(mean(scores), result['evaluation']['mean'], abs_tol=1e-12)
            assert math.isclose(pstdev(scores), result['evaluation']['std'], abs_tol=1e-12)
            assert result['train']['agent_steps'] == 2500000
            assert result['train']['updates'] == 621875
            config = flatten(read('config.json'))
            basepath = args.root / f'runs/seed{seed}_cap200k_complete/config.json'
            base = flatten(json.loads(basepath.read_text(encoding='utf-8')))
            diffs = {k: {'reference': base.get(k), 'used': config.get(k)}
                     for k in sorted(base.keys() | config.keys()) if base.get(k) != config.get(k)}
            rows.append({'capacity':capacity, 'seed':seed, 'mean':mean(scores),
                         'population_sd':pstdev(scores), 'configuration_differences':diffs,
                         'environment':read('environment.json'),
                         'files_sha256':{f:hashlib.sha256((run/f).read_bytes()).hexdigest()
                                         for f in ('config.json','evaluations.json','result.json','environment.json')}})
    groups = []
    baseline = [x['mean'] for x in rows if x['capacity'] == 200000]
    for capacity in (50000, 100000, 200000):
        scores = [x['mean'] for x in rows if x['capacity'] == capacity]
        gains = [a-b for a,b in zip(scores,baseline)]
        groups.append({'capacity':capacity, 'seed_means':scores,'mean':mean(scores),
                       'sample_sd':stdev(scores), 'differences_vs_200k':gains,
                       'mean_difference':mean(gains),'difference_sample_sd':stdev(gains)})
    out = {'reviewer':'陈博文 2260031814','date':'2026-12-06',
           'source_main':'f1ef6ae4ac301515a524a603a783e8e18e0df5a5',
           'scope':'Archived score and configuration audit; no new training or capacity weight replay.',
           'comparison_note':'All decision budgets match. Original 200k seed 1 uses RTX 3080 Laptop; the six new runs use RTX 4070 Ti SUPER. Versions and checkpoint cadence also differ; paired seed names alone do not isolate capacity.',
           'groups':groups,'runs':rows}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(groups,ensure_ascii=False))


if __name__ == '__main__':
    main()
