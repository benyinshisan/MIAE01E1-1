"""Independently reconstruct one archived causal family and compare every branch.

Author: 陈博文 2260031814.
"""
import argparse
import json
from pathlib import Path
import torch
from miae01_dqn.pong_arena import PongArena
from miae01_dqn.pong_challenger import load_holdout_cases
from miae01_dqn.pong_intervention import branch_rollout
from miae01_dqn.pong_failure_search import atomic_write_json
from tools.run_pong_behaviour_pilot import policies, fork
from tools.run_pong_causal_study import VARIANTS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--case-id',required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(1)
    original=json.loads((args.evidence/'cases'/f'{args.case_id}.json').read_text())
    case=next(c for c in load_holdout_cases(args.evidence/'openings.json') if c.id==args.case_id)
    target,student=policies(args.weights)
    with PongArena() as arena:
        snapshot,_=fork(arena,case,target,student)
        assert snapshot is not None and snapshot.fingerprint()==original['fork']['fingerprint']
        preparation=arena.frames;checks=[]
        for name,macro in VARIANTS.items():
            observed=branch_rollout(arena,snapshot,target,student,macro,trace=True)
            checks.append({'variant':name,'matched':observed==original['fork']['branches'][name],
                           'actual_frames':observed['frames']})
    result={'author':'陈博文 2260031814','case_id':args.case_id,'fork_fingerprint':snapshot.fingerprint(),
            'checks':checks,'actual_frames':preparation+sum(r['actual_frames'] for r in checks),
            'all_matched':all(c['matched'] for c in checks)}
    atomic_write_json(args.out,result)
    print(json.dumps(result))
    assert result['all_matched'],'Archived branch traces changed'


if __name__=='__main__':main()
