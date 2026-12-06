"""Fixed-opening single-player failure collection and surrogate ranking (#25/#26).

Separate from the two-player challenger. No test outcome selects a model.
Author: 陈博文 2260031814.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from miae01_dqn.config import EnvSpec
from miae01_dqn.envs import EnvFactory
from miae01_dqn.pong_arena import load_pong_policy
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file
from miae01_dqn.pong_intervention import visible_geometry
from tools.import_challenger_weights import expected_weights

ORIGINAL='d69c13b900d9063b750f31de4dc58f0bf7260442044e42f5c3794fa783c24535'
ROOT=Path(__file__).resolve().parents[1]


def opening(case):
    env=EnvFactory(EnvSpec()).make_eval(case['seed'])
    obs,_=env.reset(seed=case['seed'])
    noops=int(env.unwrapped.ale.getFrameNumber())-8
    legal=True
    for action in case['prefix']:
        obs,reward,term,trunc,_=env.step(action)
        if reward or term or trunc:
            legal=False;break
    return env,obs,noops,legal


def rollout(task):
    case,path,digest=task
    torch.set_num_threads(1)
    target=load_pong_policy(path,digest,epsilon=0.)
    begin=time.perf_counter()
    env,obs,noops,legal=opening(case)
    try:
        assert legal and noops==case['noops'] and hashlib.sha256(obs.tobytes()).hexdigest()==case['obs_sha256']
        score=0.;decisions=0;positive=negative=0;term=trunc=False
        initial=int(env.unwrapped.ale.getFrameNumber())
        while not(term or trunc):
            obs,reward,term,trunc,_=env.step(target(obs))
            score+=reward;positive+=int(max(0,reward));negative+=int(max(0,-reward));decisions+=1
            frames=int(env.unwrapped.ale.getFrameNumber())
            if frames>=18000 and not term:trunc=True
        return {'case_id':case['id'],'score':score,'failure':score<0,'terminated':bool(term),
                'truncated':bool(trunc),'frames':frames,'opening_frames':initial,'decisions':decisions,
                'points_for':positive,'points_against':negative,'seconds':time.perf_counter()-begin,
                'checkpoint_sha256':digest,'start_obs_sha256':case['obs_sha256']}
    finally:env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original',type=Path,required=True)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--replay',type=Path)
    parser.add_argument('--case-id')
    args=parser.parse_args();torch.set_num_threads(1)
    assert sha256_file(args.original)==ORIGINAL
    if args.replay:
        case=next(x for x in json.loads(args.replay.read_text())['cases'] if x['id']==args.case_id)
        print(json.dumps(rollout((case,str(args.original),ORIGINAL)),indent=2));return
    args.out.mkdir(exist_ok=False)
    protocol={'date_utc':datetime.now(timezone.utc).isoformat(),'author':'陈博文 2260031814',
        'source_sha256':sha256_file(Path(__file__)),'target':'original laptop 2.5M seed1','target_sha256':ORIGINAL,
        'epsilon':0,'development_families':100,'holdout_pool_families':200,'K':64,'method_seed':2526,
        'features':'seven current/previous pixel geometry features at takeover; no Q/RAM/seed/future',
        'prefix':'8..32 uniformly random legal actions, reject any scored or terminated prefix; record reset NOOP count',
        'split':'unique start-observation families; first 100 development, next 200 sealed candidates',
        'selection':'MLP 7-32-32-1, Adam .001, 200 epochs, fixed seed; top64 versus random64 before evaluation',
        'failure':'raw single-player full-game score <0; truncations reported separately; cap18000 actual frames',
        'transfer':'union of confirmed holdout failures replayed on all three 5M models; duration differs from original seed1, so not a pure seed comparison',
        'budget':'at most5000 prefix-generation attempts; 100 development+128 confirmation+10 repeat+384 transfer games',
        'maximum_game_frames':11196000,'maximum_generation_frames':830000,
        'test_independence':'this legacy single-player evaluation is separate from sealed multi-agent families'}
    atomic_write_json(args.out/'protocol.json',protocol)
    rng=np.random.default_rng(2526);cases=[];seen=set();frames=0;attempts=0
    obsdir=args.out/'observations';obsdir.mkdir()
    begin=time.perf_counter()
    for seed in range(10_000_000,10_005_000):
        attempts+=1
        case={'id':f'single-{seed}','seed':seed,'prefix':rng.integers(0,6,size=int(rng.integers(8,33))).tolist()}
        env,obs,noops,legal=opening(case)
        frames+=int(env.unwrapped.ale.getFrameNumber());env.close()
        digest=hashlib.sha256(obs.tobytes()).hexdigest()
        if not legal or digest in seen:continue
        seen.add(digest);case.update({'noops':noops,'obs_sha256':digest,'features':visible_geometry(obs).tolist(),
                                     'split':'development' if len(cases)<100 else 'holdout'})
        np.savez_compressed(obsdir/f'{case["id"]}.npz',observation=obs)
        cases.append(case)
        if len(cases)==300:break
    assert len(cases)==300,'Insufficient unique legal openings within fixed preparation budget'
    atomic_write_json(args.out/'openings.json',{'cases':cases,'attempts':attempts,'preparation_frames':frames,
                                              'seconds':time.perf_counter()-begin})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        develop=list(pool.map(rollout,[(c,str(args.original),ORIGINAL) for c in cases[:100]]))
        atomic_write_json(args.out/'development.json',develop)
        torch.manual_seed(2526)
        model=nn.Sequential(nn.Linear(7,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,1))
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        x=torch.tensor([c['features'] for c in cases[:100]],dtype=torch.float32)
        y=torch.tensor([r['failure'] for r in develop],dtype=torch.float32)
        start=time.perf_counter()
        for _ in range(200):
            optimizer.zero_grad();nn.functional.binary_cross_entropy_with_logits(model(x).squeeze(1),y).backward();optimizer.step()
        fit_seconds=time.perf_counter()-start
        model.eval();torch.save(model.state_dict(),args.out/'surrogate.pt')
        start=time.perf_counter()
        with torch.no_grad():risk=model(torch.tensor([c['features'] for c in cases[100:]],dtype=torch.float32)).squeeze(1).sigmoid().tolist()
        indices={'sampling':np.argsort(-np.asarray(risk),kind='stable')[:64].tolist(),
                 'random':np.random.default_rng(2526).choice(200,64,replace=False).tolist()}
        selection={'indices':indices,'risk':risk,'fitting_seconds':fit_seconds,'selection_seconds':time.perf_counter()-start,
                   'model_sha256':sha256_file(args.out/'surrogate.pt'),'opening_sha256':sha256_file(args.out/'openings.json')}
        atomic_write_json(args.out/'selection-freeze.json',selection)
        confirmation={}
        for method in ('random','sampling'):
            records=list(pool.map(rollout,[(cases[100+i],str(args.original),ORIGINAL) for i in indices[method]]))
            confirmation[method]=records;atomic_write_json(args.out/f'{method}.json',records)
            print(method,'failures',sum(x['failure'] for x in records),flush=True)
        # Deterministic representative replay: first five failed and first five
        # nonfailed development cases, without changing the selection budget.
        chosen=[]
        for failure in (False,True):chosen.extend([r['case_id'] for r in develop if r['failure']==failure][:5])
        byid={c['id']:c for c in cases};devbyid={r['case_id']:r for r in develop}
        repeated=list(pool.map(rollout,[(byid[i],str(args.original),ORIGINAL) for i in chosen]))
        keys=('score','failure','terminated','truncated','frames','decisions','start_obs_sha256')
        checks=[{'case_id':r['case_id'],'matched':all(r[k]==devbyid[r['case_id']][k] for k in keys),'record':r} for r in repeated]
        atomic_write_json(args.out/'replay-checks.json',checks)
        assert all(r['matched'] for r in checks)
        failures=sorted({r['case_id'] for records in confirmation.values() for r in records if r['failure']})
        hashes=expected_weights(ROOT);transfer={}
        for seed in (1,2,3):
            name=f'agent-pong-5m-seed{seed}.pt'
            transfer[str(seed)]=list(pool.map(rollout,[(byid[i],str(args.weights/name),hashes[name]) for i in failures]))
            atomic_write_json(args.out/f'transfer-seed{seed}.json',transfer[str(seed)])
        summary={'development_failures':sum(x['failure'] for x in develop),'development_games':100,
                 'holdout_failures':{m:sum(x['failure'] for x in v) for m,v in confirmation.items()},
                 'transfer_unique_cases':len(failures),'transfer_failures':{s:sum(x['failure'] for x in v) for s,v in transfer.items()},
                 'replays':len(checks),'preparation_frames':frames,
                 'physical_frames':frames+sum(x['frames'] for x in develop+repeated+sum(list(confirmation.values()),[])+sum(list(transfer.values()),[]))}
        atomic_write_json(args.out/'summary.json',summary);print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
