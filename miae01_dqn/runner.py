"""CLI, logging and experiment assembly (Issue #8, checkpoint/resume #40)."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Mapping

import numpy as np
import torch

from miae01_dqn.checkpoint import (
    CHECKPOINT_FILENAME,
    FORMAT,
    VERSION,
    CheckpointError,
    atomic_save_checkpoint,
    capture_global_rng,
    config_digest,
    config_from_dict,
    config_to_dict,
    exclusive_run_directory,
    load_checkpoint,
    resolve_resume_path,
    restore_global_rng,
    runtime_versions,
)
from miae01_dqn.config import RunConfig


def write_json(path: Path, data: Any) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding='utf-8')
    # Windows readers/antivirus can briefly deny replacement of an open file.
    # Keep the old complete JSON visible and retry instead of aborting training.
    for attempt in range(100):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.05)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Replace a small file with fsynced bytes, retrying Windows reader locks."""
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    for attempt in range(100):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.05)


class Logger:
    def __init__(
        self,
        run_dir: Path,
        *,
        append: bool = False,
        elapsed_offset: float = 0.0,
    ):
        from torch.utils.tensorboard import SummaryWriter
        self.run_dir = Path(run_dir)
        self.writer = SummaryWriter(str(run_dir))
        self.file = (self.run_dir / 'metrics.jsonl').open(
            'a' if append else 'w', encoding='utf-8'
        )
        self.started = time.perf_counter()
        self.elapsed_offset = float(elapsed_offset)

    def flush(self) -> None:
        self.file.flush()
        self.writer.flush()

    def metrics_state(self) -> dict[str, Any]:
        """Exact byte prefix of ``metrics.jsonl`` at a consistent boundary."""
        self.file.flush()
        data = (self.run_dir / 'metrics.jsonl').read_bytes()
        return {
            'lines': data.count(b'\n'),
            'bytes': len(data),
            'sha256': hashlib.sha256(data).hexdigest(),
        }

    def scalar(self, tag: str, value: float, step: int) -> None:
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f'non-finite metric {tag}')
        self.writer.add_scalar(tag, value, step)
        self.file.write(json.dumps({'tag': tag, 'value': value, 'step': step}) + '\n')
        if tag == 'SPS':
            import psutil
            memory = psutil.Process().memory_info().rss
            self.writer.add_scalar('rss_bytes', memory, step)
            write_json(self.run_dir / 'progress.json', {'agent_steps': step,
                       'sps': value, 'rss_bytes': memory,
                       'wall_clock_s': self.elapsed_offset +
                       time.perf_counter() - self.started})
            self.file.flush()
            self.writer.flush()
            if step % 25000 == 0 or step == 5000:
                print(f'step={step} SPS={value:.1f} RSS={memory / 2**30:.2f} GiB', flush=True)

    def text(self, tag: str, text: str) -> None:
        self.writer.add_text(tag, text)

    def close(self) -> None:
        self.writer.close()
        self.file.close()


def build_config(cli_or_yaml: Mapping[str, Any]) -> RunConfig:
    values = dict(cli_or_yaml)
    config_path = values.pop('config', None)
    smoke = values.pop('smoke', False)
    flat = {}
    if config_path:
        import yaml
        loaded = yaml.safe_load(Path(config_path).read_text(encoding='utf-8'))
        if not isinstance(loaded, dict):
            raise ValueError('configuration file must contain a mapping')
        for key, value in loaded.items():
            if isinstance(value, dict):
                flat.update({f'{key}.{k}': v for k, v in value.items()})
            else:
                flat[key] = value
    flat.update({k.replace('-', '_'): v for k, v in values.items() if v is not None})
    if smoke:
        # Explicit engineering profile: learn during smoke without allocating 5.6GB.
        flat.update({'algo.total_agent_steps': 5000, 'algo.replay_start_frames': 1000})
        if 'replay_capacity' not in flat and 'algo.replay_capacity' not in flat:
            flat['algo.replay_capacity'] = 5000
        if 'episodes' not in flat and 'eval.episodes' not in flat:
            flat['eval.episodes'] = 2
    cfg = RunConfig().with_overrides(**flat)
    if cfg.algo.replay_capacity < 2:
        raise ValueError('replay capacity must be >= 2')
    _validate_runner_env(cfg)
    if not cfg.run.run_name:
        name = re.sub(r'[^A-Za-z0-9_.-]', '-', cfg.env.env_id)
        ts = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        cfg = cfg.with_overrides(run_name=f'{name}__seed{cfg.run.seed}__cap{cfg.algo.replay_capacity}__{ts}')
    if cfg.run.run_name in ('.', '..'):
        raise ValueError('run_name must identify a child directory')
    return cfg


def _validate_runner_env(cfg: RunConfig) -> None:
    if cfg.env.frameskip != 1 or not cfg.env.max_and_skip:
        raise ValueError('runner requires ALE frameskip=1 and MaxAndSkip enabled')


def _configure_torch_runtime() -> None:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    _configure_torch_runtime()


# --------------------------------------------------------------------------
# resume helpers
# --------------------------------------------------------------------------
def _merge_resume_config(
    requested: RunConfig, stored: RunConfig, start_step: int
) -> RunConfig:
    """Allow budget/checkpoint controls to change; reject algorithm changes."""
    for name in ('env', 'optim', 'eval'):
        if asdict(getattr(requested, name)) != asdict(getattr(stored, name)):
            raise ValueError(
                f"cannot resume with a different {name} configuration; "
                "exact continuity requires the checkpoint's values"
            )
    requested_algo = asdict(requested.algo)
    stored_algo = asdict(stored.algo)
    requested_algo.pop('total_agent_steps')
    stored_algo.pop('total_agent_steps')
    if requested_algo != stored_algo:
        raise ValueError(
            "cannot resume with different algorithm hyperparameters; "
            "only algo.total_agent_steps may extend a run"
        )
    if requested.run.seed != stored.run.seed:
        raise ValueError("cannot resume with a different run.seed")
    if requested.run.device != stored.run.device:
        raise ValueError(
            "cannot resume on a different device; CPU/CUDA trajectories are not "
            "bit-identical"
        )
    total = int(requested.algo.total_agent_steps)
    if total < start_step:
        raise ValueError(
            f"requested total_agent_steps {total} is below the checkpoint step "
            f"{start_step}"
        )
    return stored.with_overrides(
        **{
            'algo.total_agent_steps': total,
            'run.save_checkpoints': requested.run.save_checkpoints,
            'run.checkpoint_every_steps': requested.run.checkpoint_every_steps,
        }
    )


def _restore_metrics_prefix(run_dir: Path, metrics: Mapping[str, Any]) -> None:
    path = run_dir / 'metrics.jsonl'
    data = path.read_bytes() if path.exists() else b''
    lines = int(metrics['lines'])
    size = int(metrics['bytes'])
    chunks = data.splitlines(keepends=True)
    if len(chunks) < lines:
        raise CheckpointError(
            f"metrics.jsonl has {len(chunks)} lines but the checkpoint expects "
            f"at least {lines}"
        )
    prefix = b''.join(chunks[:lines])
    if len(prefix) != size:
        raise CheckpointError(
            f"metrics.jsonl prefix is {len(prefix)} bytes, checkpoint recorded {size}"
        )
    if hashlib.sha256(prefix).hexdigest() != metrics['sha256']:
        raise CheckpointError(
            "metrics.jsonl prefix does not match the checkpoint; refusing to "
            "resume from a different run's log"
        )
    # Drop rows written after the checkpoint (for example before an ungraceful
    # kill). TensorBoard event files are append-only and keep their history.
    if len(data) != len(prefix):
        _atomic_write_bytes(path, prefix)


def _write_resolved_config(run_dir: Path, cfg: RunConfig) -> None:
    """Keep config.json consistent with a resumed/extended budget.

    ``summary.py`` rejects a run whose recorded total differs from the actual
    step count. The pre-resume configuration is retained once as
    ``config.initial.json`` for traceability.
    """
    target = run_dir / 'config.json'
    serialized = json.loads(json.dumps(asdict(cfg), default=str))
    if target.exists():
        try:
            previous = json.loads(target.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            previous = None
        initial = run_dir / 'config.initial.json'
        if previous is not None and previous != serialized and not initial.exists():
            write_json(initial, previous)
    write_json(target, serialized)


def _prepare_resume(
    run_dir: Path, checkpoint: Mapping[str, Any], start_step: int
) -> None:
    if (run_dir / 'result.json').exists():
        raise FileExistsError(
            f"{run_dir} already has result.json; refusing to overwrite a completed run"
        )
    failure = run_dir / 'failure.json'
    if failure.exists():
        os.replace(failure, run_dir / 'failure.previous.json')
    _restore_metrics_prefix(run_dir, checkpoint['metrics'])
    write_json(run_dir / 'evaluations.json', list(checkpoint['evaluations']))

    resume_log = run_dir / 'resume.json'
    records = []
    if resume_log.exists():
        try:
            loaded = json.loads(resume_log.read_text(encoding='utf-8'))
            if isinstance(loaded, list):
                records = loaded
        except (OSError, ValueError):
            records = []
    records.append({
        'from_step': int(start_step),
        'checkpoint_step': int(checkpoint['step']),
        'resumed_at_utc': datetime.now(timezone.utc).isoformat(),
        'versions': runtime_versions(checkpoint['device']),
    })
    write_json(resume_log, records)


def _environment_metadata(cfg: RunConfig) -> dict[str, Any]:
    import psutil
    return {
        **runtime_versions(cfg.run.device),
        'device': cfg.run.device,
        'device_name': torch.cuda.get_device_name(cfg.run.device) if cfg.run.device.startswith('cuda') else 'cpu',
        'available_memory_bytes': psutil.virtual_memory().available,
    }


def _validate_runtime(cfg: RunConfig) -> None:
    _validate_runner_env(cfg)
    if cfg.run.device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is unavailable')


def run_experiment(
    cfg: RunConfig | None = None,
    *,
    resume_from: str | Path | None = None,
    resume_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if resume_from is not None:
        resume_path = resolve_resume_path(resume_from)
        run_dir = resume_path.parent
        if not resume_path.is_file():
            raise CheckpointError(f'checkpoint does not exist: {resume_path}')
        with exclusive_run_directory(run_dir):
            checkpoint = load_checkpoint(resume_path, decode_buffer=False)
            stored_cfg = config_from_dict(checkpoint['config'])
            if cfg is None:
                cfg = stored_cfg
                if resume_overrides:
                    cfg = cfg.with_overrides(**dict(resume_overrides))
            elif resume_overrides:
                raise ValueError('pass either resume_overrides or an explicit RunConfig')
            start_step = int(checkpoint['step'])
            cfg = _merge_resume_config(cfg, stored_cfg, start_step)
            if cfg.run.run_dir.resolve() != run_dir.resolve():
                cfg = cfg.with_overrides(**{
                    'run.log_dir': run_dir.parent,
                    'run.run_name': run_dir.name,
                })
            _validate_runtime(cfg)
            return _run_experiment(cfg, run_dir, checkpoint, start_step)

    if cfg is None:
        raise ValueError('run_experiment needs a RunConfig or resume_from')
    if resume_overrides:
        raise ValueError('resume_overrides is only valid with resume_from')
    _validate_runtime(cfg)
    run_dir = Path(cfg.run.run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    with exclusive_run_directory(run_dir):
        return _run_experiment(cfg, run_dir, None, 0)


def _run_experiment(
    cfg: RunConfig, run_dir: Path, checkpoint: dict[str, Any] | None, start_step: int
) -> dict[str, Any]:
    from miae01_dqn.agent import Agent
    from miae01_dqn.buffer import ReplayBuffer
    from miae01_dqn.envs import EnvFactory
    from miae01_dqn.evaluator import Evaluator
    from miae01_dqn.network import QNetwork
    from miae01_dqn.trainer import Trainer

    if checkpoint is None:
        seed_everything(cfg.run.seed)
        write_json(run_dir / 'config.json', asdict(cfg))
        write_json(run_dir / 'environment.json', _environment_metadata(cfg))
    else:
        _configure_torch_runtime()
        if not run_dir.is_dir():
            raise CheckpointError(f'checkpoint parent is not a run directory: {run_dir}')
        _prepare_resume(run_dir, checkpoint, start_step)
        _write_resolved_config(run_dir, cfg)
        if not (run_dir / 'environment.json').exists():
            write_json(run_dir / 'environment.json', _environment_metadata(cfg))

    elapsed_offset = float(checkpoint['elapsed_s']) if checkpoint else 0.0
    logger = Logger(run_dir, append=checkpoint is not None, elapsed_offset=elapsed_offset)
    if checkpoint is not None:
        import psutil
        write_json(run_dir / 'progress.json', {
            'agent_steps': start_step,
            'sps': 0.0,
            'rss_bytes': psutil.Process().memory_info().rss,
            'wall_clock_s': elapsed_offset,
        })
    evaluations: list[dict[str, Any]] = (
        list(checkpoint['evaluations']) if checkpoint else []
    )
    started = time.perf_counter()
    resume_count = int(checkpoint.get('resume_count', 0)) + 1 if checkpoint else 0
    saving = [False]
    saved_step = [start_step if checkpoint else -1]

    try:
        factory = EnvFactory(cfg.env)
        buffer = ReplayBuffer(cfg.algo.replay_capacity, factory.obs_shape(), seed=cfg.run.seed)
        agent = Agent(QNetwork(factory.obs_shape(), factory.n_actions()), buffer, cfg.algo,
                      cfg.optim, cfg.run.device, seed=cfg.run.seed)
        baselines = {'random_score': -20.7, 'human_score': 9.3} if cfg.env.env_id == 'ALE/Pong-v5' else {}
        evaluator = Evaluator(agent, factory, cfg.eval, seed=cfg.run.seed + 10000,
                              action_repeat=cfg.env.action_repeat, **baselines)
        if checkpoint is not None:
            # The replay arrays are still encoded (mmap-backed tensors): the
            # buffer copies them once into its preallocated ring. Release the
            # views immediately so the checkpoint file is not held open.
            buffer.load_state_dict(checkpoint['buffer'])
            agent.load_state_dict(checkpoint['agent'])
            evaluator.load_state_dict(checkpoint['evaluator'])
            checkpoint['buffer'] = None
            checkpoint['agent'] = None
            checkpoint['evaluator'] = None

        def evaluate(agent_steps):
            result = evaluator.evaluate(agent_steps * cfg.algo.action_repeat)
            record = dict(result._asdict())
            if baselines:
                record['normalized'] = result.normalized
            evaluations.append(record)
            write_json(run_dir / 'evaluations.json', evaluations)
            logger.scalar('eval/mean', result.mean, result.at_frame)
            logger.scalar('eval/std', result.std, result.at_frame)
            print(f'evaluation frame={result.at_frame} mean={result.mean:.3f}', flush=True)

        trainer = Trainer(cfg, agent, factory, buffer, logger, on_eval=evaluate)

        def save_checkpoint(step: int) -> None:
            if saving[0]:
                return
            saving[0] = True
            try:
                logger.flush()
                trainer_state = trainer.state_dict()
                if int(trainer_state['agent_steps']) != int(step):
                    raise CheckpointError(
                        'trainer state advanced during checkpoint: '
                        f"{trainer_state['agent_steps']} vs {step}"
                    )
                payload = {
                    'format': FORMAT,
                    'version': VERSION,
                    'created_utc': datetime.now(timezone.utc).isoformat(),
                    'step': int(step),
                    'config': config_to_dict(cfg),
                    'config_sha256': config_digest(config_to_dict(cfg)),
                    'versions': runtime_versions(cfg.run.device),
                    'device': cfg.run.device,
                    'rng': capture_global_rng(),
                    'agent': agent.state_dict(),
                    'buffer': buffer.state_dict(copy=False),
                    'trainer': trainer_state,
                    'evaluator': evaluator.state_dict(),
                    'metrics': logger.metrics_state(),
                    'evaluations': list(evaluations),
                    'elapsed_s': elapsed_offset + time.perf_counter() - started,
                    'resume_count': resume_count,
                }
                atomic_save_checkpoint(run_dir / CHECKPOINT_FILENAME, payload)
                saved_step[0] = int(step)
            finally:
                saving[0] = False

        # Restore global RNG after all constructors (network initialization
        # consumes PyTorch randomness) and immediately before training.
        if checkpoint is not None:
            restore_global_rng(checkpoint['rng'])

        # Full training-state checkpoints are opt-in only. --save-checkpoints
        # remains the legacy final agent.pt switch; otherwise a 200k run would
        # unexpectedly write a 5.6 GB archive at the end.
        save_enabled = cfg.run.checkpoint_every_steps > 0
        on_interrupt = save_checkpoint if save_enabled else None
        trained = trainer.run(
            start_step=start_step,
            state=checkpoint['trainer'] if checkpoint is not None else None,
            on_checkpoint=save_checkpoint if cfg.run.checkpoint_every_steps > 0 else None,
            on_interrupt=on_interrupt,
            capture_final_state=save_enabled,
        )
        if trained.agent_steps != cfg.algo.total_agent_steps:
            raise RuntimeError(
                f"training ended at step {trained.agent_steps}, "
                f"expected {cfg.algo.total_agent_steps}"
            )
        final_evaluation_pending = not evaluations or evaluations[-1]['at_frame'] != trained.frames
        if final_evaluation_pending:
            evaluate(trained.agent_steps)
        if not evaluations or evaluations[-1]['at_frame'] != trained.frames:
            raise RuntimeError('final evaluation is missing; refusing to mark run complete')

        final_checkpoint_current = (
            saved_step[0] == trained.agent_steps
            and trained.agent_steps > start_step
            and not final_evaluation_pending
        )
        if save_enabled and not final_checkpoint_current:
            save_checkpoint(trained.agent_steps)
        if cfg.run.save_checkpoints:
            # Historical, backwards-compatible final artifact: weights only.
            # This stays the only artifact produced by --save-checkpoints when
            # --checkpoint-every-steps is absent.
            torch.save(agent.state_dict(), run_dir / 'agent.pt')
        logger.flush()
        plot_run(run_dir)
        import psutil
        result = {
            'status': 'complete',
            'train': trained._asdict(),
            'evaluation': evaluations[-1],
            'wall_clock_s': elapsed_offset + time.perf_counter() - started,
            'rss_bytes': psutil.Process().memory_info().rss,
            'run_dir': str(run_dir),
            'evaluations': evaluations,
            'resumed_from_step': start_step if checkpoint is not None else 0,
            'checkpoint_step': saved_step[0],
        }
        write_json(run_dir / 'result.json', result)
    except BaseException as exc:
        write_json(run_dir / 'failure.json', {'type': type(exc).__name__, 'message': str(exc)})
        raise
    finally:
        logger.close()
    return result


def plot_run(run_dir: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    records = [json.loads(line) for line in (run_dir / 'metrics.jsonl').read_text().splitlines()]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
    for axis, tag, label in zip(axes, ['episodic_return', 'td_loss'], ['Raw episode return', 'Mean TD Huber loss']):
        points = [r for r in records if r['tag'] == tag]
        axis.plot([r['step'] for r in points], [r['value'] for r in points], linewidth=1)
        axis.set(xlabel='Agent steps', ylabel=label)
        axis.grid(alpha=0.25)
    fig.savefig(run_dir / 'curves.png', dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Nature DQN replication')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--config')
    parser.add_argument(
        '--resume-from', '--resume', dest='resume_from', metavar='RUN_OR_CHECKPOINT'
    )
    for name, kind in [('seed', int), ('replay-capacity', int), ('device', str),
                       ('total-agent-steps', int), ('log-dir', str), ('run-name', str),
                       ('episodes', int), ('replay-start-frames', int),
                       ('checkpoint-every-steps', int)]:
        parser.add_argument('--' + name, type=kind, default=None)
    parser.add_argument('--save-checkpoints', action='store_true', default=None)
    args = vars(parser.parse_args(argv))
    resume_from = args.pop('resume_from', None)
    if resume_from:
        if args.get('config') or args.get('smoke'):
            raise ValueError('--config/--smoke cannot be combined with --resume-from')
        # argparse materialises the store_true default as False; it is not an
        # override and RunConfig has no smoke field. Only explicit, non-default
        # knobs may reach with_overrides().
        overrides = {
            key: value for key, value in args.items()
            if value is not None
            and key not in {'config', 'smoke', 'log_dir', 'run_name', 'resume_from'}
        }
        result = run_experiment(None, resume_from=resume_from, resume_overrides=overrides)
    else:
        cfg = build_config(args)
        result = run_experiment(cfg)
    print(json.dumps(result, default=str), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
