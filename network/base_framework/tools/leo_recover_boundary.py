from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from tmc_net.leo_compact import atomic_json


def rollback(run_root, seed, *, confirm_discard_uncommitted=False):
    root = Path(run_root).resolve()
    if (ROOT / 'runs/worker.lock').exists():
        raise RuntimeError('Stop the owned campaign at a boundary before recovery')
    path = root / 'checkpoints/tmc/leo' / ('seed_' + str(seed)) / 'victim_progress.json'
    progress = json.loads(path.read_text(encoding='utf-8'))
    if not progress.get('pending_episode') or progress['victim_seed'] != seed:
        raise ValueError('No matching uncommitted LEO victim episode')
    prior_attempt=(root/progress['pending_episode']['attempt_dir']).resolve()
    prior_attempt.relative_to(root)
    if (prior_attempt/'victim_training_receipt.json').is_file():
        raise RuntimeError('A complete receipt exists: normal resume recovers metadata without repeating this episode')
    if not confirm_discard_uncommitted:
        return dict(status='RECOVERY_REVIEW_ONLY', progress=progress,
                    action='explicit rollback discards partial learned state, preserves all artifacts and costs')
    predecessor = progress.get('checkpoint')
    if predecessor:
        checkpoint = (root / predecessor).resolve()
        checkpoint.relative_to(root)
        if not (checkpoint / 'training_state.pkl').is_file() or not (checkpoint / 'identity.json').is_file():
            raise RuntimeError('Reliable predecessor checkpoint missing')
    elif progress['next_episode'] != 0:
        raise RuntimeError('Only episode zero may restart from pinned author initialization')
    failed = list(progress.get('discarded_uncommitted_attempts', []))
    failed.append(dict(reservation=progress['pending_episode'], observed_progress=progress.get('observed_progress'),
                       failure_checkpoint=progress.get('failure_checkpoint'), error=progress.get('error'),
                       costs_still_counted=True, reliable_predecessor=predecessor))
    audit = path.parent / ('victim_recovery_%03d.json' % len(failed))
    if audit.exists():
        raise FileExistsError('Recovery audit must be immutable')
    atomic_json(audit, dict(before=progress, action='ROLLBACK_TO_PREVIOUS_COMPLETE_EPISODE',
                           no_native_calls=True, discarded_attempt=failed[-1]))
    progress.update(status='COMPLETE_EPISODE_BOUNDARY', pending_episode=None,
                    discarded_uncommitted_attempts=failed)
    atomic_json(path, progress)
    return dict(status='RECOVERED_PREDECESSOR_BOUNDARY', next_episode=progress['next_episode'],
                checkpoint=predecessor, failed_attempts_preserved=len(failed), new_physical_episodes=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--victim-seed', type=int, choices=range(5), required=True)
    parser.add_argument('--confirm-discard-uncommitted', action='store_true')
    args = parser.parse_args()
    print(json.dumps(rollback(args.run_root, args.victim_seed,
          confirm_discard_uncommitted=args.confirm_discard_uncommitted), indent=2))
