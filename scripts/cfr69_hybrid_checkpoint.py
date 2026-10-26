"""Stream compressed checkpoints to RAM, check actual disk need, then publish atomically."""
import os, shutil, subprocess, uuid
from pathlib import Path
import torch
from liars_poker.training.average_policy_refit import atomic_json


def save_checkpoint(trainer,run,progress,replay,fitter,controller):
    run=Path(run);final=run/'latest_checkpoint.pt.zst'
    scratch=Path('/dev/shm')/f'cfr69_checkpoint_{os.getpid()}.pt.zst'
    staged=run/'latest_checkpoint.pt.zst.tmp'
    try:
        progress['checkpoint_id']=uuid.uuid4().hex
        state=trainer.checkpoint_dict();state['hybrid_p2']=trainer.hybrid_p2.state_dict()
        state.update(experiment_progress=dict(progress),action_value_replay=replay.state_dict(),
            action_value_fitter=fitter.state_dict(),regret_lr_controller=controller.state_dict())
        with scratch.open('wb') as f:
            proc=subprocess.Popen(['zstd','-q','-3','-T4','-c'],stdin=subprocess.PIPE,stdout=f)
            try:
                torch.save(state,proc.stdin);proc.stdin.close()
                if proc.wait():raise RuntimeError('Checkpoint compression failed')
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
        needed=scratch.stat().st_size
        if shutil.disk_usage(run).free<needed+256*1024**2:
            # Keep the completed RAM checkpoint for recovery and preserve disk's previous one.
            atomic_json(run/'storage_recovery.json',dict(ram_checkpoint=str(scratch),bytes=needed,
                note='Complete latest state in RAM; disk checkpoint unchanged. Copy before host shutdown.'))
            raise OSError('Not enough disk to atomically publish checkpoint; completed RAM copy preserved')
        shutil.copyfile(scratch,staged)
        with staged.open('rb') as f:os.fsync(f.fileno())
        staged.replace(final);atomic_json(run/'controller_state.json',progress)
        scratch.unlink()
    finally:
        if staged.exists():staged.unlink()
