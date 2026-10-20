import gzip
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import shutil
import subprocess

import torch

from scripts.cfr_plus_69_edge_budget import allocated_roots, observe
from scripts.evaluate_cfr_plus_69_depth1_call_queue import choose_job
from scripts.evaluate_cfr_plus_69_match_queue import candidates
from scripts.publish_cfr69_allocation_screen import receive
from scripts.queue_cfr69_allocation_screen import ARMS, child_command, next_block_target
from scripts.cfr69_checkpoint_storage import CheckpointStorage, fingerprint
from scripts.cleanup_cfr69_approved_checkpoints import approved_paths
from scripts.run_cfr_plus_69_sparse_adaptive import reconciled_progress, save_progress_if_checkpoint_current
from scripts.benchmark_cfr69_screen_microbatches import select_batches, traversal_work
from liars_poker.algo.neural_cfr_plus_gpu import action_value_record_budget


class ScreenTests(unittest.TestCase):
    def test_eighteen_from_scratch_iteration_blocks(self):
        self.assertEqual(len(ARMS), 18)
        command = child_command(Path('/runs'), 'C30_L3', 1500, 40, 200000)
        self.assertNotIn('--fork-from', command)
        self.assertIn('--compressed-checkpoint', command)
        self.assertEqual(command[command.index('--snapshot-iterations') + 1], '500')
        self.assertEqual(command[command.index('--max-iterations') + 1], '1500')

    def test_lr_drop_arm_uses_a2_checkpoint(self):
        recipes = json.loads(Path('scripts/cfr69_unit_weight_overnight_arms.json').read_text())
        command = child_command(Path('/runs'), 'A2_L3_FORK', 22500, 200, 200000, recipes=recipes,
                                snapshot_iterations=2500)
        self.assertEqual(command[command.index('--fork-from') + 1],
                         'artifacts/cfr69_unit_weight_overnight_20261015/A2_L10')
        self.assertEqual(command[command.index('--regret-fixed-lr') + 1], '0.0003')
        self.assertEqual(command[command.index('--snapshot-iterations') + 1], '2500')

    def test_stage_a_weighted_arms_keep_same_rotation_and_reference_recipe(self):
        recipes = json.loads(Path('scripts/cfr69_regret_weight_stage_a_arms.json').read_text())
        self.assertEqual(list(recipes), ['W1-8', 'Wsqrt-8', 'W1-42'])
        for arm, weighting in [('W1-8', 'unit'), ('Wsqrt-8', 'sqrt'), ('W1-42', 'unit')]:
            command = child_command(Path('/runs'), arm, 500, 40, 200000, recipes=recipes)
            self.assertEqual(command[command.index('--regret-record-weighting') + 1], weighting)
            self.assertEqual(command[command.index('--checkpoint-format') + 1], 'zstd')
            self.assertIn('--adaptive-traversal-batch', command)
            self.assertEqual(command[command.index('--max-iterations') + 1], '500')
            self.assertEqual(command[command.index('--regret-fixed-lr') + 1], '0.0003')

    def test_unit_weight_continuation_passes_explicit_q_cadence(self):
        recipes = json.loads(Path('scripts/cfr69_unit_weight_overnight_arms.json').read_text())
        for arm in ('A2_L10', 'A3_F48'):
            command = child_command(Path('/runs'), arm, 20000, 40, 200000,
                                    recipes=recipes, snapshot_iterations=2500)
            self.assertEqual(command[command.index('--q-fit-iterations') + 1], '500')
            self.assertEqual(command[command.index('--snapshot-iterations') + 1], '2500')

    def test_plateau_forks_share_source_and_100m_edge_q_cadence(self):
        recipes = json.loads(Path('scripts/cfr69_plateau_fork_arms.json').read_text())
        self.assertIn('D4M', recipes)
        for arm, recipe in recipes.items():
            intended_block_edges = recipe['block_iterations'] * recipe['edge_target']
            intended_snapshot_edges = recipe['snapshot_iterations'] * recipe['edge_target']
            self.assertTrue(950_000_000 <= intended_block_edges <= 1_050_000_000)
            self.assertTrue(475_000_000 <= intended_snapshot_edges <= 1_050_000_000)
            self.assertTrue(95_000_000 <= recipe['q_fit_iterations'] * recipe['edge_target'] <= 105_000_000)
            if arm in ('C', 'F', 'D', 'M', 'L', 'LF', 'DL'):
                self.assertEqual(recipe['fork_from'], recipes['C']['fork_from'])
            command = child_command(Path('/runs'), arm,
                                    recipe.get('start_iteration', 30000) + recipe['block_iterations'],
                                    65, recipe['edge_target'], recipes=recipes,
                                    snapshot_iterations=recipe['snapshot_iterations'])
            self.assertEqual(command[command.index('--edge-target') + 1], str(recipe['edge_target']))
            self.assertEqual(command[command.index('--q-fit-iterations') + 1], str(recipe['q_fit_iterations']))
            self.assertEqual(command[command.index('--snapshot-iterations') + 1], str(recipe['snapshot_iterations']))
            self.assertEqual(command[command.index('--regret-fixed-lr') + 1], str(recipe['lr']))
            self.assertIn('--adaptive-traversal-batch', command)
            self.assertNotIn('--first-snapshot-iteration', command)
            if recipe['strategy_steps'] != 6:
                self.assertEqual(command[command.index('--strategy-train-steps') + 1], str(recipe['strategy_steps']))

    def test_late_8m_comparisons_share_source_and_change_one_axis_each(self):
        recipes = json.loads(Path('scripts/cfr69_plateau_fork_arms.json').read_text())
        reference = recipes['D8M']
        wide = recipes['D8M_W16']
        more_fitting = recipes['D8M_F480']
        self.assertEqual(wide['fork_from'], more_fitting['fork_from'])
        self.assertEqual(wide['start_iteration'], more_fitting['start_iteration'])
        self.assertEqual(wide['edge_target'], reference['edge_target'])
        self.assertEqual(more_fitting['edge_target'], reference['edge_target'])
        self.assertEqual(wide['schedule'], [69, 16, 16])
        self.assertEqual(more_fitting['schedule'], reference['schedule'])
        self.assertEqual(wide['steps'], reference['steps'])
        self.assertEqual(more_fitting['steps'], 480)

    def test_resume_rotation_advances_each_arm_from_its_own_boundary(self):
        self.assertEqual(next_block_target(35000, 35000, 250), 35250)
        self.assertEqual(next_block_target(33000, 37600, 1000), 38000)
        self.assertEqual(next_block_target(33000, 38000, 1000), 39000)
        with self.assertRaises(ValueError):
            next_block_target(35000, 34999, 250)

    def test_cleanup_excludes_current_checkpoints_policies_and_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ['cfr69_lr_screen_20261013/L1/latest_checkpoint.pt',
                     'cfr69_edge_allocation_20261014/E20/latest_checkpoint.pt',
                     'cfr69_allocation_screen_smoke_20261014/A2_L1/latest_checkpoint.pt.gz',
                     'cfr69_allocation_screen_20261014/A2_L1/latest_checkpoint.pt.gz',
                     'cfr69_lr_screen_20261013/L1/snapshots/average_policy/model.pt',
                     'cfr69_edge_allocation_20261014/E20/training.jsonl']
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            selected = {str(path.relative_to(root)).replace('\\', '/') for path in approved_paths(root)}
            self.assertEqual(selected, set(names[:3]))

    def test_launcher_keeps_checkpoint_storage_local(self):
        launcher = Path('scripts/start_cfr69_allocation_screen.sh').read_text()
        command = next(line for line in launcher.splitlines() if 'queue_cfr69_allocation_screen.py' in line)
        self.assertNotIn('--eval-host', command)
        self.assertNotIn('--eval-checkpoint-root', command)

    def test_progress_sidecar_requires_matching_generation_and_iteration(self):
        saved = {'checkpoint_id': 'first', 'iteration': 500, 'pending_snapshot': '00000500i'}
        complete = {**saved, 'pending_snapshot': None, 'o4_wall_s': 120}
        self.assertEqual(reconciled_progress(saved, complete), complete)
        self.assertEqual(reconciled_progress(saved, {**complete, 'checkpoint_id': 'other'}), saved)
        self.assertEqual(reconciled_progress(saved, {**complete, 'iteration': 501}), saved)
        legacy = {'iteration': 500, 'pending_snapshot': '00000500i'}
        self.assertEqual(reconciled_progress(legacy, complete), legacy)

    def test_only_same_iteration_iteration_mode_skips_checkpoint_write(self):
        trainer = SimpleNamespace(iteration=500)
        progress = {'iteration': 500, 'checkpoint_id': 'first', 'pending_snapshot': None}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertTrue(save_progress_if_checkpoint_current(trainer, root, progress, 500, {'snapshot_iterations': 500}))
            self.assertEqual(json.loads((root / 'controller_state.json').read_text()), progress)
            self.assertFalse(save_progress_if_checkpoint_current(trainer, root, progress, 499, {'snapshot_iterations': 500}))
            self.assertFalse(save_progress_if_checkpoint_current(trainer, root, progress, 500, {}))

    def test_microbatch_selection_requires_both_workloads_and_memory_margin(self):
        rows = [{'arm': 'A2', 'workload': workload, 'batch': batch,
                 'seconds': seconds, 'status': 'complete', 'peak_allocated_gib': memory}
                for workload in ('cold_stress', 'late_proxy')
                for batch, seconds, memory in ((128, 1, 12), (512, .5, 20), (1024, .49, 28))]
        selected = select_batches(rows)
        self.assertEqual(selected['A2'], 512)
        self.assertEqual(selected['C30'], 128)

    def test_benchmark_actually_splits_each_players_roots(self):
        calls = []
        def run(seat, count):
            calls.append((seat, count))
            return {'sampled_claim_edges': count * 10}
        self.assertEqual(traversal_work(SimpleNamespace(run_traversals=run), (5, 8), 3), 130)
        self.assertEqual(calls, [(0, 3), (0, 2), (1, 3), (1, 3), (1, 2)])

    def test_q_record_budget_preserves_reference_root_group_density(self):
        self.assertEqual(action_value_record_budget(128, 512, 128), 512)
        self.assertEqual(action_value_record_budget(128, 246, 128), 256)
        self.assertEqual(action_value_record_budget(128, 100, 128), 128)
        self.assertEqual(action_value_record_budget(128, 512), 128)

    def test_balanced_small_roots_responsive_controller(self):
        config = {'k_start': 40, 'edge_max_k': 131070, 'edge_target': 200000,
                  'edge_total_roots': True, 'edge_control_interval': 5,
                  'edge_record_fraction': .8, 'regret_buffer_capacity': 8000000}
        progress = {'regret_records_per_root': [0, 0]}
        self.assertEqual(allocated_roots(config, progress), (8, 32))
        for _ in range(5):
            observe(config, progress, 100000)
        self.assertEqual(allocated_roots(config, progress), (12, 48))
        self.assertEqual(progress['edge_controller']['updates'], 1)

    def test_checkpoint_gzip_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.pt.gz'
            tensor = torch.randn(10, 5)
            with gzip.open(path, 'wb', compresslevel=1) as stream:
                torch.save({'tensor': tensor}, stream)
            with gzip.open(path, 'rb') as stream:
                saved = torch.load(stream, weights_only=False)
            torch.testing.assert_close(saved['tensor'], tensor, rtol=0, atol=0)

    def test_iteration_candidates_and_atomic_upload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'upload.tar.gz'
            with tarfile.open(archive, 'w:gz') as bundle:
                for name in ('READY.json', 'average_policy/metadata.json'):
                    payload = json.dumps({'iteration': 500}).encode()
                    member = tarfile.TarInfo('A2_L1/00000500i/' + name)
                    member.size = len(payload)
                    bundle.addfile(member, io.BytesIO(payload))
            receive(root, archive)
            self.assertEqual(candidates(root)[0]['snapshot'], '00000500i')
            self.assertFalse(archive.exists())

    def test_continuous_queue_never_caps_and_prioritizes_new_snapshot(self):
        items = [{'arm': 'A2_L1', 'snapshot': '00000500i', 'completed': 10000},
                 {'arm': 'E20', 'snapshot': '0060m', 'completed': 12000}]
        item, target = choose_job(items, continuous=True)
        self.assertEqual(item['arm'], 'A2_L1')
        self.assertEqual(target, 11000)
        items.append({'arm': 'C30_L3', 'snapshot': '00001000i', 'completed': 0})
        item, target = choose_job(items, continuous=True)
        self.assertEqual(item['snapshot'], '00001000i')
        self.assertEqual(target, 2000)

    def test_remote_checkpoint_is_verified_before_local_removal_and_restores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'trainer'
            checkpoint = root / 'A2_L1/latest_checkpoint.pt.gz'
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b'lossless rolling state')
            remote_root = Path(directory) / 'evaluator'
            remote_root.mkdir()
            storage = CheckpointStorage(root, 'host', 22, Path('key'), str(remote_root))

            def transfer(command, **kwargs):
                output = ''
                if command[0] in ('scp', 'rsync'):
                    source, destination = command[-2:]
                    source = source.removeprefix('root@host:')
                    destination = destination.removeprefix('root@host:')
                    shutil.copyfile(source, destination)
                elif '--commit ' in command[-1]:
                    staged = Path(command[-1].split('--commit ', 1)[1])
                    final = staged.with_suffix('')
                    output = json.dumps({'sha256': fingerprint(staged), 'bytes': staged.stat().st_size,
                                         'remote_path': str(final)})
                    os.replace(staged, final)
                return subprocess.CompletedProcess(command, 0, stdout=output)

            with patch('scripts.cfr69_checkpoint_storage.subprocess.run', side_effect=transfer):
                with patch('scripts.cfr69_checkpoint_storage.shutil.disk_usage', return_value=SimpleNamespace(free=0)):
                    storage.make_room()
                self.assertFalse(checkpoint.exists())
                self.assertTrue((checkpoint.parent / 'remote_checkpoint.json').exists())
                with patch('scripts.cfr69_checkpoint_storage.shutil.disk_usage', return_value=SimpleNamespace(free=100 * 1024**3)):
                    storage.restore('A2_L1')
            self.assertEqual(checkpoint.read_bytes(), b'lossless rolling state')

    def test_checkpoint_transfer_is_resumable_without_absolute_timeout(self):
        storage = CheckpointStorage(Path('/runs'), 'host', 22, Path('key'), '/remote')
        with patch('scripts.cfr69_checkpoint_storage.subprocess.run') as run:
            storage.transfer('source', 'destination')
        command = run.call_args.args[0]
        self.assertEqual(command[0], 'rsync')
        self.assertIn('--append-verify', command)
        self.assertIn('--timeout=120', command)
        self.assertNotIn('timeout', run.call_args.kwargs)


if __name__ == '__main__':
    unittest.main()
