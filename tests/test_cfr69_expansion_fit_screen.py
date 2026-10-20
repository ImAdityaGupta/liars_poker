import json
from pathlib import Path
import tempfile
import unittest

import torch
from unittest.mock import patch

from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from scripts.queue_cfr69_allocation_screen import child_command
from scripts.monitor_cfr69_allocation_calibration import DashboardResponses, training_payload, payload
from scripts.publish_cfr69_allocation_screen import evaluation_results
from scripts.run_cfr_plus_69_sparse_adaptive import make_trainer


RECIPES = json.loads(Path('scripts/cfr69_expansion_fit_arms.json').read_text())


class ExpansionFitTests(unittest.TestCase):
    def test_fraction_recipe_passes_correct_parameters(self):
        config = {'seed': 17, 'regret_batch_size': 4096, 'regret_train_steps': 48,
                  'strategy_train_steps': 6, 'regret_buffer_capacity': 8000000,
                  'strategy_buffer_capacity': 8000000, 'traversal_batch_size': 32,
                  'action_schedule': None, 'action_fraction': .25, 'action_min_claims': 2,
                  'q_record_limit_per_layer': 128}
        with patch('scripts.run_cfr_plus_69_sparse_adaptive.DeepCFRPlusTrainer') as constructor:
            make_trainer(config)
        self.assertEqual(constructor.call_args.kwargs['traverser_action_sample_fraction'], .25)
        self.assertEqual(constructor.call_args.kwargs['traverser_action_min_sample_count'], 2)
        self.assertEqual(constructor.call_args.kwargs['regret_train_steps'], 48)

    def test_ten_distinct_fresh_commands(self):
        self.assertEqual(len(RECIPES), 10)
        for arm, recipe in RECIPES.items():
            command = child_command(Path('/runs'), arm, 500, 5, 200000, recipes=RECIPES)
            self.assertNotIn('--fork-from', command)
            self.assertIn('--compressed-checkpoint', command)
            if recipe.get('fraction'):
                self.assertNotIn('--action-schedule', command)
                self.assertEqual(command[command.index('--action-fraction') + 1], str(recipe['fraction']))
            if recipe['steps'] != 24:
                self.assertEqual(command[command.index('--regret-train-steps') + 1], str(recipe['steps']))

    def test_microbatch_and_q_record_overrides_are_passed_together(self):
        command = child_command(Path('/runs'), 'N16_L3', 500, 30, 200000,
                                batch_override=32, q_record_limit_override=256,
                                recipes=RECIPES)
        self.assertEqual(command[command.index('--traversal-batch-override') + 1], '32')
        self.assertEqual(command[command.index('--q-record-limit-override') + 1], '256')

    def test_adaptive_microbatch_arm_starts_conservatively_and_enables_controller(self):
        recipe = RECIPES['NLR6_L6']
        command = child_command(Path('/runs'), 'NLR6_L6', 500, 5, 200000,
                                batch_override=recipe['microbatch'], recipes=RECIPES)
        self.assertEqual(recipe['microbatch'], 32)
        self.assertIn('--adaptive-traversal-batch', command)
        self.assertEqual(command[command.index('--traversal-batch-override') + 1], '32')

    def test_fraction_floor_and_inclusion_probabilities(self):
        traverser = object.__new__(GPUDeepCFRPlusTraverser)
        traverser.device = torch.device('cpu')
        traverser.action_sample_schedule = None
        traverser.action_sample_count = None
        traverser.action_full_first = True
        traverser.action_priority_count = 1
        traverser.action_min_sample_count = 2
        traverser.action_risk_model = None
        traverser.action_sample_mode = 'random'
        mask = torch.zeros(5, 70, dtype=torch.bool)
        counts = [60, 32, 12, 4, 1]
        for row, count in enumerate(counts):
            mask[row, 1:count + 1] = True
        regrets = torch.zeros_like(mask, dtype=torch.float)
        regrets[:, 1] = 10
        for fraction in (.25, .5):
            traverser.action_sample_fraction = fraction
            rows, columns, probability, _, _ = traverser._claim_edges(mask, regrets, torch.zeros(5, 69), 1)
            for row, count in enumerate(counts):
                selected = rows == row
                expected = min(count, max(2, int(torch.ceil(torch.tensor(count * fraction)))))
                self.assertEqual(int(selected.sum()), expected)
                self.assertEqual(int((columns[selected] == 0).sum()), 1)
                for column, value in zip(columns[selected], probability[selected]):
                    target = 1 if column == 0 else (expected - 1) / (count - 1)
                    self.assertAlmostEqual(float(value), target, places=6)
            rows, _, probability, _, _ = traverser._claim_edges(mask, regrets, torch.zeros(5, 69), 0)
            self.assertEqual(len(rows), sum(counts))
            self.assertTrue(torch.all(probability == 1))

    def test_dashboard_merges_distinct_arms_without_duplicate_evaluations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / 'original'
            extra = root / 'new'
            original.mkdir()
            extra.mkdir()
            result = {'arm': 'NFit96_L3', 'snapshot': '00000500i', 'iteration': 500}
            for place in (original, extra):
                (place / 'depth1_results.json').write_text(json.dumps({'status': {}, 'results': [result]}))
            (extra / 'screen_status.json').write_text(json.dumps({'arms': RECIPES, 'status': 'running', 'active_arm': 'NFit96_L3'}))
            arm = extra / 'NFit96_L3'
            arm.mkdir()
            (arm / 'training.jsonl').write_text(json.dumps({'iteration': 1, 'roots_by_player': [1, 4], 'action_sampling': {'sampled_claim_edges': 100}, 'timing': {}}) + '\n')
            data = payload(root / 'missing.json', original, [extra])
            self.assertEqual(len(data['training']['summaries']), 28)
            self.assertEqual(len(data['training']['evaluation']['results']), 1)
            self.assertEqual(data['training']['arms_with_logs'], 1)
            self.assertEqual(training_payload(extra)['summaries'][7]['arm'], 'NFit96_L3')

    def test_dashboard_exposes_microbatch_and_gpu_telemetry_in_compact_series(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'screen_status.json').write_text(json.dumps({'arms': RECIPES}))
            arm = root / 'NLR6_L6'
            arm.mkdir()
            record = {
                'iteration': 5, 'roots_by_player': [2, 8],
                'action_sampling': {'sampled_claim_edges': 100}, 'timing': {},
                'traversal_batches_by_player': [16, 24],
                'gpu_utilization_percent': 83,
                'gpu_memory_used_mib': 8000, 'gpu_memory_total_mib': 32000,
            }
            (arm / 'training.jsonl').write_text(json.dumps(record) + '\n')
            parsed = training_payload(root)['rows'][0]
            self.assertEqual(parsed['traversal_batch_player1'], 16)
            self.assertEqual(parsed['traversal_batch_player2'], 24)
            self.assertEqual(parsed['gpu_utilization_percent'], 83)
            self.assertEqual(parsed['gpu_memory_percent'], 25)
            provider = lambda: payload(root / 'missing.json', root)
            body, _, _ = DashboardResponses(provider).get('new', 'all', compact=True)
            series = json.loads(body)['training']['series']['NLR6_L6'][0]
            self.assertEqual(series[5:], [16, 24, 83, 25, True])

    def test_export_includes_new_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'depth1_call/NLR10_L10/00000500i/summary.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({'arm': 'NLR10_L10'}))
            self.assertEqual(evaluation_results(root)['results'], [{'arm': 'NLR10_L10'}])


if __name__ == '__main__':
    unittest.main()
