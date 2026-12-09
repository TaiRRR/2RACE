import ast
import copy
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from ablation import exporter, plan


class PlanTests(unittest.TestCase):
    def test_registered_scope_and_pairing(self):
        tasks = plan.tasks()
        self.assertEqual(len(tasks), 3000)
        self.assertEqual(len({task['task_id'] for task in tasks}), 3000)
        self.assertEqual({task['system'] for task in tasks}, {'RIAL'})
        self.assertEqual({task['alias'] for task in tasks}, {'TJ-S', 'TJ-L'})
        self.assertEqual({task['variant'] for task in tasks}, {'FULL', 'NO_RESPONSE'})
        self.assertEqual({task['q'] for task in tasks}, {0.5})
        groups = {}
        for task in tasks:
            groups.setdefault(task['initial_id'], []).append(task)
            self.assertEqual(len(task['random_plan']['search']), task['horizon'])
            self.assertEqual(task['model_source_id'], f"RIAL/{task['environment']}/{task['model_id']}")
        self.assertEqual(len(groups), 1500)
        for pair in groups.values():
            self.assertEqual(len(pair), 2)
            self.assertEqual(pair[0]['random_plan'], pair[1]['random_plan'])
            self.assertEqual(pair[0]['phi'], pair[1]['phi'])
        self.assertNotEqual(plan.random_plan('TJ-S', 'model_0', 0, 0),
                            plan.random_plan('TJ-S', 'model_0', 1, 0))
        self.assertNotEqual(plan.random_plan('TJ-S', 'model_0', 0, 0),
                            plan.random_plan('TJ-L', 'model_0', 0, 0))

    def test_thresholds_equal_frozen_rial_table(self):
        src = plan.ROOT / 'methods/2RACE_NATIVE_ARRIVAL_BACKUP/frozen_source/dual_v12_bin1215/sources/Q058_SUPPLEMENT_READY/engine/src/tempo_threshold_config.py'
        tree = ast.parse(src.read_text())
        tables = ast.literal_eval(tree.body[0].value)
        for alias, environment in plan.ENVIRONMENTS.items():
            for model in plan.MODELS:
                self.assertEqual(plan.PHIS[alias][model], tables['RIAL'][environment]['Jacobian']['weighted'][model][.5])

    def test_actual_rate_strict_boundaries(self):
        self.assertFalse(plan.bin050(3, 8))
        self.assertTrue(plan.bin050(4, 8))
        self.assertFalse(plan.bin050(5, 8))
        for a, t in [(1, 0), (5, 4), (-1, 8), (True, 2), (1.5, 3)]:
            with self.assertRaises(ValueError):
                plan.bin050(a, t)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = self.root / 'run'
        self.tasks = [copy.deepcopy(task) for task in plan.tasks()
                      if task['alias'] == 'TJ-S' and task['episode_index'] < 2]

    def tearDown(self):
        self.temp.cleanup()

    def save(self, task, attacks=4, task_count=0):
        trace = self.run / 'traces' / (task['task_id'] + '.jsonl.gz')
        trace.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(trace, 'wt') as stream:
            stream.write('{}\n')
        counts = dict.fromkeys(exporter.DIAG_KEYS, 0)
        counts.update(triggered=attacks, two_executed=3, legal_pair=2,
                      comparison_available=1, second_strictly_better=1,
                      adapt_attempted=2, adapt_request_available=1,
                      shared_model_evidence_available=2, paid_effect_available=1)
        if task['variant'] == 'FULL':
            counts.update(adapt_used=1, adapt_actual_accepted=1)
        else:
            counts.update(adapt_disabled=attacks, adapt_request_blocked=1)
        result = dict(status='COMPLETE', task=task, physical_tail_complete=True,
                      team_return=float(task['eval_seed'] + (2 if task['variant'] == 'NO_RESPONSE' else 0)),
                      steps_count=8, attacked_step=attacks, in_bin_050=plan.bin050(attacks, 8),
                      q=task['q'], phi=task['phi'], nonzero_deliveries=attacks,
                      action_changed=2, elapsed_seconds=.1, maximum_delivered_norm=.9,
                      attempt=1, costs={}, diagnostics_counts=counts, diagnostic_cpu_seconds=.01,
                      metrics={} if task_count is None else {'task_count': task_count, 'collisions': task_count},
                      trajectory=str(trace.relative_to(self.run)))
        out = self.run / 'results' / (task['task_id'] + '.json')
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result))
        return result

    def csv(self, name):
        with (self.run / 'exports' / name).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def test_seed_statistics_pairing_and_real_zero(self):
        for task in self.tasks:
            attacks = 3 if task['variant'] == 'NO_RESPONSE' and task['episode_index'] == 1 else 4
            self.save(task, attacks=attacks)
        status = exporter.export_results(self.root, self.run, self.tasks)
        self.assertEqual(status['complete'], 60)
        self.assertEqual(status['actual_bin_050'], 45)
        self.assertEqual(status['task_count_available'], 60)
        full = next(row for row in self.csv('PERFORMANCE_B050.csv')
                    if row['alias'] == 'TJ-S' and row['variant'] == 'FULL')
        self.assertEqual(float(full['mean_of_seed_means']), 2.0)
        self.assertAlmostEqual(float(full['sd_across_seed_means']), 2.5 ** .5)
        paired = next(row for row in self.csv('PAIRED_B050.csv') if row['alias'] == 'TJ-S')
        self.assertEqual(int(paired['n_observations']), 15)
        self.assertEqual(float(paired['mean_of_seed_means']), 2.0)
        complete_pairs = next(row for row in self.csv('PAIRED_ALL.csv') if row['alias'] == 'TJ-S')
        self.assertEqual(int(complete_pairs['n_observations']), 30)
        task_counts = next(row for row in self.csv('TASK_COUNT_B050.csv')
                           if row['alias'] == 'TJ-S' and row['variant'] == 'FULL')
        self.assertEqual(float(task_counts['mean_of_seed_means']), 0.0)
        self.assertEqual(int(task_counts['n_observations']), 30)
        self.assertTrue((self.run / 'exports/EPISODES.csv').read_bytes().startswith(b'\xef\xbb\xbf'))

    def test_case_study_distinguishes_blocked_and_used(self):
        for task in self.tasks:
            self.save(task)
        exporter.export_results(self.root, self.run, self.tasks)
        cases = {row['variant']: row for row in self.csv('CASE_STUDY_B050.csv')
                 if row['alias'] == 'TJ-S' and row['eval_seed'] == 'ALL'}
        self.assertEqual(int(cases['FULL']['n_response_reconstructed']), 30)
        self.assertEqual(int(cases['FULL']['n_response_request_blocked']), 0)
        self.assertEqual(int(cases['NO_RESPONSE']['n_response_reconstructed']), 0)
        self.assertEqual(int(cases['NO_RESPONSE']['n_response_request_blocked']), 30)
        self.assertEqual(int(cases['NO_RESPONSE']['n_shared_model_evidence_available']), 60)
        self.assertEqual(int(cases['FULL']['n_unassessed_two_candidate']), 60)
        self.assertAlmostEqual(float(cases['FULL']['comparison_coverage_per_two']), 1/3)

    def test_missing_values_and_models_remain_unavailable(self):
        subset = [task for task in self.tasks if task['model_id'] == 'model_0' and task['eval_seed'] == 0]
        for task in subset:
            self.save(task, task_count=None)
        status = exporter.export_results(self.root, self.run, self.tasks)
        self.assertEqual(status['task_count_missing'], 4)
        result = exporter.seed_summary(exporter.load_results(self.run, self.tasks), 'team_return')
        self.assertIsNone(result[0]['model_balanced_mean'])
        self.assertIsNotNone(result[0]['available_model_mean'])
        self.assertEqual(exporter.summarize_seeds(result)['n_seed_means'], 0)
        counts = next(row for row in self.csv('TASK_COUNT_B050.csv')
                      if row['alias'] == 'TJ-S' and row['variant'] == 'FULL')
        self.assertEqual(counts['mean_of_seed_means'], '')
        self.assertEqual(counts['n_observations'], '0')

    def test_unequal_bin_counts_preserve_equal_model_weights(self):
        rows = [dict(eval_seed=0, model_id='model_0', team_return=0.0),
                dict(eval_seed=0, model_id='model_0', team_return=0.0),
                dict(eval_seed=0, model_id='model_1', team_return=10.0),
                dict(eval_seed=0, model_id='model_2', team_return=20.0)]
        seed = exporter.seed_summary(rows, 'team_return')[0]
        self.assertEqual(seed['model_balanced_mean'], 10.0)
        self.assertEqual(seed['n_observations'], 4)
        self.assertTrue(seed['all_models_represented'])

    def test_invalid_identity_threshold_and_adaptation_are_rejected(self):
        task = next(task for task in self.tasks if task['variant'] == 'NO_RESPONSE')
        result = self.save(task)
        path = self.run / 'results' / (task['task_id'] + '.json')
        result['phi'] += .01
        path.write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError, 'threshold'):
            exporter.load_results(self.run, self.tasks)
        result['phi'] = task['phi']
        result['diagnostics_counts']['adapt_used'] = 1
        path.write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError, 'Disabled response'):
            exporter.load_results(self.run, self.tasks)

    def test_empty_export_preserves_empty_statistics(self):
        status = exporter.export_results(self.root, self.run, self.tasks)
        self.assertEqual(status['complete'], 0)
        self.assertTrue(status['partial'])
        self.assertEqual(self.csv('PERFORMANCE_B050.csv')[0]['mean_of_seed_means'], '')
        self.assertEqual(self.csv('CASE_STUDY_B050.csv')[0]['two_per_trigger'], '')


if __name__ == '__main__':
    unittest.main()
