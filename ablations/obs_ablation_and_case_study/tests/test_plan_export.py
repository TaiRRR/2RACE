import copy
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from ablation import exporter, plan


class PlanTests(unittest.TestCase):
    def test_scope_and_pairing(self):
        tasks = plan.tasks()
        self.assertEqual(len(tasks), 5250)
        self.assertEqual(len({t['task_id'] for t in tasks}), 5250)
        self.assertEqual({t['q'] for t in tasks}, {0.5})
        self.assertEqual({t['alias'] for t in tasks if t['variant'] == 'NO_RESPONSE'}, {'Nav'})
        grouped = {}
        for t in tasks:
            self.assertEqual(t['random_plan'], grouped.setdefault(t['initial_id'], t['random_plan']))
        self.assertNotEqual(plan.random_plan('Nav', 'model_0', 0, 0), plan.random_plan('Nav', 'model_0', 1, 0))
        self.assertNotEqual(plan.random_plan('Nav', 'model_0', 0, 0), plan.random_plan('Nav', 'model_0', 0, 1))

    def test_strict_actual_bin_boundaries(self):
        self.assertFalse(plan.bin050(3, 8))
        self.assertTrue(plan.bin050(4, 8))
        self.assertFalse(plan.bin050(5, 8))
        self.assertTrue(plan.bin050(8, 20))
        self.assertTrue(plan.bin050(12, 20))
        for a, t in [(1, 0), (5, 4), (-1, 8), (True, 2), (1.5, 3)]:
            with self.assertRaises(ValueError):
                plan.bin050(a, t)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run = self.root / 'run'
        self.tasks = [copy.deepcopy(t) for t in plan.tasks() if t['alias'] == 'Nav' and t['episode_index'] < 2]

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, task, attacks=4):

        path = self.run / 'traces' / (task['task_id'] + '.jsonl.gz')
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, 'wt') as stream:
            stream.write('{}\n')
        d = dict.fromkeys(exporter.DIAG_KEYS, 0)
        d.update(triggered=attacks, two_executed=3, legal_pair=2,
                 comparison_available=1, second_strictly_better=1, adapt_used=1,
                 diagnostic_error=1)
        result = {'status': 'COMPLETE', 'task': task, 'physical_tail_complete': True,
                  'team_return': float(task['eval_seed'] + {'FULL': 0, 'NO_RESPONSE': 2, 'SINGLE20': 4}[task['variant']]),
                  'steps_count': 8, 'attacked_step': attacks,
                  'in_bin_050': plan.bin050(attacks, 8), 'q': 0.5, 'phi': 123.0,
                  'nonzero_deliveries': attacks, 'action_changed': 2, 'elapsed_seconds': 0.1,
                  'maximum_delivered_norm': 0.9, 'attempt': 1, 'costs': {},
                  'diagnostics_counts': d, 'diagnostic_cpu_seconds': 0.01,
                  'trajectory': str(path.relative_to(self.run))}
        out = self.run / 'results' / (task['task_id'] + '.json')
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result), encoding='utf-8')
        return result

    def test_export_counts_means_and_conditional_pairs(self):
        for t in self.tasks:
            self.save(t, attacks=3 if t['variant'] == 'SINGLE20' and t['episode_index'] == 1 else 4)
        status = exporter.export_results(self.root, self.run, self.tasks)
        self.assertEqual(status['complete'], 90)
        self.assertEqual(status['actual_bin_050'], 75)
        self.assertEqual(status['diagnostic_errors'], 90)
        directory = self.run / 'exports'
        def read_csv(name):
            with (directory / name).open(encoding='utf-8-sig', newline='') as stream:
                return list(csv.DictReader(stream))
        b = [r for r in read_csv('PAIRED_B050.csv') if r['alias'] == 'Nav']
        all_rows = [r for r in read_csv('PAIRED_ALL.csv') if r['alias'] == 'Nav']
        self.assertEqual([int(r['n_observations']) for r in b], [30, 15])
        self.assertEqual([int(r['n_observations']) for r in all_rows], [30, 30])
        self.assertEqual([float(r['mean_of_seed_means']) for r in b], [2.0, 4.0])
        full = next(r for r in read_csv('PERFORMANCE_B050.csv') if r['alias'] == 'Nav' and r['variant'] == 'FULL')
        self.assertEqual(float(full['mean_of_seed_means']), 2.0)
        self.assertAlmostEqual(float(full['sd_across_seed_means']), 2.5 ** 0.5)
        case = next(r for r in read_csv('CASE_STUDY_B050.csv') if r['alias'] == 'Nav' and r['eval_seed'] == 'ALL')
        self.assertEqual(int(case['n_triggered']), 120)
        self.assertEqual(int(case['n_two_candidate']), 90)
        self.assertEqual(int(case['n_unassessed_two_candidate']), 60)
        self.assertAlmostEqual(float(case['comparison_coverage_per_two']), 1/3)
        self.assertEqual(float(case['improvements_per_comparable_pair']), 1.0)
        self.assertTrue((directory / 'EPISODES.csv').read_bytes().startswith(b'\xef\xbb\xbf'))

    def test_missing_models_are_not_zero_or_silently_reweighted(self):
        subset = [t for t in self.tasks if t['model_id'] == 'model_0' and t['eval_seed'] == 0]
        for t in subset:
            self.save(t)
        rows = exporter.load_results(self.run, self.tasks)
        seeds = exporter.seed_summary(rows, 'team_return')
        self.assertIsNone(seeds[0]['model_balanced_mean'])
        self.assertEqual(seeds[0]['n_models'], 1)
        self.assertIsNotNone(seeds[0]['available_model_mean'])
        self.assertEqual(exporter.summarize_seeds(seeds)['n_seed_means'], 0)

    def test_bad_task_and_rate_are_rejected(self):
        task = self.tasks[0]
        result = self.save(task)
        result['in_bin_050'] = False
        p = self.run / 'results' / (task['task_id'] + '.json')
        p.write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError, 'bin classification'):
            exporter.load_results(self.run, self.tasks)
        result['in_bin_050'] = True
        result['task']['eval_seed'] = 99
        p.write_text(json.dumps(result))

        with self.assertRaisesRegex(ValueError, 'registered task'):
            exporter.load_results(self.run, [plan.tasks()[0]])

    def test_empty_export_is_explicitly_partial(self):
        result = exporter.export_results(self.root, self.run, self.tasks)
        self.assertEqual(result['complete'], 0)
        self.assertTrue(result['partial'])
        self.assertIn('Status: PARTIAL', (self.run / 'exports' / 'SUMMARY.txt').read_text())


if __name__ == '__main__':
    unittest.main()
