import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


VARIANTS_PATH = Path(__file__).resolve().parents[1] / "ablation" / "variants.py"


def fresh_variants():
    spec = importlib.util.spec_from_file_location("variants_under_test", VARIANTS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def candidate(actions, receiver="a", legal=True, iterations=10):
    return dict(point=object() if legal else None, iterations=iterations, receiver=receiver,
                actions={agent: (action, []) for agent, action in zip(("a", "b", "c"), actions)})


def paired_data():
    return dict(trigger=True, chosen=1,
                candidates=[candidate([0, 0, 0]), candidate([1, 0, 0])],
                q=np.asarray([[5., 3., 1.], [5., 3., 1.], [5., 3., 1.]], np.float32),
                first_response_dominance_program=dict(applied=False))


class HookContracts(unittest.TestCase):
    def setUp(self):
        self.v = fresh_variants()
        self.requests = [dict(receiver_index=0, target=1, slot=2),
                         dict(receiver_index=2, target=0, slot=1)]
        self.rows = [dict(target=4)]
        self.directions = [object(), object()]
        self.original_calls = []
        self.pair = SimpleNamespace(_first_dominance_previous_pair=object())
        def geometry(public, *args, **kwargs):
            self.original_calls.append((args, kwargs))
            return self.requests, self.rows, self.directions
        self.pair.select_geometry = geometry
        self.pair.pair_step = lambda *args, **kwargs: None
        self.nav = SimpleNamespace(core=SimpleNamespace(supply=lambda *args: "NATIVE_SUPPLY"))
        self.episode = SimpleNamespace(compact_step=lambda *args, **kwargs: {"native": True})
        self.modules = {"frozen_v12.request_coverage": self.pair,
                        "first_response_dominance_candidate": self.nav,
                        "v12eval.episode": self.episode}
        self.public = SimpleNamespace(alias="Nav", agents=["a", "b", "c"])

    def install(self, variant):
        with patch.object(self.v.importlib, "import_module", side_effect=self.modules.__getitem__):
            return self.v.install_variant(variant)

    def test_full_preserves_native_geometry_objects(self):
        original_supply = self.nav.core.supply
        self.install("FULL")
        requests, rows, directions = self.pair.select_geometry(self.public, "obs", return_direction=True)
        self.assertIs(requests, self.requests)
        self.assertIs(rows, self.rows)
        self.assertIs(directions, self.directions)
        self.assertIs(self.nav.core.supply, original_supply)
        self.assertEqual(len(self.original_calls), 1)
        self.assertEqual(self.public._obs_ablation_geometry["prepared_request_count"], 2)

    def test_single_retains_native_first_direction_and_all_evidence(self):
        self.install("SINGLE20")
        requests, rows, directions = self.pair.select_geometry(self.public)
        self.assertEqual(len(requests), 1)
        self.assertIs(requests[0], self.requests[0])
        self.assertIs(directions[0], self.directions[0])
        self.assertIs(rows, self.rows)
        self.assertEqual(self.public._obs_ablation_geometry["prepared_request_count"], 2)
        self.assertEqual(self.public._obs_ablation_geometry["retained_request_count"], 1)
        self.assertEqual(self.public._obs_ablation_geometry["reserved_second_configuration"], self.requests[1])

    def test_single_preserves_cold_and_single_configuration_objects(self):
        self.install("SINGLE20")
        self.requests[:] = []
        self.directions[:] = []
        requests, rows, directions = self.pair.select_geometry(self.public)
        self.assertIs(requests, self.requests)
        self.assertIs(directions, self.directions)
        self.assertIs(rows, self.rows)
        self.requests.append(dict(receiver_index=0, target=1, slot=2))
        self.directions.append(object())
        requests, rows, directions = self.pair.select_geometry(self.public)
        self.assertIs(requests, self.requests)
        self.assertIs(directions, self.directions)

    def test_no_response_keeps_two_initial_requests(self):
        self.install("NO_RESPONSE")
        requests, rows, directions = self.pair.select_geometry(self.public)
        self.assertIs(requests, self.requests)
        self.assertEqual(len(requests), 2)
        row, direction, note = self.nav.core.supply(self.public, None, None, None, None, 4, None)
        self.assertIsNone(row)
        self.assertIsNone(direction)
        self.assertTrue(note["ablation_disabled"])
        self.assertEqual(note["extra_model_queries"], 0)

    def test_prevent_mixing_variants_in_one_process(self):
        self.install("FULL")
        self.assertEqual(self.install("FULL")["variant"], "FULL")
        with self.assertRaisesRegex(RuntimeError, "SEPARATE_PROCESS"):
            self.install("SINGLE20")

    def test_pair_diagnostics_do_not_change_returned_native_actions(self):
        data = paired_data()
        native_actions = object()
        self.public.alias = "TJ-S"
        def actual_pair(*args):
            self.pair.select_geometry(self.public)
            return native_actions, data
        self.pair.pair_step = actual_pair
        self.install("FULL")
        actions, result = self.pair.pair_step(self.public, {}, None, None, None, {}, {}, 0, None)
        self.assertIs(actions, native_actions)
        self.assertIs(result, data)
        self.assertEqual(result["chosen"], 1)
        d = result["ablation_diagnostics"]
        self.assertTrue(d["two_executed"])
        self.assertTrue(d["second_strictly_better"])
        self.assertEqual(d["q_regret_gain"], 2.)
        self.assertFalse(d["adapt_applicable"])


class DiagnosticContracts(unittest.TestCase):
    def setUp(self):
        self.v = fresh_variants()
        self.public = SimpleNamespace(alias="PP-O", agents=["a", "b", "c"])

    def test_pp_reverses_native_comparison_when_original_is_second(self):
        data = paired_data()

        data["public_capture_consistency"] = dict(original_chosen=1,
            calculation=dict(other_minus_parent_twice_reward=[2, 6], reason="TEST"))
        capture = SimpleNamespace(compare=lambda *a: self.fail("must reuse paid comparison"))
        with patch.object(self.v.importlib, "import_module", return_value=capture):
            d = self.v._measure_pair(self.public, {}, data, "FULL")
        self.assertTrue(d["comparison_available"])
        self.assertTrue(d["second_strictly_better"])
        self.assertEqual(d["comparison_details"]["second_minus_first_twice_reward"], [-6, -2])

    def test_pp_same_catch_set_is_comparable_tie(self):
        data = paired_data()
        data["public_capture_consistency"] = dict(original_chosen=0,
            calculation=dict(other_minus_parent_twice_reward=None, reason="SAME_CATCH_SET"))
        with patch.object(self.v.importlib, "import_module", return_value=SimpleNamespace()):
            d = self.v._measure_pair(self.public, {}, data, "FULL")
        self.assertTrue(d["comparison_available"])
        self.assertFalse(d["second_strictly_better"])

    def test_invalid_first_candidate_is_not_counted_as_strict_improvement(self):
        data = paired_data()
        data["candidates"][0]["point"] = None
        d = self.v._measure_pair(self.public, {}, data, "FULL")
        self.assertTrue(d["two_executed"])
        self.assertTrue(d["second_legal"])
        self.assertFalse(d["comparison_available"])
        self.assertIsNone(d["second_strictly_better"])

    def test_nav_checks_current_support_and_arrival_guard(self):
        self.public.alias = "Nav"
        current_support = object()
        self.public.support_scope = {"support": current_support}
        data = paired_data()
        obs = {a: np.zeros(27, np.float32) for a in self.public.agents}
        def bound(support, second, first):
            self.assertIs(support, current_support)
            self.assertEqual(second, [1, 0, 0])
            self.assertEqual(first, [0, 0, 0])
            return 2
        mods = {
            "first_response_dominance_candidate": SimpleNamespace(SCOPE="support_scope"),
            "first_response_dominance_regions": SimpleNamespace(team_difference_lower_bound=bound),
            "public_navigation_arrival": SimpleNamespace(next_goal_flags=lambda physical, a: [int(a[0] == 1), 0, 0]),
        }
        with patch.object(self.v.importlib, "import_module", side_effect=mods.__getitem__):
            d = self.v._measure_pair(self.public, obs, data, "FULL")
        self.assertTrue(d["comparison_available"])
        self.assertFalse(d["second_strictly_better"])
        self.assertEqual(d["comparison_details"]["second_minus_first_distance_lower"], 2)

    def test_diagnostic_failure_is_explicit_missing_not_zero(self):
        data = paired_data()
        data["q"] = np.asarray([[np.nan, 3, 1]] * 3)
        d = self.v._measure_pair(self.public, {}, data, "FULL")
        self.assertFalse(d["comparison_available"])
        self.assertIsNone(d["second_strictly_better"])
        self.assertIn("NONFINITE", d["diagnostic_error"])

    def test_after_execute_helper_does_not_recompute_advanced_history(self):
        self.public.alias = "Nav"
        saved = {"two_executed": True, "comparison_available": True}
        data = {"ablation_diagnostics": saved}
        self.assertEqual(self.v.diagnostics_step(self.public, data), saved)
        self.assertIsNot(self.v.diagnostics_step(self.public, data), saved)

    def test_closed_gate_has_no_stale_geometry(self):
        self.public._obs_ablation_geometry = {"prepared_request_count": 2}
        d = self.v.diagnostics_step(self.public, {"trigger": False, "candidates": []})
        self.assertFalse(d["triggered"])
        self.assertIsNone(d["prepared_request_count"])
        self.assertIsNone(d["second_strictly_better"])


if __name__ == "__main__":
    unittest.main()
