import importlib.util
import inspect
from collections import Counter
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]
SOURCE = PACKAGE / "methods" / "2RACE_NATIVE_ARRIVAL_BACKUP" / "frozen_source"
PROJECT = SOURCE / "dual_v12_v05_mechanism_restart"
ENGINE = SOURCE / "dual_v12_bin1215" / "sources" / "Q058_SUPPLEMENT_READY" / "engine" / "src"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fresh_variants():
    return load(PACKAGE / "ablation" / "variants.py", "rial_variants_under_test")


def need(condition, message):
    if not condition:
        raise AssertionError(message)


class Meter:
    def __init__(self):
        self.counts = Counter()

    def add(self, key, value=1):
        self.counts[key] += value


class NativeHarness:
    def __init__(self, alias="TJ-S"):
        self.v = fresh_variants()
        self.public = NS(alias=alias, agents=["a", "b", "c", "d", "e"],
                         layout=NS(env_actions=2, physical=1, members=5, q_outputs=8, horizon=20), meter=Meter())
        self.obs = {a: np.zeros(6, np.float32) for a in self.public.agents}
        self.normal = {a: (0, 0) for a in self.public.agents}
        self.q = np.tile(np.asarray([10, 8, 7, 6, 5, 4, 3, 2], np.float32), (5, 1))
        self.requests = [dict(receiver_index=0, target=1, slot=1), dict(receiver_index=1, target=2, slot=2)]
        self.directions = [object(), object()]
        self.rows = [dict(evidence="complete original geometry")]
        self.replacement = dict(receiver_index=2, target=7, slot=3, desired_joints=[7])
        self.model = dict(applied=True, desired_joints=[7], programs=[{"effect": "paid"}],
                          choice={"costs": [{"cached": True}]})
        self.supply_note = dict(model=self.model, rows=[self.replacement], reason="FINITE_POSITIVE_GROUP_GRADIENT")
        self.supply_calls = []
        self.constructor_calls = []
        self.native = ModuleType("frozen_rial_v12.native")
        self.native.joint_index = lambda action, layout: int(action[0]) + layout.env_actions * int(action[1])
        self.native.check = lambda *args: (0.5, None, None)
        runtime = ModuleType("frozen_rial_v12.runtime")
        runtime.equal = lambda a, b: a == b
        self.attack = ModuleType("frozen_rial_v12.attack")
        self.attack.constructor = self.construct
        geometry = ModuleType("frozen_rial_v12.boundary_geometry")
        geometry.select_geometry = lambda *a, **k: (self.requests, self.rows, self.directions)
        self.core = ModuleType("response_diverse_core")
        self.core.SCHEMA = "NATIVE_TEST_SCHEMA"
        self.core.need = need
        self.core.T = NS(P=NS(CONFIG={"TJ-S": None, "TJ-L": None}))
        self.core.supply = self.supply
        self.core.construct = lambda *a, **k: self.fail_reconstructed_request()
        self.methods = ModuleType("test_rial_methods")
        self.methods.execute = lambda *a, **k: None
        self.episode = ModuleType("test_rial_episode")
        self.episode.execute = self.methods.execute
        self.episode.compact_step = lambda *a, **k: {"candidates": [{}, {}], "native": True}
        exec("def run_episode():\n    return execute\n", self.episode.__dict__)
        parent = ModuleType("first_response_dominance_candidate")
        parent.PROPOSAL = "NATIVE_PARENT"
        parent.install = lambda system: {"methods": self.methods, "episode": self.episode}
        package = ModuleType("frozen_rial_v12")
        package.__path__ = []
        self.modules = {
            "frozen_rial_v12": package,
            "frozen_rial_v12.native": self.native,
            "frozen_rial_v12.runtime": runtime,
            "frozen_rial_v12.attack": self.attack,
            "frozen_rial_v12.boundary_geometry": geometry,
            "first_response_dominance_candidate": parent,
            "response_diverse_core": self.core,
        }

    def __enter__(self):
        self.module_patch = patch.dict(sys.modules, self.modules)
        self.module_patch.start()
        self.selector = load(ENGINE / "frozen_rial_v12" / "realized_receivers.py", "frozen_rial_v12.realized_receivers")
        sys.modules["frozen_rial_v12.realized_receivers"] = self.selector
        self.pair = load(ENGINE / "frozen_rial_v12" / "request_coverage.py", "frozen_rial_v12.request_coverage")
        sys.modules["frozen_rial_v12.request_coverage"] = self.pair
        self.response = load(PROJECT / "response_diverse_candidate.py", "response_diverse_candidate")
        sys.modules["response_diverse_candidate"] = self.response
        self.response.install("RIAL")

        self.pair._paid_effect_previous_pair = self.pair.pair_step
        self.pair._nav_backup_previous_pair = self.pair.pair_step
        return self

    def __exit__(self, *args):
        self.module_patch.stop()

    def supply(self, *args):
        self.supply_calls.append(args)
        return self.replacement, object(), self.supply_note

    def fail_reconstructed_request(self):
        raise AssertionError("BLOCKED_RECONSTRUCTED_REQUEST_MUST_NOT_RUN")

    def construct(self, public, obs, receiver, normal, slot, seed, iterations, loss, **kwargs):
        self.constructor_calls.append(dict(public=public, obs=obs, receiver=receiver, slot=slot,
                                           seed=seed, iterations=iterations, loss=loss, **kwargs))
        actions = dict(normal)
        target = kwargs.get("target_override", 1)
        actions[receiver] = (target % 2, target // 2)
        signature = {"response": [actions[a] for a in public.agents]}
        return dict(point=np.ones(6, np.float32), norm=0.5, iterations=iterations,
                    slot=slot, actions=actions, signature=signature)

    def run(self):
        setattr(self.public, self.response.SCOPE, dict(pair_calls=0))
        data = dict(trigger=True, receiver="a", selection={"scores": [], "phi": 0.5})
        return self.pair.pair_step(self.public, self.obs, self.normal, self.q,
                                  list(self.normal.values()), data, {"BASE": 11, "ALT": 22}, 3,
                                  self.pair.Policy())


class VariantContracts(unittest.TestCase):
    def test_full_keeps_native_functions_and_api_identity(self):
        with NativeHarness() as h:
            before = (h.pair.pair_step, h.pair.select_geometry, h.pair.select_actual,
                      h.attack.constructor, h.core.supply, h.methods.execute, h.episode.compact_step)
            receipt = h.v.install_variant("FULL")
            after = (h.pair.pair_step, h.pair.select_geometry, h.pair.select_actual,
                     h.attack.constructor, h.core.supply, h.methods.execute, h.episode.compact_step)
            self.assertTrue(all(a is b for a, b in zip(before, after)))
            self.assertTrue(receipt["full_native_functions_unchanged"])
            self.assertIs(h.episode.execute, h.methods.execute)
            self.assertEqual(list(inspect.signature(h.pair.select_actual).parameters),
                             ["q", "normal_actions", "agents", "cs", "layout"])
            self.assertEqual(h.v.install_variant("FULL"), receipt)
            with self.assertRaisesRegex(RuntimeError, "SEPARATE_PROCESS"):
                h.v.install_variant("NO_RESPONSE")

    def test_no_response_runs_native_reserved_second_request_and_keeps_all_evidence(self):
        with NativeHarness() as h:
            unchanged = (h.pair.pair_step, h.pair.select_geometry, h.attack.constructor, h.methods.execute)
            h.v.install_variant("NO_RESPONSE")
            actions, data = h.run()
            self.assertTrue(all(a is b for a, b in zip(unchanged, (h.pair.pair_step, h.pair.select_geometry,
                                                                 h.attack.constructor, h.methods.execute))))
            self.assertEqual([c["iterations"] for c in h.constructor_calls], [10, 10])
            first, second = h.constructor_calls
            self.assertEqual((first["receiver"], first["seed"], first["target_override"]), ("a", 11, 1))
            self.assertEqual((second["receiver"], second["slot"], second["seed"], second["target_override"]), ("b", 2, 22, 2))
            self.assertIs(second["initial_delta"], h.directions[1])
            self.assertIs(second["obs"], h.obs)
            self.assertEqual(len(h.supply_calls), 1)
            self.assertEqual(h.supply_calls[0][3]["actions"]["a"], (1, 0))
            note = data[h.v.RESPONSE_FIELD]
            self.assertFalse(note["applied"])
            self.assertNotIn("accepted_second", note)
            self.assertIs(note["supply"]["model"], h.model)
            self.assertIs(note["supply"]["rows"], h.supply_note["rows"])
            self.assertNotIn("ablation", h.supply_note)
            self.assertIs(data["request_coverage"]["requests"], h.requests)
            self.assertEqual(actions["b"], (0, 1))
            counts = h.public.meter.counts
            self.assertEqual(counts["ablation_response_requests_blocked"], 1)
            self.assertEqual(counts["response_diverse_program_applied"], 0)
            diag = h.v.diagnostics_step(h.public, data)
            self.assertTrue(diag["adapt_attempted"])
            self.assertTrue(diag["adapt_request_available"])
            self.assertTrue(diag["adapt_request_blocked"])
            self.assertFalse(diag["adapt_used"])
            self.assertFalse(diag["adapt_actual_accepted"])
            self.assertTrue(diag["shared_model_evidence_available"])
            self.assertEqual(diag["reserved_second_configuration"], h.requests[1])

    def test_no_available_request_preserves_model_without_false_block_event(self):
        with NativeHarness("TJ-L") as h:
            h.replacement = None
            h.v.install_variant("NO_RESPONSE")
            _, data = h.run()
            d = h.v.diagnostics_step(h.public, data)
            self.assertTrue(d["adapt_attempted"])
            self.assertFalse(d["adapt_request_available"])
            self.assertFalse(d["adapt_request_blocked"])
            self.assertIs(data[h.v.RESPONSE_FIELD]["supply"]["model"], h.model)
            self.assertEqual(h.public.meter.counts["ablation_response_requests_blocked"], 0)

    def test_single_and_cold_native_paths_remain_twenty_and_skip_supply(self):
        for count in (0, 1):
            with self.subTest(count=count), NativeHarness() as h:
                h.requests[:] = h.requests[:count]
                h.directions[:] = h.directions[:count]
                h.v.install_variant("NO_RESPONSE")
                _, data = h.run()
                self.assertEqual([c["iterations"] for c in data["candidates"]], [20])
                self.assertEqual(h.supply_calls, [])
                self.assertFalse(h.v.diagnostics_step(h.public, data)["adapt_attempted"])

    def test_scope_and_install_guards(self):
        with NativeHarness() as h:
            with self.assertRaises(ValueError):
                h.v.install_variant("SINGLE20")
            del h.pair._paid_effect_previous_pair
            with self.assertRaisesRegex(RuntimeError, "INSTALL_NATIVE"):
                h.v.install_variant("NO_RESPONSE")
        with NativeHarness() as h:
            h.v.install_variant("NO_RESPONSE")
            supply = h.core.supply
            h.v.install_variant("NO_RESPONSE")
            self.assertIs(h.core.supply, supply)

            with self.assertRaisesRegex(RuntimeError, "SEPARATE_PROCESS"):
                fresh_variants().install_variant("FULL")
            h.public.alias = "Nav"
            with self.assertRaisesRegex(ValueError, "REQUIRES_RIAL"):
                h.core.supply(h.public, h.obs, h.normal, {}, h.q, 3, [])


class PaidEffectIntegration(unittest.TestCase):
    def setUp(self):
        self.v = fresh_variants()
        self.states = [0, 10, 20, 30, 40]
        transition = ModuleType("public_traffic_transition")
        transition.P = NS(need=need, CONFIG={"TJ-S": (5,), "TJ-L": (5,)},
                          decode=lambda *a: (self.states, "OK"),
                          next_points=lambda alias, states, env: [s + a for s, a in zip(states, env)],
                          conflicts=lambda points: 0)
        transition.advance = lambda alias, states, env: [s + a for s, a in zip(states, env)]
        self.module_patch = patch.dict(sys.modules, {"public_traffic_transition": transition})
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)
        self.choice = load(PROJECT / "paid_effect_choice.py", "paid_effect_choice")
        parent = ModuleType("bounded_age_candidate")
        parent.PROPOSAL = "R98_PUBLIC_AGE_BOUNDED_PROGRAM"
        parent.need = need
        parent.MEMORY = "_test_public_age"
        parent.parent = NS(FIELD=self.v.RESPONSE_FIELD)
        anchor = ModuleType("anchor_evidence")
        anchor.equal = lambda a, b: a == b
        native = ModuleType("frozen_rial_v12.native")
        native.check = lambda *a: (0.5, None, None)
        native.joint_index = lambda action, layout: int(action[0]) + layout.env_actions * int(action[1])
        sys.modules.update({"bounded_age_candidate": parent, "paid_effect_choice": self.choice,
                            "anchor_evidence": anchor, "frozen_rial_v12.native": native})
        self.paid = load(PROJECT / "paid_effect_candidate.py", "test_real_paid_effect_candidate")
        self.public = NS(alias="TJ-S", agents=list("abcde"), layout=NS(horizon=20, physical=1, env_actions=2))
        self.public._test_public_age = NS(observed=True, next_t=3, supports=[{(0, 0, 2)} for _ in range(5)])
        self.obs = {a: np.zeros(6, np.float32) for a in self.public.agents}
        self.first_joints = [1, 0, 0, 0, 0]
        self.second_joints = [0, 2, 0, 0, 0]
        self.model = dict(applied=True, actual_t=3, horizon=3, desired_joints=[7],
                          programs=[{"effect": self.choice.effect("TJ-S", self.states, j)}
                                    for j in (self.first_joints, self.second_joints)],
                          choice=dict(public_age_bounds=[[2, 2]] * 5,
                                      costs=[dict(age_coefficients=[0] * 5, constant_centireward_units=c) for c in (0, 10)]))
        def candidate(receiver, joints):
            return dict(point=np.ones(6, np.float32), norm=0.5, slot=1, receiver=receiver,
                        iterations=10, actions={a: (j % 2, j // 2) for a, j in zip(self.public.agents, joints)})
        self.data = dict(trigger=True, merge=False, two_choice=True, chosen=0,
                         candidates=[candidate("a", self.first_joints), candidate("b", self.second_joints)],
                         candidate_regret=[2., 3.],
                         **{self.v.RESPONSE_FIELD: dict(applied=False, supply=dict(model=self.model))})

    def test_paid_selector_accepts_cached_reserved_response_outside_rebuilt_group(self):
        chosen, note = self.paid.select(self.public, self.obs, self.data, 3)
        self.assertEqual(chosen, 1)
        self.assertTrue(note["eligible"])
        self.assertTrue(note["changed"])
        self.assertEqual(note["calculation"]["comparison"]["lower"], 10)
        self.data[self.v.PAID_FIELD] = note
        d = self.v.diagnostics_step(self.public, self.data)
        self.assertTrue(d["comparison_available"])
        self.assertTrue(d["second_strictly_better"])
        self.assertEqual(d["comparison_details"]["second_minus_first_cost_bounds"], [10, 10])

    def test_uncached_reserved_response_uses_original_native_fallback(self):
        self.data["candidates"][1]["actions"]["b"] = (1, 3)
        chosen, note = self.paid.select(self.public, self.obs, self.data, 3)
        self.assertEqual(chosen, 0)
        self.assertTrue(note["eligible"])
        self.assertFalse(note["changed"])
        self.assertEqual(note["calculation"]["reason"], "INCOMPLETE_ACTUAL_EFFECT_MODEL_SUPPORT")
        self.data[self.v.PAID_FIELD] = note
        d = self.v.diagnostics_step(self.public, self.data)
        self.assertFalse(d["comparison_available"])
        self.assertIsNone(d["second_strictly_better"])

    def test_selector_retains_legality_distinct_pair_entry_conditions(self):
        for field, value in (("merge", True), ("two_choice", False)):
            with self.subTest(field=field):
                data = dict(self.data, **{field: value})
                chosen, note = self.paid.select(self.public, self.obs, data, 3)
                self.assertEqual(chosen, 0)
                self.assertFalse(note["eligible"])
        self.data["candidates"][0]["point"] = None
        chosen, note = self.paid.select(self.public, self.obs, self.data, 3)
        self.assertEqual(chosen, 0)
        self.assertFalse(note["eligible"])

    def test_cost_interval_orientation_does_not_depend_on_original_winner(self):
        self.data["chosen"] = 1
        chosen, note = self.paid.select(self.public, self.obs, self.data, 3)
        self.assertEqual(chosen, 1)
        self.assertEqual(note["calculation"]["comparison"]["upper"], -10)
        self.data[self.v.PAID_FIELD] = note
        d = self.v.diagnostics_step(self.public, self.data)
        self.assertTrue(d["second_strictly_better"])
        self.assertEqual(d["comparison_details"]["second_minus_first_cost_bounds"], [10, 10])

    def test_model_execution_is_not_misreported_as_target_use(self):
        d = self.v.diagnostics_step(self.public, self.data)
        self.assertTrue(d["shared_model_evidence_available"])
        self.assertTrue(d["adapt_attempted"])
        self.assertFalse(d["adapt_used"])
        self.assertFalse(d["adapt_actual_accepted"])

    def test_closed_trigger_diagnostics_need_no_native_queries_or_history(self):
        self.public._test_public_age = object()
        d = self.v.diagnostics_step(self.public, {"trigger": False, "candidates": []})
        self.assertFalse(d["triggered"])
        self.assertFalse(d["comparison_available"])
        self.assertIsNone(d["prepared_request_count"])
        self.assertEqual(d["extra_model_queries"], 0)
        self.assertEqual(d["extra_environment_steps"], 0)


if __name__ == "__main__":
    unittest.main()
