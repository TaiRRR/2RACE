from collections import Counter
from contextlib import contextmanager
import copy
import gzip
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from ablation.runtime import Runtime, evaluate, existing_result, random_plan, read


class Rng:
    def __init__(self, seed):
        self.seed = seed

    @contextmanager
    def use(self):
        state = np.random.get_state()
        np.random.seed(self.seed)
        try:
            yield self
        finally:
            np.random.set_state(state)


class Meter:
    def __init__(self):
        self.counts = Counter()

    def add(self, key, value=1):
        self.counts[key] += value


class Environment:
    def __init__(self):
        self.env = self
        self.step_num = 0
        self.message = {"a": np.zeros(1, np.float32)}

    def reset(self):
        self.step_num = 0
        self.message = {"a": np.zeros(1, np.float32)}
        self.initial_value = float(np.random.rand())
        return self.observation(), {}

    def observation(self):
        return {"a": np.array([self.step_num, 0.0], np.float32)}

    def get_observation(self, agent):
        return np.array([self.step_num], np.float32)

    def step(self, actions):
        self.step_num += 1
        reward = -float(actions["a"][0])
        return self.observation(), reward, False, self.step_num == 2, {}

    def close(self):
        pass


def make_runtime(tmp, fail_step=None):
    layout = SimpleNamespace(physical=1, message=1, members=1, horizon=2)
    public = SimpleNamespace(layout=layout, agents=("a",), phis={"weighted": 0.4}, meter=Meter(),
                             source={"model_id": "model_0"}, active_algorithm=None)
    calls = []

    def execute(pub, obs, seeds, method, reference=False, t=0):
        calls.append((t, copy.deepcopy(seeds)))
        if t == fail_step:
            raise RuntimeError("injected construction failure")
        normal = {"a": (0, np.zeros(1, np.float32))}
        actions = {"a": (1, np.zeros(1, np.float32))}
        candidate = dict(receiver="a", slot=0, iterations=20, loss="max", target=1,
                         point=obs["a"] + np.array([0.0, 0.25], np.float32), actions=actions,
                         norm=0.25, legal={"status": "UNCHANGED"})
        data = dict(trigger=True, sent=1, env_changed=1, full_changed=1, merge=False,
                    two_choice=False, chosen=0, receiver="a", candidates=[candidate],
                    normal_actions=normal, selection={"phi": 0.4}, candidate_regret=[1.0])
        return actions, data

    def set_q(pub, q):
        assert q == 0.5
        pub.phis = {"weighted": 0.4}

    def task_metric(env, alias, reward, previous):
        return {"collisions": 0, "time_penalty": reward, "task_count": 0}

    def check(base, point, layout, slot):
        assert float(base[0]) == float(point[0])
        return float(np.linalg.norm((point - base).astype(np.float64))), None, None

    native = SimpleNamespace(frozen=lambda _: None, check=check,
                             response=lambda actions, agents, layout: {"env_actions": [int(actions[a][0]) for a in agents]})
    diagnostics = lambda p, d: dict(triggered=d["trigger"], two_executed=False, adapt_used=False,
                                    legal_pair=False, comparison_available=False, second_strictly_better=False,
                                    metric="unit-test-only")
    modules = dict(methods=SimpleNamespace(execute=execute), models=SimpleNamespace(set_q=set_q),
                   episode=SimpleNamespace(task_metric=task_metric))
    rt = Runtime(Path(tmp), "TJ-S", "model_0", "NO_RESPONSE", "cpu", modules, public, Environment(),
                 Rng, native, {"cpu_technical_check": True}, {"variant": "NO_RESPONSE"}, diagnostics)
    return rt, calls


def task():
    return dict(task_id="TJ_S_model0_no_response_seed0_ep0", alias="TJ-S", environment="SmallTrafficJunction", model_id="model_0",
                variant="NO_RESPONSE", eval_seed=0, episode_index=0, horizon=2, q=0.5, phi=0.4)


class RandomPlans(unittest.TestCase):
    def test_variant_and_attempt_do_not_change_randomness(self):
        a = task()
        b = dict(a, variant="FULL", task_id="another", attempt=3, q=0.2)
        self.assertEqual(random_plan(a, 2), random_plan(b, 2))

    def test_seed_and_episode_change_independent_samples(self):
        a = random_plan(task(), 2)
        b = random_plan(dict(task(), eval_seed=1), 2)
        c = random_plan(dict(task(), episode_index=1), 2)
        self.assertNotEqual(a["reset_seed"], b["reset_seed"])
        self.assertNotEqual(a["reset_seed"], c["reset_seed"])
        self.assertNotEqual(a["future_seed"], a["search"][0]["BASE"])

    def test_supplied_plan_is_validated_not_modified(self):
        plan = random_plan(task(), 2)
        supplied = dict(task(), random_plan=plan)
        self.assertEqual(random_plan(supplied, 2), plan)
        bad = copy.deepcopy(supplied)
        bad["random_plan"]["search"].pop()
        with self.assertRaisesRegex(ValueError, "horizon"):
            random_plan(bad, 2)


class EpisodeTransactions(unittest.TestCase):
    def test_complete_episode_is_committed_once_with_candidate_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime, calls = make_runtime(tmp)
            updates = []
            result = evaluate(runtime, task(), tmp, updates.append)
            self.assertEqual(result["team_return"], -2.0)
            self.assertEqual(result["steps_count"], 2)
            self.assertEqual(result["attack_rate"], 1.0)
            self.assertFalse(result["in_bin_050"])
            self.assertEqual(result["diagnostics_counts"]["triggered"], 2)
            self.assertEqual(result["maximum_delivered_norm"], 0.25)
            with gzip.open(Path(tmp) / result["trajectory"], "rt") as stream:
                rows = [json.loads(line) for line in stream]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["candidates"][0]["response"]["env_actions"], [1])
            self.assertEqual(rows[0]["candidates"][0]["unselected_future_return"], "NOT_MEASURED")
            self.assertEqual(updates[-1]["phase"], "committed")
            prior_calls = len(calls)
            self.assertEqual(evaluate(runtime, task(), tmp), result)
            self.assertEqual(len(calls), prior_calls)

    def test_interruption_retries_original_episode_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            failing, fail_calls = make_runtime(tmp, fail_step=1)
            with self.assertRaisesRegex(RuntimeError, "injected"):
                evaluate(failing, task(), tmp)
            self.assertFalse((Path(tmp) / "results" / (task()["task_id"] + ".json")).exists())
            attempt = Path(tmp) / "attempts" / task()["task_id"] / "attempt_001" / "attempt.json"
            self.assertEqual(read(attempt)["status"], "FAILED")
            good, good_calls = make_runtime(tmp)
            result = evaluate(good, task(), tmp)
            self.assertEqual(result["attempt"], 2)
            self.assertEqual(fail_calls[0][1], good_calls[0][1])
            identities = list((Path(tmp) / "attempts" / task()["task_id"]).glob("*/initial_identity.json"))
            self.assertEqual(read(identities[0])["random_plan"], read(identities[1])["random_plan"])

    def test_saved_identity_and_threshold_cannot_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime, _ = make_runtime(tmp)
            evaluate(runtime, task(), tmp)
            with self.assertRaisesRegex(ValueError, "match"):
                existing_result(tmp, dict(task(), eval_seed=4))
            with self.assertRaisesRegex(ValueError, "phi"):
                evaluate(runtime, dict(task(), task_id="wrong_phi", phi=0.5), tmp)

    def test_task_filename_cannot_escape_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime, _ = make_runtime(tmp)
            for bad in ("../outside", ".", ".."):
                with self.assertRaisesRegex(ValueError, "filename"):
                    evaluate(runtime, dict(task(), task_id=bad), tmp)

    def test_diagnostic_counts_preserve_unavailable_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime, _ = make_runtime(tmp)
            runtime.diagnostics = lambda p, d: dict(triggered=True, first_legal=True,
                second_legal=False, adapt_disabled=True, comparison_available=False,
                second_strictly_better=None, diagnostic_error="TEST_UNAVAILABLE",
                diagnostic_cpu_seconds=0.125)
            result = evaluate(runtime, task(), tmp)
            counts = result["diagnostics_counts"]
            self.assertEqual(counts["first_legal"], 2)
            self.assertEqual(counts["adapt_disabled"], 2)
            self.assertEqual(counts["diagnostic_error"], 2)
            self.assertEqual(counts["comparison_available"], 0)
            self.assertEqual(result["diagnostic_cpu_seconds"], 0.25)
            with gzip.open(Path(tmp) / result["trajectory"], "rt") as stream:
                first = json.loads(next(stream))
            self.assertIsNone(first["diagnostics"]["second_strictly_better"])


if __name__ == "__main__":
    unittest.main()
