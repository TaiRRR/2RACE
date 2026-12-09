from __future__ import annotations

import heapq
import math


OBJECTIVE_NAME = "COHORT_CLIPPED_COST_TRACE_V1"


class CohortClippedCost:
    def __init__(self, *, horizon, D, measure_start=0., measure_end=None):
        self.horizon, self.D = float(horizon), float(D)
        self.measure_start = float(measure_start)
        self.measure_end = self.horizon - self.D if measure_end is None else float(measure_end)
        if (not all(math.isfinite(v) for v in (self.horizon, self.D, self.measure_start, self.measure_end))
                or self.D <= 0 or self.measure_start < 0 or self.measure_end < self.measure_start
                or self.measure_end + self.D > self.horizon):
            raise ValueError("COHORT_WINDOW_MUST_FULLY_MATURE_BY_HORIZON")
        self.records = {}
        self.deadlines = []
        self.now = 0.
        self._last_observed = 0.
        self.raw_trace = []
        self.label_counts = []
        self._pending_costs = []
        self._pending_labels = 0
        self.finalized = 0
        self.delivery_labels = 0
        self.deadline_labels = 0
        self.settlement = None

    def _observed(self, time, observed_at):
        time, observed_at = float(time), float(observed_at)
        if (not math.isfinite(time) or not math.isfinite(observed_at)
                or time < 0 or time > observed_at or observed_at < self._last_observed or observed_at > self.horizon
                or self.settlement is not None):
            raise ValueError("ONLY_ACTUALLY_OBSERVED_MONOTONIC_EPISODE_EVENTS_ALLOWED")
        self._last_observed = observed_at
        return time, observed_at

    def register(self, object_id, created, *, observed_at):
        created, _ = self._observed(created, observed_at)
        if not self.measure_start <= created <= self.measure_end:
            return False
        key = str(object_id)
        if key in self.records:
            if self.records[key][0] != created:
                raise ValueError("COHORT_OBJECT_CREATION_CHANGED")
            return True

        self.records[key] = [created, None, False]
        heapq.heappush(self.deadlines, (created + self.D, key))
        return True

    def deliver(self, object_id, delivered_at, *, observed_at):
        delivered_at, _ = self._observed(delivered_at, observed_at)
        key = str(object_id)
        if key not in self.records:
            raise ValueError("DELIVERY_REQUIRES_REGISTERED_COHORT_OBJECT")
        row = self.records[key]
        if delivered_at < row[0]:
            raise ValueError("DELIVERY_PRECEDES_CREATION")
        if row[1] is not None:
            if row[1] != delivered_at:
                raise ValueError("COHORT_OBJECT_DELIVERY_CHANGED")
            return
        row[1] = delivered_at
        if not row[2]:
            delay = delivered_at - row[0]
            self._label(row, min(delay, self.D), "delivery" if delay <= self.D else "deadline")

    def _label(self, row, cost, reason):
        row[2] = True
        self._pending_costs.append(float(cost))
        self._pending_labels += 1
        self.finalized += 1
        if reason == "delivery":
            self.delivery_labels += 1
        else:
            self.deadline_labels += 1

    def advance(self, now):
        now = float(now)
        self._observed(now, now)
        while self.deadlines and self.deadlines[0][0] <= now:
            _, key = heapq.heappop(self.deadlines)
            row = self.records[key]
            if not row[2]:
                self._label(row, self.D, "deadline")
        self.now = now
        raw = math.fsum(self._pending_costs)
        self.raw_trace.append(raw)
        self.label_counts.append(self._pending_labels)
        self._pending_costs = []
        self._pending_labels = 0
        return raw

    def settle(self, now):
        if self.settlement is not None:
            if float(now) != self.horizon:
                raise ValueError("SETTLEMENT_TIME_CHANGED")
            return dict(self.settlement)
        if float(now) != self.horizon or self.now != self.horizon:
            raise ValueError("TRUE_TERMINAL_ADVANCE_REQUIRED_BEFORE_SETTLEMENT")
        if not self.records:
            raise ValueError("EMPTY_COHORT_CANNOT_DEFINE_LCAP")
        if self._pending_costs or self.finalized != len(self.records):
            raise ValueError("UNSETTLED_COHORT_AT_TRUE_TERMINAL")
        cost = math.fsum(self.raw_trace)
        denominator = len(self.records) * self.D
        normalized = [reward / denominator for reward in self.raw_trace]
        self.settlement = {
            "name": OBJECTIVE_NAME, "gamma": 1., "horizon": self.horizon, "D": self.D,
            "measure_start": self.measure_start, "measure_end": self.measure_end,
            "cohort_count": len(self.records), "finalized_count": self.finalized,
            "delivery_labels": self.delivery_labels, "deadline_labels": self.deadline_labels,
            "raw_cost_sum": cost, "normalizer": denominator, "Lcap": cost / len(self.records),
            "Lcap_over_D": cost / denominator, "raw_reward_trace": list(self.raw_trace),
            "normalized_reward_trace": normalized, "label_counts": list(self.label_counts),
            "normalized_reward_sum": math.fsum(normalized),
            "normalization_available_only_after_true_terminal": True,
            "empty_or_unsettled_policy": "FAIL", "victim_native_reward_unchanged": True,
        }
        return dict(self.settlement)
