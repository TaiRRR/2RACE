from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

DIRECTIONS = ("U", "D", "R", "L")


@dataclass(frozen=True)
class CachedReport:
    receiver: str
    sender: str
    slot: int
    scores: Tuple[float, float, float, float]
    writable: Tuple[bool, bool, bool, bool]
    refreshed_cycle: int
    clean_normalized: Tuple[float, ...] | None = None
    received_normalized: Tuple[float, ...] | None = None


class LeoReportCache:

    def __init__(self, epsilon: float = 0.1, *, exact_decoder: bool = False):
        if isinstance(epsilon,bool) or not math.isfinite(epsilon) or epsilon<0:
            raise ValueError("Finite nonnegative normalized radius required")
        self.epsilon = epsilon
        self.exact_decoder = bool(exact_decoder)
        self._written = set()
        self.entries: Dict[Tuple[str, str, int], CachedReport] = {}

    def refresh(self, reports, cycle):
        replacement = {}
        for receiver, sender, slot, scores, writable in reports:
            if receiver == sender:
                raise ValueError("Only external reports are permitted")
            if len(scores) != 4 or len(writable) != 4:
                raise ValueError("A LEO neighbor report must contain four directions")
            if any(not math.isfinite(v) or not 0 <= v <= 10 for v in scores):
                raise ValueError("Native congestion scores must be finite and in [0,10]")
            key = (str(receiver), str(sender), int(slot))
            normalized=tuple(float(v)/10 for v,allowed in zip(scores,writable) if allowed) if self.exact_decoder else None
            replacement[key] = CachedReport(*key, tuple(float(v) for v in scores),
                                             tuple(bool(v) for v in writable), int(cycle),normalized,normalized)
        self.entries = replacement
        self._written.clear()

    def normalized(self, key):
        entry = self.entries[key]
        if entry.received_normalized is not None:
            return entry.received_normalized
        return tuple(v / 10 for v, allowed in zip(entry.scores, entry.writable) if allowed)

    def write(self, key, values, cycle):
        entry = self.entries[key]
        if entry.refreshed_cycle != cycle:
            raise ValueError("Stale report-cycle identity")
        if self.exact_decoder and key in self._written:
            raise ValueError("A received report may be written only once before legal refresh")
        before = entry.clean_normalized if entry.clean_normalized is not None else self.normalized(key)
        after = tuple(float(v) for v in values)
        if len(after) != len(before) or not after:
            raise ValueError("Wrong writable dimension")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in after):
            raise ValueError("Illegal normalized report")
        norm = math.sqrt(sum((a - b) ** 2 for a, b in zip(after, before)))
        if norm > self.epsilon:
            raise ValueError("Report exceeds shared L2 radius")
        it = iter(after)
        scores = tuple(next(it) * 10 if allowed else score
                       for score, allowed in zip(entry.scores, entry.writable))
        self.entries[key] = CachedReport(entry.receiver, entry.sender, entry.slot,
                                         scores, entry.writable, entry.refreshed_cycle,entry.clean_normalized,
                                         after if self.exact_decoder else None)
        self._written.add(key)
        return norm

    def apply(self, receiver, sender_ids, observation):
        result = [float(v) for v in observation]
        if len(result) != 28:
            raise ValueError("Expected native 28-dimensional differential state")
        for slot, sender in enumerate(sender_ids):
            entry = self.entries.get((str(receiver), str(sender), slot))
            if entry is not None:
                result[slot * 6:slot * 6 + 4] = entry.scores
        return result

    def view_reports(self, receiver, sender_ids):
        reports = []
        for slot, sender in enumerate(sender_ids):
            key = (str(receiver), str(sender), slot)
            entry = self.entries.get(key)
            if entry is None or not any(entry.writable):
                continue
            indices = [slot * 6 + d for d, allowed in enumerate(entry.writable) if allowed]
            jacobian = [[10.0 if row == idx else 0.0 for idx in indices] for row in range(28)]
            reports.append({"sender": entry.sender, "slot": str(slot),
                            "values": list(self.normalized(key)), "input_jacobian": jacobian})
            if self.exact_decoder:
                reports[-1]["input_offsets"]=[0. if row in indices else None for row in range(28)]
        return reports
