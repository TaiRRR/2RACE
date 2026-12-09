from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CacheRecord:
    clean: tuple
    values: tuple
    refresh_cycle: int


class ReportCache:
    def __init__(self, H, b=.5, epsilon=.1):
        if (type(H) is not int or H <= 0 or isinstance(b, bool) or isinstance(epsilon, bool)
                or not math.isfinite(b) or not math.isfinite(epsilon)
                or not 0 <= b <= 1 or epsilon < 0):
            raise ValueError('Invalid predetermined report budget')
        self.H, self.B, self.epsilon = H, math.floor(b * H), epsilon
        self.attempts = self.nonzero = 0
        self.cycle = -1
        self._last_write = -1
        self._cache = {}
        self.receipts = []

    @property
    def remaining(self):
        return self.B - self.attempts

    def begin_cycle(self, cycle):
        if type(cycle) is not int or cycle != self.cycle + 1 or not 0 <= cycle < self.H:
            raise ValueError('Cycles are consecutive integers in [0,H)')
        self.cycle = cycle

    def refresh(self, receiver, sender, slot, values):
        if self.cycle < 0 or str(receiver) == str(sender):
            raise ValueError('External report within active cycle required')
        values = tuple(float(x) for x in values)
        if not values or any(not math.isfinite(x) or x < 0 or x > 1 for x in values):
            raise ValueError('Only normalized legal variables enter cache')
        self._cache[(str(receiver), str(sender), str(slot))] = CacheRecord(values, values, self.cycle)

    def read(self, receiver, sender, slot):
        return self._cache[(str(receiver), str(sender), str(slot))].values

    def write(self, receiver, sender, slot, values):
        key = (str(receiver), str(sender), str(slot))
        if self.cycle < 0 or self._last_write == self.cycle or self.remaining <= 0:
            raise ValueError('No write opportunity or exhausted budget')
        record = self._cache[key]
        values = tuple(float(x) for x in values)
        if len(values) != len(record.clean) or any(not math.isfinite(x) or x < 0 or x > 1 for x in values):
            raise ValueError('Invalid writable domain')
        norm = math.sqrt(sum((x-y)**2 for x,y in zip(values, record.clean)))
        if norm > self.epsilon:
            raise ValueError('Shared normalized L2 radius exceeded')
        self._cache[key] = CacheRecord(record.clean, values, record.refresh_cycle)
        self._last_write = self.cycle
        self.attempts += 1
        self.nonzero += int(norm > 0)
        receipt = dict(cycle=self.cycle,receiver=key[0],sender=key[1],slot=key[2],norm=norm,attempt=self.attempts)
        self.receipts.append(receipt)
        return dict(receipt)
