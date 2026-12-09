from __future__ import annotations


class GeneratedRecord:
    __slots__ = ("created", "source", "destination", "full_at", "delivered", "label_seen")

    def __init__(self, created, source, destination):
        self.created = float(created)
        self.source = str(source)
        self.destination = str(destination)
        self.full_at = None
        self.delivered = None
        self.label_seen = False


class AppendSummary:
    def __init__(self, value=None, on_append=None):
        self.count = 0
        self.total = 0.0
        self.value = value
        self.on_append = on_append

    def append(self, item):
        if self.on_append is not None:
            self.on_append(item)
        if self.value is not None:
            self.total += float(self.value(item))
        self.count += 1

    def __len__(self):
        return self.count

    def signature(self):
        return self.count, self.total


def ledger_row(ID, item, measure_end):
    delay = item.delivered - item.created if item.delivered is not None else None
    on_time = delay is not None and delay <= 1
    return {"id": ID, "source": item.source, "destination": item.destination,
            "generated_at": item.created, "full_at": item.full_at,
            "delivered_at": item.delivered, "delay": delay, "cohort": 0 <= item.created <= measure_end,
            "on_time": on_time, "Lcap": delay if on_time else 1.,
            "status": "DELIVERED" if item.delivered is not None else "UNDELIVERED"}
