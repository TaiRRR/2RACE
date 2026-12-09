import math


class Ledger:
    def __init__(self, start, end, deadline):
        if (any(isinstance(x, bool) or not math.isfinite(x) for x in (start, end, deadline))
                or not 0 <= start <= end or deadline <= 0):
            raise ValueError('Invalid observation window')
        self.start, self.end, self.D = start, end, deadline
        self.objects = {}

    def generate(self, identity, time, source=None):
        identity = str(identity)
        if identity in self.objects or isinstance(time, bool) or not math.isfinite(time) or time < 0:
            raise ValueError('Generation identity must be unique and time finite')
        self.objects[identity] = dict(id=identity,generated=float(time),source=source,delivered=None,status='generated')

    def event(self, identity, status, time):
        item = self.objects[str(identity)]
        if isinstance(time, bool) or time < item['generated'] or not math.isfinite(time):
            raise ValueError('Invalid event time')
        if status == 'delivered':
            if item['delivered'] is not None:
                raise ValueError('Duplicate completion')
            item['delivered'] = float(time)
        item['status'] = status

    def summary(self, observed_until):
        if isinstance(observed_until, bool) or not math.isfinite(observed_until) or observed_until < self.end + self.D:
            raise ValueError('Cohort lacks complete deadline follow-up')
        if any(x['generated'] > observed_until or (x['delivered'] is not None and x['delivered'] > observed_until)
               for x in self.objects.values()):
            raise ValueError('Ledger contains events beyond declared observed time')
        cohort = [x for x in self.objects.values() if self.start <= x['generated'] <= self.end]
        if not cohort:
            return dict(status='NOT_MEASURED',generated=0,on_time=0,S=None,Lcap=None)
        delays = [None if x['delivered'] is None else x['delivered']-x['generated'] for x in cohort]
        timely = [x is not None and x <= self.D for x in delays]
        return dict(status='MEASURED',generated=len(cohort),on_time=sum(timely),
                    S=100*sum(timely)/len(cohort),Lcap=sum(x if ok else self.D for x,ok in zip(delays,timely))/len(cohort))
