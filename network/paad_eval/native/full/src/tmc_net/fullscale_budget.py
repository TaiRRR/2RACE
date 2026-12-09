class RoutingTrainingBudget:
    def __init__(self, limit, admitted=0):
        if (type(limit) is not int or limit <= 0 or type(admitted) is not int
                or not 0 <= admitted <= limit):
            raise ValueError('Invalid routing training budget state')
        self.limit = limit
        self.admitted = admitted
        self.permits_updates = admitted < limit

    def admit(self):
        if self.admitted >= self.limit:
            self.permits_updates = False
            return False
        self.admitted += 1
        return True

    def finish_native_action(self):
        self.permits_updates = self.admitted < self.limit

    @property
    def completed(self):
        return self.admitted == self.limit
