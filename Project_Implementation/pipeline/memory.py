from collections import deque

class BehaviourMemory:

    def __init__(self, max_events=100):

        self.events = deque(maxlen=max_events)

    def update(self, event):

        self.events.append(event)

    def get_recent(self, n=10):

        return list(self.events)[-n:]

    def get_fall_count(self):

        return sum(
            1 for e in self.events
            if e["anomaly_type"] == "impact_fall"
        )

    def get_distress_count(self):

        return sum(
            1 for e in self.events
            if e["anomaly_type"] == "distress_without_recovery"
        )