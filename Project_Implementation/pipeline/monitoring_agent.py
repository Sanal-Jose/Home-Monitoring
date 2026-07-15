from pipeline.memory import BehaviourMemory
from pipeline.risk_engine import RiskEngine
from pipeline.alert_engine import generate_alert


class MonitoringAgent:

    def __init__(self):

        self.memory = BehaviourMemory(max_events=200)
        self.risk_engine = RiskEngine()

        self.risk_history = []

    def process_event(self, event, df):

        # Update memory
        self.memory.update(event)

        # Evaluate risk
        risk = self.risk_engine.evaluate(event, self.memory, df)

        # Generate alert
        alert = generate_alert(event, risk)

        # Store risk history
        self.risk_history.append(risk["risk_score"])

        return {
            "event": event,
            "risk": risk,
            "alert": alert
        }

    def get_risk_history(self):

        return self.risk_history