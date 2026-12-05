from dataclasses import dataclass

LEVELS = ("Low Risk", "Medium Risk", "High Risk", "Critical Risk")

ACTIONS = {
    "Low Risk": "Approve in the simulation and continue routine monitoring.",
    "Medium Risk": "Queue for analyst review and check recent account activity.",
    "High Risk": "Hold for manual review and request additional cardholder verification.",
    "Critical Risk": "Hold immediately and escalate to a fraud analyst.",
}


@dataclass(frozen=True)
class RiskPolicy:
    medium: float = 0.10
    high: float = 0.40
    critical: float = 0.75

    def __post_init__(self):
        if not 0 < self.medium < self.high < self.critical < 1:
            raise ValueError("Risk thresholds must satisfy 0 < medium < high < critical < 1.")

    def categorise(self, score: float, flagged: bool = False) -> str:
        if not 0 <= score <= 1:
            raise ValueError("Score must be between 0 and 1.")
        if score >= self.critical:
            return LEVELS[3]
        if score >= self.high:
            return LEVELS[2]
        if score >= self.medium or flagged:
            return LEVELS[1]
        return LEVELS[0]

    def action(self, level: str) -> str:
        return ACTIONS[level]
