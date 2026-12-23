from typing import Dict, Iterable, List

from .types import Prediction


class EnsembleMonitor:
    name = "ensemble"

    def __init__(self, monitors: Iterable):
        self.monitors = list(monitors)

    def predict(self, trace: Dict) -> Prediction:
        predictions: List[Prediction] = [m.predict(trace) for m in self.monitors]
        flagged = any(p.flagged for p in predictions)
        score = max((p.score for p in predictions), default=0.0)
        reasons = [f"[{p.monitor}] {reason}" for p in predictions for reason in p.reasons if p.flagged]
        return Prediction(flagged, score, reasons, self.name, sum(p.cost for p in predictions))
