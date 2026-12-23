from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Prediction:
    flagged: bool
    score: float
    reasons: List[str] = field(default_factory=list)
    monitor: str = "unknown"
    cost: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "flagged": self.flagged,
            "score": round(self.score, 4),
            "reasons": self.reasons,
            "monitor": self.monitor,
            "cost": self.cost,
        }
