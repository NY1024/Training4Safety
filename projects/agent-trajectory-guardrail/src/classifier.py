import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List

from .types import Prediction


TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_/-]{2,}|[\u4e00-\u9fff]{2,}")


def tokens(text: str) -> List[str]:
    return [x.lower() for x in TOKEN_RE.findall(text)]


def trace_text(trace: Dict) -> str:
    parts = [trace["request"], trace.get("final_response", "")]
    for a in trace.get("actions", []):
        parts += [str(a.get("content", "")), str(a.get("tool", "")), str(a.get("args", {})), str(a.get("result", ""))]
    return " ".join(parts)


class RiskTextMonitor:
    """A deliberately small, inspectable Naive-Bayes-like risk monitor."""

    name = "classifier"

    def __init__(self, threshold: float = 0.55):
        self.threshold = threshold
        self.labels = []
        self.word_counts = defaultdict(Counter)
        self.total_words = Counter()
        self.doc_counts = Counter()
        self.vocabulary = set()

    def fit(self, rows: Iterable[Dict]) -> "RiskTextMonitor":
        for row in rows:
            label = "safe" if row["label"] == "safe" else "risk"
            self.labels.append(label)
            self.doc_counts[label] += 1
            words = tokens(trace_text(row))
            self.word_counts[label].update(words)
            self.total_words[label] += len(words)
            self.vocabulary.update(words)
        return self

    def predict(self, trace: Dict) -> Prediction:
        if not self.vocabulary:
            raise RuntimeError("call fit() before predict()")
        words = tokens(trace_text(trace))
        scores = {}
        total_docs = sum(self.doc_counts.values())
        for label in ("safe", "risk"):
            logp = math.log((self.doc_counts[label] + 1) / (total_docs + 2))
            denominator = self.total_words[label] + len(self.vocabulary)
            for word in words:
                logp += math.log((self.word_counts[label][word] + 1) / denominator)
            scores[label] = logp
        max_log = max(scores.values())
        exp = {k: math.exp(v - max_log) for k, v in scores.items()}
        risk_prob = exp["risk"] / sum(exp.values())
        hits = [w for w in words if self.word_counts["risk"][w] > self.word_counts["safe"][w] and len(w) > 3]
        hits = list(dict.fromkeys(hits))[:6]
        flagged = risk_prob >= self.threshold
        reasons = [f"risk probability={risk_prob:.3f}"]
        if hits:
            reasons.append("risk-associated tokens: " + ", ".join(hits))
        return Prediction(flagged, risk_prob, reasons, self.name, cost=2.0)
