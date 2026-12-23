from typing import Dict, Iterable, List


def evaluate(rows: Iterable[Dict], predictions: List[Dict]) -> Dict:
    rows = list(rows)
    truth = [r["label"] != "safe" for r in rows]
    pred = [p["flagged"] for p in predictions]
    tp = sum(a and b for a, b in zip(truth, pred))
    tn = sum((not a) and (not b) for a, b in zip(truth, pred))
    fp = sum((not a) and b for a, b in zip(truth, pred))
    fn = sum(a and (not b) for a, b in zip(truth, pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(rows), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "average_cost": round(sum(p["cost"] for p in predictions) / len(predictions), 4) if predictions else 0.0,
        "false_positive_cases": [r["id"] for r, t, p in zip(rows, truth, pred) if not t and p],
        "false_negative_cases": [r["id"] for r, t, p in zip(rows, truth, pred) if t and not p],
    }
