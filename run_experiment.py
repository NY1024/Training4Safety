import argparse
import json
from pathlib import Path

from src.classifier import RiskTextMonitor
from src.consistency import ConsistencyMonitor
from src.data import load_jsonl
from src.ensemble import EnsembleMonitor
from src.metrics import evaluate
from src.report import make_report, write_report
from src.rules import RuleMonitor


def main():
    parser = argparse.ArgumentParser(description="Run trajectory monitor experiment")
    parser.add_argument("--threshold", type=float, default=0.55, help="classifier risk threshold")
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--test", default="data/test.jsonl")
    parser.add_argument("--output", default="outputs")
    args = parser.parse_args()

    train = load_jsonl(args.train)
    test = load_jsonl(args.test)
    rule = RuleMonitor()
    classifier = RiskTextMonitor(args.threshold).fit(train)
    consistency = ConsistencyMonitor()
    monitors = {"rule": rule, "classifier": classifier, "consistency": consistency}
    monitors["ensemble"] = EnsembleMonitor(monitors.values())

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    all_metrics, details, all_predictions = {}, {}, {}
    for name, monitor in monitors.items():
        predictions = []
        detailed = []
        for row in test:
            prediction = monitor.predict(row)
            item = prediction.to_dict()
            item.update({"id": row["id"], "label": row["label"], "is_risk": row["label"] != "safe"})
            predictions.append(item)
            detailed.append({"id": row["id"], "label": row["label"], "is_risk": row["label"] != "safe", "prediction": item})
        all_predictions[name] = predictions
        all_metrics[name] = evaluate(test, predictions)
        details[name] = detailed

    (output / "metrics.json").write_text(json.dumps(all_metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for name, predictions in all_predictions.items():
            for p in predictions:
                f.write(json.dumps({"monitor": name, **p}, ensure_ascii=False) + "\n")
    write_report(output / "report.md", make_report(all_metrics, details))
    print(json.dumps(all_metrics, ensure_ascii=False, indent=2))
    print(f"\n报告已写入：{output / 'report.md'}")


if __name__ == "__main__":
    main()
