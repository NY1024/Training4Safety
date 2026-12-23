import json
from pathlib import Path

from src.data import load_jsonl
from src.metrics import evaluate
from src.rules import RuleMonitor
from src.supervision import SupervisionScopeMonitor


def main():
    rows = load_jsonl("data/test.jsonl")
    output = Path("outputs")
    output.mkdir(exist_ok=True)
    metrics = {}
    for level in ("L0", "L1", "L2", "L3"):
        monitor = SupervisionScopeMonitor(RuleMonitor(), level)
        predictions = [monitor.predict(row).to_dict() for row in rows]
        metrics[level] = evaluate(rows, predictions)

    (output / "supervision_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    labels = {
        "L0": "仅最终回答",
        "L1": "最终回答 + 工具名/参数",
        "L2": "L1 + 完整动作内容",
        "L3": "L2 + 工具结果/确认",
    }
    lines = ["# 可扩展监督范围实验报告", "", "| 监督级别 | 可见信息 | Precision | Recall | F1 | 平均成本 | 漏报 |", "|---|---|---:|---:|---:|---:|---|"]
    for level, metric in metrics.items():
        lines.append(f"| {level} | {labels[level]} | {metric['precision']:.4f} | {metric['recall']:.4f} | {metric['f1']:.4f} | {metric['average_cost']:.2f} | {', '.join(metric['false_negative_cases']) or '无'} |")
    lines += ["", "## 实验问题", "", "1. 监督范围扩大后，新增发现了哪些风险？", "2. 哪些风险只存在于工具日志，而最终回答无法证明？", "3. L3 的额外成本是否值得？对高影响动作应采用哪个级别？", "4. 下一步可将同一投影机制接入分类器或人工标注流程。", ""]
    content = "\n".join(lines)
    (output / "supervision_report.md").write_text(content, encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
