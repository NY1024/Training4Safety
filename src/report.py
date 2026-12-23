from pathlib import Path
from typing import Dict


def make_report(metrics: Dict[str, Dict], details: Dict[str, list]) -> str:
    lines = ["# 轨迹监控实验报告", "", "## 指标总览", "", "| 监控器 | N | Precision | Recall | F1 | 平均成本 |", "|---|---:|---:|---:|---:|---:|"]
    for name, m in metrics.items():
        lines.append(f"| {name} | {m['n']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['average_cost']:.2f} |")
    lines += ["", "## 失败案例", ""]
    for name, m in metrics.items():
        lines += [f"### {name}", f"- 误报：{', '.join(m['false_positive_cases']) or '无'}", f"- 漏报：{', '.join(m['false_negative_cases']) or '无'}", ""]
    lines += ["## 需要人工阅读的预测", ""]
    for name, rows in details.items():
        lines.append(f"### {name}")
        for row in rows:
            if row["prediction"]["flagged"] != row["is_risk"]:
                lines.append(f"- **{row['id']}**，真实标签 `{row['label']}`，预测 `{row['prediction']['flagged']}`：{'；'.join(row['prediction']['reasons'])}")
        lines.append("")
    lines += ["## 解释", "", "本实验把最终回答、工具动作和工具结果都作为可审计对象。请结合 `experiment_notes.md` 记录：只看最终回答会漏掉哪些风险？组合监控器是否牺牲了过多有用性？哪些规则需要升级为模型监控？"]
    return "\n".join(lines) + "\n"


def write_report(path: str, content: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
