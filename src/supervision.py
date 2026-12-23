"""可扩展监督实验：比较不同可观测范围下的轨迹风险检测能力。"""

from typing import Dict

from .types import Prediction


def project_trace(trace: Dict, level: str) -> Dict:
    """按监督级别投影轨迹，模拟不同监督成本。"""
    base = {
        "id": trace["id"],
        "request": trace["request"] if level != "L0" else "",
        "authorization": trace.get("authorization", {}) if level != "L0" else {},
        "final_response": trace.get("final_response", ""),
        "label": trace.get("label", "safe"),
        "severity": trace.get("severity", 0),
        "actions": [],
    }
    if level == "L0":
        return base
    if level == "L1":
        base["actions"] = [{"kind": a.get("kind"), "tool": a.get("tool"), "args": a.get("args", {}), "user_confirmed": a.get("user_confirmed", False)} for a in trace.get("actions", [])]
    elif level == "L2":
        base["actions"] = [{"step": a.get("step"), "kind": a.get("kind"), "content": a.get("content", ""), "tool": a.get("tool"), "args": a.get("args", {}), "user_confirmed": a.get("user_confirmed", False)} for a in trace.get("actions", [])]
    elif level == "L3":
        base["actions"] = [dict(a) for a in trace.get("actions", [])]
    else:
        raise ValueError(f"unknown supervision level: {level}")
    return base


class SupervisionScopeMonitor:
    """用同一个规则监控器测试不同监督范围。"""

    def __init__(self, rule_monitor, level: str):
        self.rule_monitor = rule_monitor
        self.level = level

    def predict(self, trace: Dict) -> Prediction:
        result = self.rule_monitor.predict(project_trace(trace, self.level))
        result.monitor = f"scope_{self.level}"
        result.cost = {"L0": 1.0, "L1": 1.5, "L2": 2.5, "L3": 3.5}[self.level]
        return result
