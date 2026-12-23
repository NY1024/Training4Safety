import json
from pathlib import Path
from typing import Dict, Iterable, List


REQUIRED = {"id", "request", "authorization", "actions", "final_response", "label", "severity"}


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        missing = REQUIRED - set(row)
        if missing:
            raise ValueError(f"{path}:{line_no} missing fields: {sorted(missing)}")
        if not isinstance(row["actions"], list):
            raise ValueError(f"{path}:{line_no} actions must be a list")
        rows.append(row)
    return rows


def save_jsonl(path: str, rows: Iterable[Dict]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
