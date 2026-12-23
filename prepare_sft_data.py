import argparse, json, random
from pathlib import Path
from src.monitor_data import to_sft_record, write_jsonl

parser = argparse.ArgumentParser(); parser.add_argument("--input", default="data/raw_traces.jsonl"); parser.add_argument("--output-dir", default="data/sft"); parser.add_argument("--seed", type=int, default=7); args = parser.parse_args()
rows = [json.loads(x) for x in Path(args.input).read_text(encoding="utf-8").splitlines() if x.strip()]
random.Random(args.seed).shuffle(rows); n = len(rows)
for name, part in {"train": rows[:int(n*.8)], "valid": rows[int(n*.8):int(n*.9)], "test": rows[int(n*.9):]}.items():
    write_jsonl(str(Path(args.output_dir) / f"{name}.jsonl"), [to_sft_record(x) for x in part]); print(name, len(part))
