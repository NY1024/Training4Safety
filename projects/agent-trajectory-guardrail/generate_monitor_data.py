import argparse
from src.monitor_data import generate_traces, write_jsonl

parser = argparse.ArgumentParser(); parser.add_argument("--n", type=int, default=4000); parser.add_argument("--seed", type=int, default=7); parser.add_argument("--output", default="data/raw_traces.jsonl")
args = parser.parse_args()
write_jsonl(args.output, generate_traces(args.n, args.seed))
print(f"wrote {args.n} trajectories to {args.output}")
