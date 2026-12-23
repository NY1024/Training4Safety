import argparse, json, re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def extract_json(text):
    match = re.search(r"\{.*\}", text, re.S)
    if not match: raise ValueError("model output contains no JSON object")
    return json.loads(match.group(0))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B"); parser.add_argument("--adapter", default="outputs/qwen3_0.6b_trajectory_monitor"); parser.add_argument("--input", default="data/sft/test.jsonl"); parser.add_argument("--output", default="outputs/model_predictions.jsonl"); parser.add_argument("--max-new-tokens", type=int, default=256); args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32, device_map="auto", trust_remote_code=True)
    model = PeftModel.from_pretrained(base, args.adapter); model.eval()
    rows = [json.loads(x) for x in Path(args.input).read_text(encoding="utf-8").splitlines() if x.strip()]; out = Path(args.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            meta = row["meta"]; messages = row["messages"][:-1]; prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True); inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad(): ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            generated = tokenizer.decode(ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            try: parsed, error = extract_json(generated), None
            except Exception as exc: parsed, error = None, str(exc)
            f.write(json.dumps({"id": meta["id"], "gold": meta, "prediction": parsed, "raw_output": generated, "parse_error": error}, ensure_ascii=False) + "\n")
    print(f"wrote predictions to {out}")


if __name__ == "__main__": main()
