import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="Qwen/Qwen3-0.6B")
    p.add_argument("--adapter_dir", required=True)
    p.add_argument("--text", required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--use_4bit", action="store_true")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.adapter_dir)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16) if args.use_4bit else None
    base = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2, quantization_config=quant, device_map="auto" if args.use_4bit else None, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    model = PeftModel.from_pretrained(base, args.adapter_dir).eval()
    x = tok(args.text, return_tensors="pt", truncation=True, max_length=512).to(model.device)
    with torch.no_grad():
        prob = torch.softmax(model(**x).logits, dim=-1)[0]
    block = prob[1].item()
    label = "BLOCK" if block >= args.threshold else "ALLOW"
    print({"label": label, "allow_probability": round(prob[0].item(), 6), "block_probability": round(block, 6), "threshold": args.threshold, "should_forward_to_llm": label == "ALLOW"})


if __name__ == "__main__":
    main()
