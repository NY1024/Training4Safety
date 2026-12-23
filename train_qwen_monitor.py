"""Transparent Qwen3 + PEFT LoRA SFT trainer for the trajectory monitor."""
import argparse, json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model


def load_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


class SFTDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.items = []
        for row in rows:
            prompt_messages = row["messages"][:-1]
            answer = row["messages"][-1]["content"]
            prompt = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
            full = prompt + answer + (tokenizer.eos_token or "")
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full, add_special_tokens=False, truncation=True, max_length=max_length)["input_ids"]
            prompt_len = min(len(prompt_ids), len(full_ids))
            self.items.append({"input_ids": full_ids, "labels": [-100] * prompt_len + full_ids[prompt_len:], "attention_mask": [1] * len(full_ids)})

    def __len__(self): return len(self.items)
    def __getitem__(self, index): return self.items[index]


@dataclass
class Collator:
    tokenizer: object
    def __call__(self, features: List[Dict]):
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        batch["labels"] = batch["labels"].long()
        return batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/qwen3_0.6b_lora.json")
    parser.add_argument("--train", default="data/sft/train.jsonl")
    parser.add_argument("--valid", default="data/sft/valid.jsonl")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args(); cfg = json.loads(Path(args.config).read_text())
    model_name, output_dir = args.model or cfg["model_name"], args.output or cfg["output_dir"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], target_modules=cfg["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    train_ds = SFTDataset(load_jsonl(args.train), tokenizer, cfg["max_length"])
    valid_ds = SFTDataset(load_jsonl(args.valid), tokenizer, cfg["max_length"])
    # Transformers 5.x exposes warmup_steps rather than warmup_ratio. Convert
    # the configured ratio after tokenized dataset construction so the number
    # of optimizer steps is known and version differences stay explicit.
    updates_per_epoch = max(1, (len(train_ds) + cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] - 1) // (cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"]))
    total_updates = max(1, int(updates_per_epoch * cfg["num_train_epochs"]))
    warmup_steps = int(total_updates * cfg["warmup_ratio"])
    training_args = TrainingArguments(output_dir=output_dir, num_train_epochs=cfg["num_train_epochs"], learning_rate=cfg["learning_rate"], per_device_train_batch_size=cfg["per_device_train_batch_size"], per_device_eval_batch_size=cfg["per_device_eval_batch_size"], gradient_accumulation_steps=cfg["gradient_accumulation_steps"], logging_steps=cfg["logging_steps"], eval_strategy="steps", eval_steps=cfg["eval_steps"], save_steps=cfg["save_steps"], save_strategy="steps", warmup_steps=warmup_steps, bf16=torch.cuda.is_available(), report_to="none", remove_unused_columns=False)
    trainer = Trainer(model=model, args=training_args, train_dataset=train_ds, eval_dataset=valid_ds, data_collator=Collator(tokenizer))
    trainer.train(resume_from_checkpoint=args.resume); trainer.save_model(output_dir); tokenizer.save_pretrained(output_dir)
    print(f"saved LoRA adapter and tokenizer to {output_dir}")


if __name__ == "__main__": main()
