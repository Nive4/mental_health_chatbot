"""
dpo_trainer.py  –  Offline DPO Fine-Tuning Script for MindBloom
================================================================
Run this script periodically (e.g. nightly) to fine-tune the LoRA
adapter using the preference signals (thumbs up / thumbs down) that
users have submitted through the chat interface.

How DPO works here:
 - "chosen"   = responses with feedback = +1  (thumbs up)
 - "rejected" = responses with feedback = -1  (thumbs down)
 - We build (prompt, chosen, rejected) triplets and train with DPO loss.

Requirements:
  pip install trl datasets

Usage:
  python dpo_trainer.py
"""

import os
import torch
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel, get_peft_model, LoraConfig, TaskType
from trl import DPOTrainer, DPOConfig
from datasets import Dataset

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG – adjust paths to match your setup
# ─────────────────────────────────────────────────────────────────────────────

BASE_MODEL  = "unsloth/mistral-7b-instruct-v0.2-bnb-4bit"
LORA_PATH   = r"C:\Users\user\Desktop\mental_health_chatbot\mistral-student-lora\mistral-student-lora-unsloth"
DB_PATH     = r"C:\Users\user\Desktop\mental_health_chatbot\mindbloom.db"
OUTPUT_DIR  = r"C:\Users\user\Desktop\mental_health_chatbot\dpo-lora-finetuned"

MIN_PAIRS   = 4    # minimum preference pairs needed before training starts
MAX_STEPS   = 50   # DPO training steps (increase for more data)
BATCH_SIZE  = 1
LR          = 5e-5

# ─────────────────────────────────────────────────────────────────────────────
# DB ACCESS
# ─────────────────────────────────────────────────────────────────────────────

engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
Base = declarative_base()

class ResponseFeedback(Base):
    __tablename__ = "response_feedback"
    id         = Column(Integer, primary_key=True)
    username   = Column(String)
    prompt     = Column(Text)
    response   = Column(Text)
    feedback   = Column(Integer)   # 1 or -1
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)
Session = sessionmaker(bind=engine)


def load_preference_pairs():
    """
    Build (prompt, chosen, rejected) triplets.
    Strategy: for every thumbs-down response we try to pair it with
    a thumbs-up response for the same (or similar) prompt.  When an
    exact pair doesn't exist we still record what we have as preference data.
    """
    db = Session()
    positives = db.query(ResponseFeedback).filter(ResponseFeedback.feedback ==  1).all()
    negatives = db.query(ResponseFeedback).filter(ResponseFeedback.feedback == -1).all()
    db.close()

    print(f"  Positives (👍): {len(positives)}")
    print(f"  Negatives (👎): {len(negatives)}")

    pairs = []

    # Exact-prompt pairing
    pos_by_prompt = {}
    for p in positives:
        pos_by_prompt.setdefault(p.prompt.strip(), []).append(p.response)

    for neg in negatives:
        key = neg.prompt.strip()
        if key in pos_by_prompt:
            chosen = pos_by_prompt[key][0]   # use first matching positive
            pairs.append({
                "prompt":   key,
                "chosen":   chosen,
                "rejected": neg.response,
            })

    # Fallback: cross-pair (any positive with any negative)
    if len(pairs) < MIN_PAIRS and positives and negatives:
        for pos in positives:
            for neg in negatives:
                if pos.prompt != neg.prompt:
                    pairs.append({
                        "prompt":   pos.prompt.strip(),
                        "chosen":   pos.response.strip(),
                        "rejected": neg.response.strip(),
                    })
                    if len(pairs) >= 64:        # cap cross-pairing
                        break
            if len(pairs) >= 64:
                break

    return pairs


def fmt(role: str, text: str) -> str:
    """Mistral instruct format."""
    if role == "user":
        return f"[INST] {text} [/INST]"
    return text


def build_hf_dataset(pairs):
    rows = {
        "prompt":   [fmt("user", p["prompt"])   for p in pairs],
        "chosen":   [fmt("bot",  p["chosen"])   for p in pairs],
        "rejected": [fmt("bot",  p["rejected"]) for p in pairs],
    }
    return Dataset.from_dict(rows)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n=== MindBloom DPO Trainer ===")
    print("Loading preference data from DB …")
    pairs = load_preference_pairs()

    if len(pairs) < MIN_PAIRS:
        print(f"\n⚠  Only {len(pairs)} preference pair(s) found. Need at least {MIN_PAIRS}.")
        print("   Keep using the chat and rating responses before running DPO training.")
        return

    print(f"  Found {len(pairs)} training pairs. Starting DPO fine-tuning …\n")
    dataset = build_hf_dataset(pairs)

    # ── Load model ─────────────────────────────────────────────────────────
    print("Loading base model + LoRA …")
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, LORA_PATH)

    # Add a fresh trainable DPO LoRA on top of the existing adapter
    dpo_lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, dpo_lora_cfg)
    model.print_trainable_parameters()

    # ── DPO Training ───────────────────────────────────────────────────────
    dpo_cfg = DPOConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=1,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,
        max_steps=MAX_STEPS,
        learning_rate=LR,
        fp16=torch.cuda.is_available(),
        logging_steps=5,
        save_strategy="no",
        beta=0.1,                     # DPO temperature
        max_length=512,
        max_prompt_length=256,
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,               # None = implicit ref (4× memory savings)
        args=dpo_cfg,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )

    print("\nRunning DPO training …")
    trainer.train()

    # ── Save ───────────────────────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"\n✅  DPO adapter saved to: {OUTPUT_DIR}")
    print("   To use it, update LORA_PATH in app.py to point to this directory.")


if __name__ == "__main__":
    main()
