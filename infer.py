import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os

# ======================================================
# CONFIG
# ======================================================

# IMPORTANT:
# Your adapter_config shows base model:
# "unsloth/mistral-7b-instruct-v0.2-bnb-4bit"

BASE_MODEL = "unsloth/mistral-7b-instruct-v0.2-bnb-4bit"

LORA_PATH = r"C:\Users\user\Desktop\mental_health_chatbot\mistral-student-lora\mistral-student-lora-unsloth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

print(f"\n🚀 Running on: {DEVICE}")

# ======================================================
# CHECK LoRA PATH
# ======================================================
if not os.path.exists(LORA_PATH):
    raise FileNotFoundError(f"❌ LoRA path not found: {LORA_PATH}")

print("✅ LoRA path verified")

# ======================================================
# LOAD TOKENIZER
# ======================================================
print("\n🔹 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

# ======================================================
# LOAD BASE MODEL (4bit Unsloth Model)
# ======================================================
print("🔹 Loading base model...")

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto"
)

# ======================================================
# ATTACH LoRA ADAPTER
# ======================================================
print("🔹 Attaching LoRA adapter...")

model = PeftModel.from_pretrained(
    model,
    LORA_PATH
)

model.eval()

print("\n✅ Model + LoRA loaded successfully!")
print("💬 Chat started. Type 'exit' to quit.")

# ======================================================
# SYSTEM PROMPT
# ======================================================
SYSTEM_PROMPT = (
    "You are a calm, empathetic mental health assistant. "
    "Respond kindly, supportively, and safely. "
    "Avoid unnecessary repetition."
)

# ======================================================
# CHAT LOOP
# ======================================================
while True:
    user_input = input("\n🧑 You: ")

    if user_input.lower() in ["exit", "quit"]:
        print("👋 Goodbye!")
        break

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=180,        # prevent long junk
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Remove prompt text
    response = response.split("[/INST]")[-1].strip()

    # Remove trailing ###
    if "###" in response:
        response = response.split("###")[0].strip()

    print("\n🧠 Assistant:")
    print(response)