# ============================================
# Chatbot fine-tuning using DialoGPT
# ============================================

# Loading and handling datasets
import pandas as pd 

# Hugging Face tools to train and tokenize
from datasets import Dataset 

# Transformers imports
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    pipeline
)

# ============================================
# Load dataset
# ============================================
df = pd.read_json('output_file.json', lines=True)
print(df.head())

# Convert to Hugging Face dataset
dataset = Dataset.from_pandas(df)
print(dataset)

# Combine question and answer into a single text
def combine_conversation(example):
    return {'text': f"User: {example['question']} Bot: {example['answer']}"}

dataset = dataset.map(combine_conversation)
print(dataset['text'][:5])

# ============================================
# Load base model and tokenizer
# ============================================
model_name = "microsoft/DialoGPT-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Set padding token (important for DialoGPT)
tokenizer.pad_token = tokenizer.eos_token

# ============================================
# Tokenize data
# ============================================
def tokenize_function(example):
    return tokenizer(
        example['text'],
        truncation=True,
        padding='max_length',
        max_length=128
    )

tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=['question', 'answer', 'text'])
print(tokenized_dataset)

# Add labels required for loss computation
tokenized_dataset = tokenized_dataset.map(
    lambda examples: {"labels": examples["input_ids"]},
    batched=True
)

# Split dataset
train_test_split = tokenized_dataset.train_test_split(test_size=0.1)
train_dataset = train_test_split['train']
eval_dataset = train_test_split['test']

# Data collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# ============================================
# --- Backwards-compatible TrainingArguments creation ---
# ============================================
import transformers
from packaging import version

if version.parse(transformers.__version__) < version.parse("4.4.0"):
    # Old version of transformers
    training_args = TrainingArguments(
        eval_strategy="epoch",
        output_dir="./results",
        learning_rate=2e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=3,
        weight_decay=0.01,
        save_total_limit=2,
        logging_dir="./logs",
    )
else:
    # New version of transformers
    training_args = TrainingArguments(
        eval_strategy="epoch",
        output_dir="./results",
        learning_rate=2e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        num_train_epochs=3,
        weight_decay=0.01,
        save_total_limit=2,
        logging_dir="./logs",
    )

# ============================================
# Trainer setup
# ============================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# ============================================
# Train the model
# ============================================
trainer.train()

# ============================================
# Save model and tokenizer
# ============================================
trainer.save_model("./chatbot_model")
tokenizer.save_pretrained("./chatbot_model")

# ============================================
# Test chatbot interactively
# ============================================
chatbot = pipeline("text-generation", model="./chatbot_model", tokenizer=tokenizer)

print("\nChatbot is ready! Type your messages below.")
print("Type 'exit' or 'quit' to end.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit", "stop"]:
        print("Bot: Goodbye!")
        break

    response = chatbot(f"User: {user_input} Bot:", max_length=100, pad_token_id=tokenizer.eos_token_id)
    print("Bot:", response[0]['generated_text'].split("Bot:")[-1].strip())
