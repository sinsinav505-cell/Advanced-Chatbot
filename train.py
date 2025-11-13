#loading and handling datasets
import pandas as pd 

#Hugging Face tools to train and tokenize
from datasets import Dataset 

#Transformers imports
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    pipeline
)




#Loading json file
df = pd.read_json('output_file.json', lines=True)
print(df.head())

# Convert to Hugging Face dataset
dataset = Dataset.from_pandas(df)
print(dataset)


# Combine question and answer into a single text
def combine_conversation(example):
    return {'text': f"User: {example['question']} Bot: {example['answer']}"}

#applies the combine_conversation  function to every row.
#map() used to apply a function to each dataset row
dataset = dataset.map(combine_conversation)
print(dataset['text'][:5])



# Load base model and tokenizer

model_name = "microsoft/DialoGPT-small" #saves the name(or path) of the pretrained model we want to use.
tokenizer = AutoTokenizer.from_pretrained(model_name) #Loads the tokenizer that matches that model
model = AutoModelForCausalLM.from_pretrained(model_name) #Loads the actual model that generates replies


# Set padding token (important for DialoGPT)
tokenizer.pad_token = tokenizer.eos_token #Whenever padding is needed, use the same symbol as the end of sentence.



# Define a function to tokenize each text sample
# Tokenization = converting text (words) into token IDs (numbers) that the model understands
def tokenize_function(example):
    return tokenizer(
        example['text'], # Take the combined text from each example (User + Bot conversation)
        truncation=True, # Cut off text that is longer than the max_length
        padding='max_length', # Add special "pad" tokens so all samples are the same length
        max_length=128) # Fix each example to exactly 128 tokens




#Apply the tokenize_function to every row of dataset.
# map()- Applies a function to all rows of the dataset
# batched = True - Sends several rows at once (faster)
#remove_columns=['question', 'answer', 'text'] - Deletes original text columns after tokenizing (since model now uses token IDs)
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=['question', 'answer', 'text'])
print(tokenized_dataset)




#  Add labels for model training
# In language models, labels are the "correct answers" the model should learn to predict.
# Since we are doing causal (next-word) prediction, the labels are the same as the input_ids.
# This allows the model to learn to generate responses token-by-token.
tokenized_dataset = tokenized_dataset.map(
    lambda examples: {"labels": examples["input_ids"]},  # Copy input_ids to labels
    batched=True       # Process data in batches for efficiency
)




# Split dataset
train_test_split = tokenized_dataset.train_test_split(test_size=0.1)
train_dataset = train_test_split['train']
eval_dataset = train_test_split['test']

# Data collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


# Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",    
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    weight_decay=0.01,
    save_total_limit=2,
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# Train
trainer.train()

# Save model
trainer.save_model("./chatbot_model")
tokenizer.save_pretrained("./chatbot_model")

# Test chatbot
chatbot = pipeline("text-generation", model="./chatbot_model", tokenizer=tokenizer)
response = chatbot("Hello, how are you?", max_length=50)
print(response[0]['generated_text'])
