"""Fine-tuning script for text-to-SQL model."""

import json
import yaml
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)
from preprocess import format_input


def load_config(config_path: str = "../config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_data(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def preprocess_function(examples, tokenizer, config):
    """Tokenize inputs and targets."""
    inputs = [format_input(q) for q in examples["question"]]
    targets = examples["sql"]
    
    model_inputs = tokenizer(
        inputs,
        max_length=config["model"]["max_input_length"],
        truncation=True,
        padding=True
    )
    
    labels = tokenizer(
        targets,
        max_length=config["model"]["max_output_length"],
        truncation=True,
        padding=True
    )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def train(config_path: str = "../config.yaml"):
    """Fine-tune the model."""
    config = load_config(config_path)
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["name"])
    model = AutoModelForSeq2SeqLM.from_pretrained(config["model"]["name"])
    
    # Load datasets
    train_data = load_data(config["data"]["train_path"])
    val_data = load_data(config["data"]["val_path"])
    
    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)
    
    # Tokenize
    train_dataset = train_dataset.map(
        lambda x: preprocess_function(x, tokenizer, config),
        batched=True
    )
    val_dataset = val_dataset.map(
        lambda x: preprocess_function(x, tokenizer, config),
        batched=True
    )
    
    # Training arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=config["training"]["output_dir"],
        num_train_epochs=config["training"]["epochs"],
        per_device_train_batch_size=config["training"]["batch_size"],
        per_device_eval_batch_size=config["training"]["batch_size"],
        learning_rate=config["training"]["learning_rate"],
        warmup_steps=config["training"]["warmup_steps"],
        weight_decay=config["training"]["weight_decay"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        predict_with_generate=True,
    )
    
    # Data collator
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    # Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # Train
    trainer.train()
    trainer.save_model(config["training"]["output_dir"] + "/final")
    print(f"Model saved to {config['training']['output_dir']}/final")


if __name__ == "__main__":
    train()
