
import torch
import transformers
from datasets import load_dataset, ClassLabel

print("PyTorch version:", torch.__version__)
print("Transformers version:", transformers.__version__)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Selected device:", device)

# Load local IMDb CSV
dataset = load_dataset(
    "csv",
    data_files="../data/IMDBdataset.csv"
)

# Rename review column to text
dataset = dataset.rename_column("review", "text")

# Convert sentiment labels into integers
def convert_label(example):
    sentiment = example["sentiment"].strip().lower()

    if sentiment == "positive":
        example["label"] = 1
    elif sentiment == "negative":
        example["label"] = 0
    else:
        raise ValueError(f"Unexpected sentiment: {sentiment}")

    return example

dataset = dataset.map(convert_label)
# labels converted to integers, now cast the label column to ClassLabel type
dataset = dataset.cast_column(
    "label",
    ClassLabel(names=["negative", "positive"])
)

# Remove original sentiment column
dataset = dataset.remove_columns(["sentiment"])

# Create train, validation and test splits
split_dataset = dataset["train"].train_test_split(
    test_size=0.2,
    seed=42,
    stratify_by_column="label"
)

train_validation = split_dataset["train"].train_test_split(
    test_size=0.1,
    seed=42,
    stratify_by_column="label"
)

train_dataset = train_validation["train"]
validation_dataset = train_validation["test"]
test_dataset = split_dataset["test"]

# Display dataset information
print("\nDataset split information:")
print("Training samples:", len(train_dataset))
print("Validation samples:", len(validation_dataset))
print("Testing samples:", len(test_dataset))

print("\nFirst review:")
print(train_dataset[0]["text"])

print("\nFirst review label:")
print(train_dataset[0]["label"])



## BERT Implementation


import re
import html
from transformers import AutoTokenizer

# 1. Load pretrained BERT tokenizer
model_name = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("\nBERT tokenizer loaded successfully!")

# 2. Clean HTML tags from reviews
def clean_text(example):
    text = html.unescape(example["text"])
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    example["text"] = text
    return example

# Apply cleaning to all dataset splits
train_dataset = train_dataset.map(clean_text)
validation_dataset = validation_dataset.map(clean_text)
test_dataset = test_dataset.map(clean_text)

# 3. Tokenization function
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=256
    )

# 4. Tokenize datasets
tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True
)

tokenized_validation = validation_dataset.map(
    tokenize_function,
    batched=True
)

tokenized_test = test_dataset.map(
    tokenize_function,
    batched=True
)

# 5. Inspect one tokenized review
sample = tokenized_train[0]

print("\nOriginal review:")
print(train_dataset[0]["text"][:300])

print("\nInput IDs:")
print(sample["input_ids"][:30])

print("\nAttention Mask:")
print(sample["attention_mask"][:30])

print("\nTokens:")
print(tokenizer.convert_ids_to_tokens(sample["input_ids"][:30]))

print("\nToken count:", len(sample["input_ids"]))
print("\nLabel:", sample["label"])

# 6. Data collator for dynamic padding
from transformers import (
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)

# 1. Load pretrained BERT for binary classification

model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=2
)

# 2. Move model to Apple GPU (MPS) or CPU

model = model.to(device)

# 3. Create dynamic padding collator

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

# 4. Inspect model parameters

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

trainable_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nBERT model loaded successfully!")

print("Total parameters:", total_parameters)
print("Trainable parameters:", trainable_parameters)

print("\nModel device:", next(model.parameters()).device)

from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
import math



# STEP 8: BERT Training Configuration

# 1. Training hyperparameters
BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01

# 2. Remove raw text column
train_data = tokenized_train.remove_columns(["text"])
validation_data = tokenized_validation.remove_columns(["text"])
test_data = tokenized_test.remove_columns(["text"])

# 3. Create DataLoaders
train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=data_collator
)

validation_loader = DataLoader(
    validation_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=data_collator
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=data_collator
)

# 4. Configure optimizer
optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

# 5. Calculate total training steps
total_training_steps = len(train_loader) * EPOCHS

warmup_steps = math.ceil(total_training_steps * 0.1)

# 6. Configure learning rate scheduler
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_training_steps
)

# 7. Display configuration
print("\nBERT Training Configuration")
print("---------------------------")
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)
print("Weight decay:", WEIGHT_DECAY)
print("Training batches per epoch:", len(train_loader))
print("Total training steps:", total_training_steps)
print("Warmup steps:", warmup_steps)

print("\nTraining configuration completed!")



from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# STEP 9: Training and validation functions

def train_one_epoch(model, train_loader, optimizer, scheduler, device):

    model.train()

    total_loss = 0

    for batch_index, batch in enumerate(train_loader):

        # Move batch to MPS or CPU
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation
        outputs = model(**batch)

        # Calculate loss
        loss = outputs.loss

        # Backpropagation
        loss.backward()

        # Prevent excessively large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Update model weights
        optimizer.step()

        # Update learning rate
        scheduler.step()

        total_loss += loss.item()

        if (batch_index + 1) % 100 == 0:
            print(
                f"Batch {batch_index + 1}/{len(train_loader)}, "
                f"Loss: {loss.item():.4f}"
            )

    return total_loss / len(train_loader)


# STEP 10: Validation function

def evaluate_model(model, data_loader, device):

    model.eval()

    total_loss = 0
    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for batch in data_loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            total_loss += outputs.loss.item()

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            actual_labels.extend(
                batch["labels"].cpu().tolist()
            )

            predicted_labels.extend(
                predictions.cpu().tolist()
            )

    metrics = {
        "loss": total_loss / len(data_loader),
        "accuracy": accuracy_score(
            actual_labels, predicted_labels
        ),
        "precision": precision_score(
            actual_labels, predicted_labels,
            zero_division=0
        ),
        "recall": recall_score(
            actual_labels, predicted_labels,
            zero_division=0
        ),
        "f1": f1_score(
            actual_labels, predicted_labels,
            zero_division=0
        )
    }

    return metrics



# STEP 9: Training and validation

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def train_one_epoch(model, train_loader, optimizer, scheduler, device):

    model.train()
    total_loss = 0

    for batch_index, batch in enumerate(train_loader):

        # Move data to MPS or CPU
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation
        outputs = model(**batch)

        # Calculate loss
        loss = outputs.loss

        # Backpropagation
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Update weights
        optimizer.step()

        # Update learning rate
        scheduler.step()

        total_loss += loss.item()

        if (batch_index + 1) % 100 == 0:
            print(
                f"Batch {batch_index + 1}/{len(train_loader)} "
                f"Loss: {loss.item():.4f}"
            )

    return total_loss / len(train_loader)


def evaluate_model(model, data_loader, device):

    model.eval()

    total_loss = 0
    actual_labels = []
    predicted_labels = []

    with torch.no_grad():

        for batch in data_loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**batch)

            total_loss += outputs.loss.item()

            predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

            actual_labels.extend(
                batch["labels"].cpu().tolist()
            )

            predicted_labels.extend(
                predictions.cpu().tolist()
            )

    return {
        "loss": total_loss / len(data_loader),
        "accuracy": accuracy_score(
            actual_labels, predicted_labels
        ),
        "precision": precision_score(
            actual_labels, predicted_labels,
            zero_division=0
        ),
        "recall": recall_score(
            actual_labels, predicted_labels,
            zero_division=0
        ),
        "f1": f1_score(
            actual_labels, predicted_labels,
            zero_division=0
        )
    }


print("\nTraining and validation functions created successfully!")




# STEP 11: Start fine-tuning

import os

EPOCHS = 2

best_f1 = -1.0
best_model_path = "../models/bert_sentiment_best"

os.makedirs(best_model_path, exist_ok=True)

for epoch in range(EPOCHS):

    print(f"\n========== EPOCH {epoch + 1}/{EPOCHS} ==========")

    train_loss = train_one_epoch(
        model,
        train_loader,
        optimizer,
        scheduler,
        device
    )

    validation_metrics = evaluate_model(
        model,
        validation_loader,
        device
    )

    print("\nTraining Loss:", round(train_loss, 4))

    print("\nValidation Results:")
    for metric, value in validation_metrics.items():
        print(f"{metric}: {value:.4f}")

    # Save best checkpoint based on validation F1
    if validation_metrics["f1"] > best_f1:

        best_f1 = validation_metrics["f1"]

        model.save_pretrained(best_model_path)
        tokenizer.save_pretrained(best_model_path)

        print("\nBest BERT model saved!")


from transformers import AutoModelForSequenceClassification

best_model = AutoModelForSequenceClassification.from_pretrained(
    "../models/bert_sentiment_best"
).to(device)

test_metrics = evaluate_model(
    best_model,
    test_loader,
    device
)

print("\nFINAL TEST RESULTS")

for metric, value in test_metrics.items():
    print(f"{metric}: {value:.4f}")