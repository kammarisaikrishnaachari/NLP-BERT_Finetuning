
import torch
import re
import html

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# 1. Select device
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

# 2. Load saved fine-tuned model
model_path = "../models/bert_sentiment_best"

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForSequenceClassification.from_pretrained(
    model_path
)

model = model.to(device)

# 3. Set evaluation mode
model.eval()


# 4. Clean review text
def clean_text(text):

    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# 5. Predict sentiment
def predict_sentiment(review):

    review = clean_text(review)

    inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=1
        )

        predicted_class = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities[0][predicted_class].item()

    sentiment = (
        "Positive" if predicted_class == 1
        else "Negative"
    )

    return sentiment, confidence


# 6. Test with new reviews
reviews = [
    "This movie was absolutely fantastic. I loved every moment.",
    "The movie was boring and disappointing.",
    "The acting was excellent but the story was weak.",
    "I would never recommend this movie to anyone."
]

for review in reviews:

    sentiment, confidence = predict_sentiment(review)

    print("\nReview:", review)
    print("Predicted Sentiment:", sentiment)
    print("Confidence:", f"{confidence * 100:.2f}%")
