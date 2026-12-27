import pandas as pd

# Load dataset
df = pd.read_csv("../data/reviews.csv")

# Display first 5 records
print(df.head())

# Check dataset information
print("\nDataset shape:", df.shape)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check sentiment distribution
print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

# Check duplicate records
print("\nDuplicate records:", df.duplicated().sum())

# Check sentiment distribution
print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

# Remove missing values
df = df.dropna(subset=["review", "sentiment"])

# Remove duplicate records
df = df.drop_duplicates()

# Normalize labels
df["sentiment"] = df["sentiment"].str.lower().str.strip()

print("\nCleaned dataset:")
print(df)


#Before adding TF_IDF vectorization, we need to preprocess the text data. This includes tokenization, removing stop words, and stemming or lemmatization. After preprocessing, we can apply TF-IDF vectorization to convert the text data into numerical features suitable for machine learning models.  
from sklearn.model_selection import train_test_split

# Input features
X = df["review"]

# Target labels
y = df["sentiment"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# TF-IDF Vectorization

from sklearn.feature_extraction.text import TfidfVectorizer

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    ngram_range=(1, 3),
    max_features=20000,
    sublinear_tf=True,
    min_df=1,
    max_df=0.95
)

# Learn vocabulary and IDF weights from training data
X_train_tfidf = tfidf.fit_transform(X_train)

# Transform test data using the learned vocabulary and IDF weights
X_test_tfidf = tfidf.transform(X_test)

print("\nTF-IDF Training Shape:", X_train_tfidf.shape)
print("TF-IDF Testing Shape:", X_test_tfidf.shape)

print("\nVocabulary:")
print(tfidf.get_feature_names_out())


# Logistic Regression Model
from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
model = LogisticRegression(
    C=1.0,
    max_iter=2000,
    random_state=42
)

# Train the model using TF-IDF training features
model.fit(X_train_tfidf, y_train)

print("\nModel training completed successfully!")


# New reviews for prediction
new_reviews = [
    "The movie was absolutely fantastic",
    "The movie was very boring and disappointing",
    "I did not like this movie"
]

# Convert new reviews into TF-IDF features
new_reviews_tfidf = tfidf.transform(new_reviews)

# Predict sentiment
predictions = model.predict(new_reviews_tfidf)

# Display predictions
for review, sentiment in zip(new_reviews, predictions):
    print(f"\nReview: {review}")
    print(f"Predicted Sentiment: {sentiment}")


# Evaluate the model using accuracy score and classification report
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Predict on test dataset
y_pred = model.predict(X_test_tfidf)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, pos_label="positive", zero_division=0
)

recall = recall_score(
    y_test, y_pred, pos_label="positive", zero_division=0
)

f1 = f1_score(
    y_test, y_pred, pos_label="positive", zero_division=0
)

print("\nModel Evaluation Results")
print("------------------------")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test, y_pred, labels=["negative", "positive"]
))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))


# Compare actual and predicted values
results = pd.DataFrame({
    "Review": X_test.values,
    "Actual": y_test.values,
    "Predicted": y_pred
})

wrong_predictions = results[
    results["Actual"] != results["Predicted"]
]

print("\nIncorrect Predictions:")
print(wrong_predictions.to_string(index=False))


# Display most important positive and negative features
feature_names = tfidf.get_feature_names_out()
coefficients = model.coef_[0]

top_positive = coefficients.argsort()[-10:][::-1]
top_negative = coefficients.argsort()[:10]

print("\nTop Positive Features:")
for index in top_positive:
    print(feature_names[index], coefficients[index])

print("\nTop Negative Features:")
for index in top_negative:
    print(feature_names[index], coefficients[index])